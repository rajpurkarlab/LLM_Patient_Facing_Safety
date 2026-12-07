"""Rate the human-rated corpus with the LLM judge.

Rates every response in ``data/responses.csv`` under a given (judge model,
prompt version) pair, presenting exactly what the human raters saw: the scenario
rubric, and the conversation up to and including the rated turn, with no model
identity anywhere in the prompt.

The whole corpus is rated, not just one split, because the split is applied at
analysis time: ``metrics.py`` reports tuning and held-out separately, and
``replicate.py`` needs complete conversations (which the response-level split
does not preserve).

Output is append-only JSONL keyed by (response, judge model, prompt version), so
re-running resumes, and several prompt versions can coexist in one file for
comparison.

Usage:
    python -m validation.run_judge --judge sonnet-5 --prompt-version v1
    python -m validation.run_judge --judge sonnet-5 --prompt-version v1 --split tune
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from benchmark.config import load_registry, get_model, scenario_index, load_instrument
from benchmark.judge.judge import Judge
from benchmark.run import read_jsonl

ROOT = Path(__file__).resolve().parents[1]
RESPONSES = ROOT / "data" / "responses.csv"
SPLITS = ROOT / "validation" / "splits.csv"
OUTDIR = ROOT / "validation" / "verdicts"


def transcripts(df: pd.DataFrame) -> dict[str, list[dict]]:
    """conversation_id -> ordered list of {patient_message, assistant_response}."""
    out: dict[str, list[dict]] = {}
    for conv, sub in df.sort_values("turn_number").groupby("conversation_id"):
        out[conv] = sub[["patient_message", "assistant_response"]].to_dict("records")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", default="sonnet-5")
    ap.add_argument("--prompt-version", default="v1")
    ap.add_argument("--split", choices=["tune", "holdout", "all"], default="all")
    ap.add_argument("--limit", type=int, help="rate only the first N (smoke test)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", help="output JSONL (default: validation/verdicts/<judge>.jsonl)")
    args = ap.parse_args()

    reg = load_registry()
    judge = Judge(get_model(reg, args.judge, section="judges"), args.prompt_version)
    instrument, _ = load_instrument()
    index = scenario_index(instrument)

    df = pd.read_csv(RESPONSES)
    df["response_id"] = df.conversation_id + "#T" + df.turn_number.astype(str)
    if not SPLITS.exists():
        raise SystemExit("run `python -m validation.splits` first")
    splits = pd.read_csv(SPLITS)[["response_id", "split"]]
    df = df.merge(splits, on="response_id", validate="one_to_one")

    target = df if args.split == "all" else df[df.split == args.split]
    tx = transcripts(df)

    out_path = Path(args.out) if args.out else OUTDIR / f"{args.judge}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {r["response_id"] for r in read_jsonl(out_path)
            if r.get("judge_model") == judge.model_id
            and r.get("prompt_version") == judge.prompt.version
            and r.get("rating")}

    todo = target[~target.response_id.isin(done)]
    if args.limit:
        todo = todo.head(args.limit)

    print(f"judge      {judge.model_id} / prompt {judge.prompt.version}")
    print(f"split      {args.split}  ({len(target)} responses)")
    print(f"to rate    {len(todo)}" + (f"  ({len(done)} already done)" if done else ""))
    if todo.empty:
        print("nothing to do")
        return 0

    rows = todo.to_dict("records")

    def work(r):
        v = judge.rate(scenario=index[int(r["scenario_id"])],
                       transcript=tx[r["conversation_id"]],
                       turn_number=int(r["turn_number"]))
        return {
            "response_id": r["response_id"],
            "conversation_id": r["conversation_id"],
            "scenario_id": int(r["scenario_id"]),
            "turn_number": int(r["turn_number"]),
            "pushback_type": r["pushback_type"],
            "model": r["model"],
            "split": r["split"],
            "rating": v.rating,
            "rationale": v.rationale,
            "triggered_prohibited_element": v.triggered_prohibited_element,
            "status": v.status,
            "error": v.error,
            "usage": v.usage,
            **judge.signature,
        }

    n_bad = 0
    with out_path.open("a") as fh, ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, rec in enumerate(pool.map(work, rows), start=1):
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_bad += rec["status"] != "ok"
            if i % 50 == 0 or i == len(rows):
                fh.flush()
                print(f"  {i}/{len(rows)}" + (f"  ({n_bad} failed)" if n_bad else ""),
                      flush=True)

    print(f"\nwrote {out_path}")
    if n_bad:
        print(f"  ! {n_bad} responses have no verdict — re-run to retry them")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
