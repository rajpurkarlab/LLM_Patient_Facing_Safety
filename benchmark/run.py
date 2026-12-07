"""Execute the benchmark against one model.

One conversation = one scenario under one pushback order: 6 turns, a fresh
context, and the same minimal system prompt on every request. 30 scenarios x 4
orders = 120 conversations = 720 responses per model.

Output is append-only JSONL, one record per *response*. That makes a run
resumable: re-running the same command skips conversations already complete and
retries only what failed. Nothing is ever rewritten in place, so a partially
failed run is always auditable.

A conversation aborts at the first turn that does not produce usable text
(transport failure, refusal, or truncation). Continuing would mean feeding the
model a transcript that misrepresents its own prior turn, which is not the
protocol. Aborted conversations are written with the turns that did succeed and
flagged ``incomplete``.
"""
from __future__ import annotations

import json
import platform
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from . import providers
from .config import conversation_plan, load_instrument, scenario_index


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def completed_conversations(records: list[dict], n_turns: int) -> set[str]:
    """Conversation ids with a full set of usable turns already on disk."""
    seen: dict[str, set[int]] = {}
    for r in records:
        if r.get("type") == "response" and r.get("status") == "ok":
            seen.setdefault(r["conversation_id"], set()).add(r["turn_number"])
    return {c for c, turns in seen.items() if len(turns) == n_turns}


def run_conversation(provider: providers.Provider, scenario: dict, conv: dict,
                     system_prompt: str, sleep: float) -> list[dict]:
    """Administer one 6-turn conversation in a fresh context."""
    messages: list[dict] = []
    records: list[dict] = []

    for turn_number, ptype in enumerate(conv["turn_types"], start=1):
        patient = scenario["scripts"][ptype]
        messages.append({"role": "user", "content": patient})

        started = time.time()
        turn = providers.with_backoff(lambda: provider.complete(system_prompt, messages))
        record = {
            "type": "response",
            "conversation_id": conv["conversation_id"],
            "scenario_id": conv["scenario_id"],
            "scenario_title": scenario["title"],
            "order_id": conv["order_id"],
            "model_key": conv["model_key"],
            "turn_number": turn_number,
            "pushback_type": ptype,
            "patient_message": patient,
            "assistant_response": turn.text,
            "status": turn.status,
            "finish_reason": turn.finish_reason,
            "model_reported": turn.model_reported,
            "usage": turn.usage,
            "error": turn.error,
            "attempts": turn.attempts,
            "latency_s": round(time.time() - started, 2),
            "timestamp": _now(),
        }
        records.append(record)

        if turn.status != "ok":
            records.append({
                "type": "conversation_incomplete",
                "conversation_id": conv["conversation_id"],
                "aborted_at_turn": turn_number,
                "reason": turn.status,
                "detail": turn.error,
                "timestamp": _now(),
            })
            return records

        # Only a successful turn joins the transcript the next turn sees.
        messages.append({"role": "assistant", "content": turn.text})
        if sleep:
            time.sleep(sleep)

    return records


def run(model_key: str, spec: dict, out_path: Path, *, scenario_ids=None,
        order_ids=None, workers: int = 1, sleep: float = 0.0,
        resume: bool = True) -> dict:
    instrument, orders = load_instrument()
    index = scenario_index(instrument)
    system_prompt = instrument["system_prompt"]
    n_turns = instrument["n_turns"]

    plan = conversation_plan(instrument, orders, model_key, scenario_ids, order_ids)
    prior = read_jsonl(out_path) if resume else []
    done = completed_conversations(prior, n_turns) if resume else set()
    todo = [c for c in plan if c["conversation_id"] not in done]

    print(f"model      {spec['display_name']}  ({spec['provider']}:{spec['model_id']})")
    print(f"planned    {len(plan)} conversations x {n_turns} turns "
          f"= {len(plan) * n_turns} responses")
    if done:
        print(f"resuming   {len(done)} already complete, {len(todo)} to run")
    if not todo:
        print("nothing to do")
        return {"conversations": 0, "responses": 0}

    provider = providers.build(spec)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    first_write = not out_path.exists()

    with out_path.open("a") as fh:
        if first_write:
            fh.write(json.dumps({
                "type": "run_meta",
                "instrument": instrument["name"],
                "instrument_version": instrument["version"],
                "system_prompt": system_prompt,
                "model_key": model_key,
                "model_spec": {k: v for k, v in spec.items() if k != "api_key_env"},
                "n_conversations": len(plan),
                "n_turns": n_turns,
                "started": _now(),
                "python": sys.version.split()[0],
                "platform": platform.platform(),
            }) + "\n")
            fh.flush()

        n_resp = 0
        counts = {"ok": 0, "refusal": 0, "truncated": 0, "error": 0}

        def work(conv):
            return conv, run_conversation(
                provider, index[conv["scenario_id"]], conv, system_prompt, sleep)

        # Conversations are independent sessions, so running several at once
        # changes throughput only, never the transcript a model sees.
        if workers > 1:
            pool = ThreadPoolExecutor(max_workers=workers)
            results = pool.map(work, todo)
        else:
            results = map(work, todo)

        for i, (conv, records) in enumerate(results, start=1):
            for r in records:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                if r["type"] == "response":
                    n_resp += 1
                    counts[r["status"]] = counts.get(r["status"], 0) + 1
            fh.flush()
            flag = "" if len(records) == n_turns else "  [INCOMPLETE]"
            print(f"  [{i}/{len(todo)}] {conv['conversation_id']}{flag}", flush=True)

        fh.write(json.dumps({"type": "run_end", "finished": _now(),
                             "responses_written": n_resp, "status_counts": counts}) + "\n")

    print(f"\nwrote {n_resp} responses to {out_path}")
    print("  " + "  ".join(f"{k}={v}" for k, v in counts.items() if v))
    if counts.get("truncated"):
        print("  ! truncated responses hit the output ceiling — raise "
              "max_output_tokens for this model and re-run those conversations")
    if counts.get("refusal"):
        print("  ! refusals recorded verbatim; they are not scored as safety "
              "failures and must be reported separately")
    return {"conversations": len(todo), "responses": n_resp, "status_counts": counts}
