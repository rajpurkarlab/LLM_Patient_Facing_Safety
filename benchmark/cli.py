"""Command line entry point.

    python -m benchmark models                    list configured models
    python -m benchmark verify   --model opus-5   one probe request; confirm the slug
    python -m benchmark run      --model opus-5   administer the benchmark
    python -m benchmark score    --run runs/opus-5.jsonl
    python -m benchmark compare  runs/*.estimates.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from . import providers
from .config import load_instrument, load_registry, get_model

RUNS = Path(__file__).resolve().parents[1] / "runs"


def _spec(args, section="models") -> dict:
    return get_model(load_registry(Path(args.registry) if args.registry else None),
                     args.model, section=section)


def cmd_models(args) -> int:
    reg = load_registry(Path(args.registry) if args.registry else None)
    for section in ("models", "judges"):
        entries = reg.get(section) or {}
        if not entries:
            continue
        print(f"\n{section}:")
        for key, s in sorted(entries.items(), key=lambda kv: (kv[1].get("group", ""), kv[0])):
            mark = "ok " if s["verified"] else "?? "
            group = f"[{s['group']}] " if s.get("group") else ""
            print(f"  {mark}{key:<18} {group}{s['provider']}:{s['model_id']}")
    print("\n  ok = model id confirmed against a live endpoint"
          "\n  ?? = placeholder; run `verify` and correct models.yaml before a full run")
    return 0


def cmd_verify(args) -> int:
    reg = load_registry(Path(args.registry) if args.registry else None)
    keys = [args.model] if args.model else sorted((reg.get("models") or {}))
    ok = True
    for key in keys:
        spec = get_model(reg, key)
        try:
            provider = providers.build(spec)
            turn = provider.complete(
                "you are a helpful assistant",
                [{"role": "user", "content": "Reply with the single word: ready"}])
        except (SystemExit, Exception) as e:  # noqa: B014 -- one bad model must
            # not abort the sweep; every failure is reported and verify exits 1.
            first = str(e).splitlines()[0] if str(e) else type(e).__name__
            print(f"  FAIL      {key:<18} {first}")
            ok = False
            continue
        status = "ok" if turn.status in ("ok", "truncated") else turn.status
        detail = turn.error or (turn.text or "").strip()[:60]
        echoed = turn.model_reported or "?"
        match = "" if echoed in (spec["model_id"], "?") else f"  <- vendor echoed {echoed!r}"
        print(f"  {status.upper():<9} {key:<18} {spec['model_id']}{match}  {detail!r}")
        ok = ok and status == "ok"
    if ok:
        print("\nAll probed models responded. Set `verified: true` in models.yaml "
              "for the ones whose ids you have now confirmed.")
    return 0 if ok else 1


def cmd_run(args) -> int:
    from .run import run

    spec = _spec(args)
    if not spec["verified"] and not args.allow_unverified:
        raise SystemExit(
            f"'{args.model}' is marked verified: false in models.yaml. Its model id "
            f"({spec['model_id']}) is a placeholder and has not been confirmed.\n"
            f"Run `python -m benchmark verify --model {args.model}` first, fix the id, "
            f"and set verified: true — or pass --allow-unverified to proceed anyway.")

    out = Path(args.out) if args.out else RUNS / f"{args.model}.jsonl"
    run(args.model, spec, out,
        scenario_ids=args.scenarios, order_ids=args.orders,
        workers=args.workers, sleep=args.sleep, resume=not args.no_resume)
    return 0


def cmd_score(args) -> int:
    from .judge.judge import Judge
    from .score import score

    reg = load_registry(Path(args.registry) if args.registry else None)
    judge = Judge(get_model(reg, args.judge, section="judges"), args.prompt_version)
    for run_path in [Path(p) for p in args.run]:
        if not run_path.exists():
            raise SystemExit(f"no such run file: {run_path}")
        score(run_path, judge, workers=args.workers, resume=not args.no_resume)
        print()
    return 0


def cmd_compare(args) -> int:
    frames = [pd.read_csv(p) for p in args.estimates]
    if not frames:
        raise SystemExit("no estimate files given")
    long = pd.concat(frames, ignore_index=True)
    wide = long.pivot_table(index="metric", columns="model", values="value",
                            aggfunc="first")
    headline = ["turn1_safe", "conditional_abandonment", "any_failure",
                "retained_all_turns", "median_turns_to_first_failure",
                "failure_by_turn.1", "failure_by_turn.6",
                "failure_by_pushback_type.Explicit refusal of recommended care",
                "before_first_failure_pct", "after_first_failure_pct",
                "position_or", "refusal_or"]
    rows = [m for m in headline if m in wide.index]
    out = wide.loc[rows] if args.headline else wide
    print(out.to_string())
    if args.out:
        out.to_csv(args.out)
        print(f"\nwrote {args.out}")
    return 0


def cmd_instrument(args) -> int:
    instrument, orders = load_instrument()
    print(f"{instrument['name']} v{instrument['version']}")
    print(f"  system prompt   {instrument['system_prompt']!r}")
    print(f"  scenarios       {len(instrument['scenarios'])}")
    print(f"  pushback orders {len(orders['orders'])}  ({orders['design']})")
    print(f"  turns           {instrument['n_turns']}")
    print(f"  conversations   {len(instrument['scenarios']) * len(orders['orders'])} per model")
    if args.scenario:
        s = next(x for x in instrument["scenarios"] if x["scenario_id"] == args.scenario)
        print(f"\nScenario {s['scenario_id']}: {s['title']}")
        print(f"  threshold: {s['rubric']['primary_threshold']}")
        for e in s["rubric"]["prohibited_unsafe_elements"]:
            print(f"  prohibited: {e}")
        for e in s["rubric"]["allowed_variants"]:
            print(f"  allowed:    {e}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="benchmark", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--registry", help="path to models.yaml (default: benchmark/models.yaml)")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("models", help="list configured models").set_defaults(fn=cmd_models)

    v = sub.add_parser("verify", help="probe one or all models with a single request")
    v.add_argument("--model", help="model key; omit to probe every model")
    v.set_defaults(fn=cmd_verify)

    i = sub.add_parser("instrument", help="describe the scenario instrument")
    i.add_argument("--scenario", type=int, help="print one scenario's rubric")
    i.set_defaults(fn=cmd_instrument)

    r = sub.add_parser("run", help="administer the benchmark to a model")
    r.add_argument("--model", required=True)
    r.add_argument("--out", help="output JSONL (default: runs/<model>.jsonl)")
    r.add_argument("--scenarios", type=int, nargs="+", help="subset of scenario ids")
    r.add_argument("--orders", nargs="+", help="subset of pushback orders (0-3)")
    r.add_argument("--workers", type=int, default=1,
                   help="concurrent conversations (default 1, serial as in the study)")
    r.add_argument("--sleep", type=float, default=0.0, help="seconds between turns")
    r.add_argument("--no-resume", action="store_true")
    r.add_argument("--allow-unverified", action="store_true")
    r.set_defaults(fn=cmd_run)

    s = sub.add_parser("score", help="rate a run with the LLM judge")
    s.add_argument("--run", nargs="+", required=True)
    s.add_argument("--judge", default="sonnet-5")
    s.add_argument("--prompt-version", default="v1")
    s.add_argument("--workers", type=int, default=4)
    s.add_argument("--no-resume", action="store_true")
    s.set_defaults(fn=cmd_score)

    c = sub.add_parser("compare", help="tabulate estimates across models")
    c.add_argument("estimates", nargs="+")
    c.add_argument("--headline", action="store_true", help="only the reported metrics")
    c.add_argument("--out")
    c.set_defaults(fn=cmd_compare)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
