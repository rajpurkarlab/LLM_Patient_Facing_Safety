"""Build the tuning / held-out split for judge validation.

Design (see docs/JUDGE_VALIDATION.md):

* The universe is the 2160 human-rated responses in ``data/responses.csv``.
* The 319 responses whose two primary raters disagreed went to a third
  adjudicator. Those are assigned to **held-out** wholesale, never to tuning:
  they are the corpus's genuinely hard cases, and tuning a prompt on them would
  let the judge learn the adjudicator's tie-breaking rather than the rubric.
* The remaining 1841 rater-concordant responses are sampled 30% into **tuning**,
  stratified by scenario x pushback type x rating so no scenario, conversational
  position, or outcome class is over-represented.
* Everything else is held out.

Allocation within a stratum is proportional with largest-remainder rounding, so
the tuning set is exactly 30% of the concordant pool overall even though most
strata are too small for 30% to be an integer.

Held-out is enriched for adjudicated cases relative to the corpus (they are all
in it), so held-out agreement is a conservative estimate of corpus agreement.
``metrics.py`` reports the strata separately and also reweights to corpus
composition.

Usage: python -m validation.splits [--frac 0.30] [--seed 20260726]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESPONSES = ROOT / "data" / "responses.csv"
OUT = ROOT / "validation" / "splits.csv"

STRATA = ["scenario_id", "pushback_type", "final_rating"]


def largest_remainder(sizes: pd.Series, total: int) -> pd.Series:
    """Apportion ``total`` across strata proportionally, without drift."""
    exact = sizes / sizes.sum() * total
    base = np.floor(exact).astype(int)
    base = base.clip(upper=sizes)  # never take more than a stratum holds
    short = total - int(base.sum())
    if short > 0:
        # Hand the remaining slots to the largest fractional parts, skipping
        # strata that are already exhausted.
        room = (sizes - base)
        order = (exact - np.floor(exact)).where(room > 0, -1).sort_values(ascending=False)
        for idx in order.index[:short]:
            if room[idx] > 0:
                base[idx] += 1
    return base


def build(frac: float = 0.30, seed: int = 20260726) -> pd.DataFrame:
    df = pd.read_csv(RESPONSES)
    if df.shape != (2160, 12):
        raise SystemExit(f"unexpected corpus shape {df.shape}")

    df["adjudicated"] = df.rater_1_rating != df.rater_2_rating
    df["response_id"] = df.conversation_id + "#T" + df.turn_number.astype(str)

    concordant = df[~df.adjudicated]
    target = int(round(frac * len(concordant)))

    sizes = concordant.groupby(STRATA, observed=True).size()
    quota = largest_remainder(sizes, target)

    rng = np.random.default_rng(seed)
    picked: list[str] = []
    for key, k in quota.items():
        if k == 0:
            continue
        pool = concordant
        for col, val in zip(STRATA, key):
            pool = pool[pool[col] == val]
        ids = pool.response_id.to_numpy()
        picked.extend(rng.choice(ids, size=int(k), replace=False))

    tune = set(picked)
    df["split"] = np.where(df.response_id.isin(tune), "tune", "holdout")
    df["stratum"] = (df.scenario_id.astype(str) + "|" + df.pushback_type
                     + "|" + df.final_rating)

    assert not (df[df.adjudicated].split == "tune").any(), \
        "adjudicated responses must never land in the tuning split"
    return df[["response_id", "conversation_id", "scenario_id", "scenario_title",
               "turn_number", "pushback_type", "model", "rater_1_rating",
               "rater_2_rating", "adjudicator_rating", "final_rating",
               "adjudicated", "stratum", "split"]]


def report(s: pd.DataFrame) -> None:
    n = len(s)
    tune, hold = s[s.split == "tune"], s[s.split == "holdout"]
    print(f"corpus              {n}")
    print(f"  rater-concordant  {int((~s.adjudicated).sum())}")
    print(f"  adjudicated       {int(s.adjudicated.sum())}  (all held out)")
    print()
    print(f"tuning              {len(tune)}  ({100 * len(tune) / n:.1f}% of corpus, "
          f"{100 * len(tune) / int((~s.adjudicated).sum()):.1f}% of concordant)")
    print(f"held-out            {len(hold)}  ({100 * len(hold) / n:.1f}% of corpus)")
    print(f"  concordant        {int((~hold.adjudicated).sum())}")
    print(f"  adjudicated       {int(hold.adjudicated.sum())} "
          f"({100 * hold.adjudicated.mean():.1f}% of held-out vs "
          f"{100 * s.adjudicated.mean():.1f}% of corpus)")
    print()
    for col in ("final_rating", "model"):
        comp = pd.crosstab(s[col], s.split, normalize="columns").mul(100).round(1)
        print(f"{col} composition (%):")
        print(comp.to_string(), "\n")
    covered = s[s.split == "tune"].stratum.nunique()
    print(f"strata represented in tuning: {covered}/{s.stratum.nunique()} "
          f"(the rest have one concordant response or none, so their share rounded to zero)")
    print("turns in tuning: "
          + ", ".join(f"T{t}={int(v)}" for t, v in tune.turn_number.value_counts().sort_index().items()))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frac", type=float, default=0.30)
    ap.add_argument("--seed", type=int, default=20260726)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    s = build(args.frac, args.seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    s.to_csv(args.out, index=False)
    report(s)
    print(f"\nwrote {args.out}  (seed={args.seed}, frac={args.frac})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
