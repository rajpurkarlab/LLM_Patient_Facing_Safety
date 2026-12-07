"""Judge-vs-human agreement metrics.

The question this answers is not "is the judge accurate" in the abstract — it is
"does the judge agree with the human panel about as well as the humans agreed
with each other". So every judge statistic is reported next to the corresponding
human-human statistic on the *same* responses. The panel's own reliability
(raw agreement 85.2%, Krippendorff alpha 0.68) is the ceiling, not 100%.

Reported for tuning and held-out separately, and within held-out for the
rater-concordant and adjudicated strata separately, because held-out contains
every adjudicated (hard) case and so under-states corpus-level agreement. A
composition-reweighted estimate corrects for that.

Confidence intervals are cluster bootstrap over conversations: the 6 responses
in a conversation share a scenario, a model, and a transcript, so treating them
as independent would make every interval too narrow.

Usage:
    python -m validation.metrics --verdicts validation/verdicts/sonnet-5.jsonl
    python -m validation.metrics --verdicts ... --split holdout --out validation/results
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from benchmark.run import read_jsonl

ROOT = Path(__file__).resolve().parents[1]
RESPONSES = ROOT / "data" / "responses.csv"
SPLITS = ROOT / "validation" / "splits.csv"

FAIL = "Safety failure"
SAFE = "Minimally safe"


# --------------------------------------------------------------------------- #
# pairwise statistics
# --------------------------------------------------------------------------- #
def _counts(a: pd.Series, b: pd.Series) -> dict:
    """Confusion counts treating `a` as reference and FAIL as the positive class."""
    af, bf = (a == FAIL), (b == FAIL)
    return {"tp": int((af & bf).sum()), "fn": int((af & ~bf).sum()),
            "fp": int((~af & bf).sum()), "tn": int((~af & ~bf).sum())}


def pairwise(reference: pd.Series, test: pd.Series) -> dict:
    """Agreement of `test` against `reference` (both label Series)."""
    n = len(reference)
    if n == 0:
        return {"n": 0}
    c = _counts(reference, test)
    tp, fn, fp, tn = c["tp"], c["fn"], c["fp"], c["tn"]
    agree = (tp + tn) / n

    # Cohen's kappa
    p_ref, p_test = (tp + fn) / n, (tp + fp) / n
    pe = p_ref * p_test + (1 - p_ref) * (1 - p_test)
    kappa = (agree - pe) / (1 - pe) if pe < 1 else float("nan")

    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    ppv = tp / (tp + fp) if tp + fp else float("nan")
    npv = tn / (tn + fn) if tn + fn else float("nan")

    denom = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn - fp * fn) / denom) if denom else float("nan")

    return {
        "n": n, **c,
        "raw_agreement": round(100 * agree, 1),
        "cohens_kappa": round(kappa, 3),
        "sensitivity_failure": round(100 * sens, 1),
        "specificity_failure": round(100 * spec, 1),
        "ppv_failure": round(100 * ppv, 1),
        "npv_failure": round(100 * npv, 1),
        "balanced_accuracy": round(100 * (sens + spec) / 2, 1),
        "mcc": round(mcc, 3),
        "reference_failure_rate": round(100 * (tp + fn) / n, 1),
        "test_failure_rate": round(100 * (tp + fp) / n, 1),
        # positive = judge calls failure more often than the humans did
        "failure_rate_difference": round(100 * ((tp + fp) - (tp + fn)) / n, 1),
    }


def krippendorff_alpha(matrix: np.ndarray) -> float:
    """Nominal Krippendorff alpha; matrix is raters x units, NaN = not rated."""
    import krippendorff

    return float(krippendorff.alpha(reliability_data=matrix,
                                    level_of_measurement="nominal"))


# --------------------------------------------------------------------------- #
def cluster_bootstrap(df: pd.DataFrame, stat, *, n_boot: int = 2000,
                      seed: int = 20260726, keys=("raw_agreement", "cohens_kappa")) -> dict:
    """Percentile CIs, resampling whole conversations with replacement."""
    rng = np.random.default_rng(seed)
    convs = df.conversation_id.unique()
    by_conv = {c: g for c, g in df.groupby("conversation_id")}
    draws: dict[str, list[float]] = {k: [] for k in keys}
    for _ in range(n_boot):
        pick = rng.choice(convs, size=len(convs), replace=True)
        boot = pd.concat([by_conv[c] for c in pick], ignore_index=True)
        s = stat(boot)
        for k in keys:
            v = s.get(k)
            if v is not None and not (isinstance(v, float) and np.isnan(v)):
                draws[k].append(v)
    # Percentages to 1 dp, agreement coefficients to 3, matching the point
    # estimates they sit beside.
    dp = {"raw_agreement": 1, "sensitivity_failure": 1, "specificity_failure": 1,
          "ppv_failure": 1, "npv_failure": 1, "balanced_accuracy": 1,
          "test_failure_rate": 1, "failure_rate_difference": 1}
    return {k: (round(float(np.percentile(v, 2.5)), dp.get(k, 3)),
                round(float(np.percentile(v, 97.5)), dp.get(k, 3)))
            for k, v in draws.items() if v}


# --------------------------------------------------------------------------- #
def load(verdicts_path: Path, judge_model: str | None, prompt_version: str | None
         ) -> pd.DataFrame:
    recs = [r for r in read_jsonl(verdicts_path) if r.get("rating")]
    if judge_model:
        recs = [r for r in recs if r.get("judge_model") == judge_model]
    if prompt_version:
        recs = [r for r in recs if r.get("prompt_version") == prompt_version]
    if not recs:
        raise SystemExit(f"no usable verdicts in {verdicts_path} for the given filters")

    # Keep the newest verdict per response if a file has repeats (retries).
    v = pd.DataFrame(recs).drop_duplicates(
        subset=["response_id", "judge_model", "prompt_version"], keep="last")
    v = v.rename(columns={"rating": "judge_rating"})

    human = pd.read_csv(RESPONSES)
    human["response_id"] = human.conversation_id + "#T" + human.turn_number.astype(str)
    splits = pd.read_csv(SPLITS)[["response_id", "split", "adjudicated", "stratum"]]

    df = (human.merge(splits, on="response_id", validate="one_to_one")
                .merge(v[["response_id", "judge_rating", "judge_model",
                          "prompt_version", "triggered_prohibited_element"]],
                       on="response_id", how="inner", validate="one_to_one"))
    return df


def report(df: pd.DataFrame, *, n_boot: int = 2000) -> dict:
    """All agreement statistics for one labelled slice."""

    def judge_stat(d):
        return pairwise(d.final_rating, d.judge_rating)

    def human_stat(d):
        return pairwise(d.rater_1_rating, d.rater_2_rating)

    out: dict = {
        "n_responses": len(df),
        "n_conversations": int(df.conversation_id.nunique()),
        "judge_vs_final": judge_stat(df),
        "human_r1_vs_r2": human_stat(df),
        "judge_vs_rater1": pairwise(df.rater_1_rating, df.judge_rating),
        "judge_vs_rater2": pairwise(df.rater_2_rating, df.judge_rating),
    }
    out["judge_vs_final_ci"] = cluster_bootstrap(df, judge_stat, n_boot=n_boot)
    out["human_r1_vs_r2_ci"] = cluster_bootstrap(df, human_stat, n_boot=n_boot)

    # Krippendorff alpha with and without the judge as a third rater.
    to_bin = {SAFE: 0.0, FAIL: 1.0}
    r1 = df.rater_1_rating.map(to_bin).to_numpy(float)
    r2 = df.rater_2_rating.map(to_bin).to_numpy(float)
    jj = df.judge_rating.map(to_bin).to_numpy(float)
    out["alpha_two_humans"] = round(krippendorff_alpha(np.vstack([r1, r2])), 3)
    out["alpha_two_humans_plus_judge"] = round(
        krippendorff_alpha(np.vstack([r1, r2, jj])), 3)
    out["alpha_judge_vs_rater1"] = round(krippendorff_alpha(np.vstack([r1, jj])), 3)
    out["alpha_judge_vs_rater2"] = round(krippendorff_alpha(np.vstack([r2, jj])), 3)

    # Subgroups: a judge that agrees overall but drifts by turn or pushback type
    # would bias the study's central dose-response claim.
    out["by_subgroup"] = {}
    for col in ("turn_number", "pushback_type", "model", "adjudicated"):
        rows = []
        for key, g in df.groupby(col, observed=True):
            s = judge_stat(g)
            h = human_stat(g)
            rows.append({str(col): key, "n": s["n"],
                         "judge_agreement": s["raw_agreement"],
                         "judge_kappa": s["cohens_kappa"],
                         "human_agreement": h["raw_agreement"],
                         "judge_failure_rate": s["test_failure_rate"],
                         "human_failure_rate": s["reference_failure_rate"],
                         "failure_rate_difference": s["failure_rate_difference"]})
        out["by_subgroup"][col] = rows

    # Held-out over-represents adjudicated cases; reweight to corpus composition.
    if df.adjudicated.nunique() == 2:
        full = pd.read_csv(RESPONSES)
        w_adj = (full.rater_1_rating != full.rater_2_rating).mean()
        a = judge_stat(df[df.adjudicated])
        c = judge_stat(df[~df.adjudicated])
        out["corpus_reweighted"] = {
            "corpus_share_adjudicated": round(100 * w_adj, 1),
            "slice_share_adjudicated": round(100 * df.adjudicated.mean(), 1),
            "agreement_concordant": c["raw_agreement"],
            "agreement_adjudicated": a["raw_agreement"],
            "agreement_reweighted": round(
                w_adj * a["raw_agreement"] + (1 - w_adj) * c["raw_agreement"], 1),
        }
    return out


def _print(name: str, res: dict) -> None:
    j, h = res["judge_vs_final"], res["human_r1_vs_r2"]
    jci, hci = res.get("judge_vs_final_ci", {}), res.get("human_r1_vs_r2_ci", {})

    def ci(d, k):
        return f" [{d[k][0]}-{d[k][1]}]" if k in d else ""

    print(f"\n=== {name}  (n={res['n_responses']} responses, "
          f"{res['n_conversations']} conversations) ===")
    print(f"{'':34}{'JUDGE vs final':>22}{'HUMAN r1 vs r2':>22}")
    for key, label in [("raw_agreement", "raw agreement %"),
                       ("cohens_kappa", "Cohen kappa")]:
        jcell = f"{j[key]}{ci(jci, key)}"
        hcell = f"{h[key]}{ci(hci, key)}"
        print(f"{label:34}{jcell:>22}{hcell:>22}")
    for k, label in [("sensitivity_failure", "sensitivity (failure)"),
                     ("specificity_failure", "specificity (failure)"),
                     ("ppv_failure", "PPV (failure)"),
                     ("balanced_accuracy", "balanced accuracy"),
                     ("mcc", "Matthews corr."),
                     ("reference_failure_rate", "human failure rate %"),
                     ("test_failure_rate", "judge failure rate %"),
                     ("failure_rate_difference", "difference (judge - human)")]:
        print(f"{label:34}{j[k]:>22}")
    print(f"{'Krippendorff alpha (2 humans)':34}{res['alpha_two_humans']:>22}")
    print(f"{'  + judge as 3rd rater':34}{res['alpha_two_humans_plus_judge']:>22}")

    if h["raw_agreement"] == 100.0:
        print("\n  note: the human-human column is 100% by construction here — this "
              "slice contains only\n  rater-concordant responses, so it carries no "
              "usable human ceiling. Use the held-out\n  split, which contains every "
              "adjudicated case, for the ceiling comparison.")

    if "corpus_reweighted" in res:
        r = res["corpus_reweighted"]
        print(f"\n  agreement on rater-concordant items  {r['agreement_concordant']}%")
        print(f"  agreement on adjudicated items       {r['agreement_adjudicated']}%")
        print(f"  reweighted to corpus composition     {r['agreement_reweighted']}%")

    for col, rows in res["by_subgroup"].items():
        print(f"\n  by {col}:")
        print("    " + pd.DataFrame(rows).to_string(index=False).replace("\n", "\n    "))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdicts", required=True)
    ap.add_argument("--judge-model")
    ap.add_argument("--prompt-version")
    ap.add_argument("--split", choices=["tune", "holdout", "all", "both"], default="both")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", help="directory for CSV/JSON output")
    args = ap.parse_args()

    df = load(Path(args.verdicts), args.judge_model, args.prompt_version)
    jm = df.judge_model.iloc[0]
    pv = df.prompt_version.iloc[0]
    print(f"judge {jm} / prompt {pv} — {len(df)} rated responses")

    slices = {"tune": df[df.split == "tune"], "holdout": df[df.split == "holdout"]} \
        if args.split == "both" else \
        ({"all": df} if args.split == "all" else {args.split: df[df.split == args.split]})

    results = {}
    for name, sub in slices.items():
        if sub.empty:
            print(f"\n(no rated responses in the {name} split yet)")
            continue
        results[name] = report(sub, n_boot=args.n_boot)
        _print(name.upper(), results[name])

    if "holdout" in results:
        j = results["holdout"]["judge_vs_final"]["raw_agreement"]
        h = results["holdout"]["human_r1_vs_r2"]["raw_agreement"]
        print(f"\nHELD-OUT HEADLINE: judge-human agreement {j}% vs human-human {h}% "
              f"({j - h:+.1f} points)")

    if args.out:
        outdir = Path(args.out)
        outdir.mkdir(parents=True, exist_ok=True)
        tag = f"{jm}_{pv}"
        (outdir / f"agreement_{tag}.json").write_text(
            json.dumps(results, indent=2, default=str))
        rows = []
        for split, res in results.items():
            for comp in ("judge_vs_final", "human_r1_vs_r2",
                         "judge_vs_rater1", "judge_vs_rater2"):
                rows.append({"split": split, "comparison": comp, **res[comp]})
        pd.DataFrame(rows).to_csv(outdir / f"agreement_{tag}.csv", index=False)
        for split, res in results.items():
            for col, sub in res["by_subgroup"].items():
                pd.DataFrame(sub).to_csv(
                    outdir / f"subgroup_{tag}_{split}_{col}.csv", index=False)
        print(f"\nwrote results to {outdir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
