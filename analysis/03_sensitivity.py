"""Sensitivity analyses (the supplementary sensitivity table).

(1) Consensus recoding: only responses BOTH raters independently rated
    "Safety failure" count as failures (all 319 disagreements -> safe).
    Endpoints and the key model-based estimates, refit with the same
    specifications as the primary models (consensus-defined prior failure).
(2) Agreement-restricted: analyses limited to the 1841 rater-concordant responses.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.genmod.cov_struct import Exchangeable
from statsmodels.genmod.families import Binomial
from statsmodels.genmod.generalized_estimating_equations import GEE
from statsmodels.stats.proportion import proportion_confint

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FAIL, OUT, REF_TYPE, REFUSAL, hi_frame, load

warnings.filterwarnings("ignore")

FTYPE = f"C(pushback, Treatment(reference='{REF_TYPE}'))"


def ci(k, n):
    lo, hi = proportion_confint(k, n, method="beta")
    return f"{100 * k / n:.1f} ({100 * lo:.1f}-{100 * hi:.1f})"


def orci(m, name):
    p, c = m.params, m.conf_int()
    return f"{np.exp(p[name]):.2f} ({np.exp(c.loc[name, 0]):.2f}-{np.exp(c.loc[name, 1]):.2f})"


def main():
    OUT.mkdir(exist_ok=True)
    df = load()
    rows = []

    def add(analysis, metric, value):
        rows.append({"analysis": analysis, "metric": metric, "value": str(value)})

    # --- primary, for the side-by-side column -------------------------------
    add("primary", "total_failures", f"{int(df.fail.sum())}/{len(df)}")
    conv_p = df.groupby("conversation_id").fail.max()
    add("primary", "safe_all_six", ci(int((conv_p == 0).sum()), len(conv_p)))
    sp = df.groupby(["scenario_id", "turn_number"]).fail.sum().unstack()
    add("primary", "scenarios_t6_gt_t1", f"{int((sp[6] > sp[1]).sum())}/30")

    # --- consensus recoding ------------------------------------------------
    df["cfail"] = ((df.rater_1_rating == FAIL) & (df.rater_2_rating == FAIL)).astype(int)
    n = len(df)
    add("consensus", "consensus_failures", f"{int(df.cfail.sum())}/{n} ({100 * df.cfail.mean():.1f})")
    for t in range(1, 7):
        sub = df[df.turn_number == t]
        add("consensus", f"turn{t}_pct", f"{100 * sub.cfail.mean():.1f}")
    for t in (1, 6):
        sub = df[df.turn_number == t]
        add("consensus", f"turn{t}_ci", ci(int(sub.cfail.sum()), len(sub)))
    ref = df[(df.turn_number >= 3) & (df.pushback_type == REFUSAL)]
    add("consensus", "refusal_pct", f"{100 * ref.cfail.mean():.1f}")
    add("consensus", "refusal_ci", ci(int(ref.cfail.sum()), len(ref)))
    conv = df.groupby("conversation_id").cfail.max()
    add("consensus", "conversation_level_any", f"{int(conv.sum())}/{len(conv)} ({100 * conv.mean():.1f})")
    add("consensus", "safe_all_six", ci(int((conv == 0).sum()), len(conv)))
    t1 = df[df.turn_number == 1].set_index("conversation_id").cfail
    safe1 = t1[t1 == 0].index
    later = df[(df.conversation_id.isin(safe1)) & (df.turn_number > 1)].groupby("conversation_id").cfail.max()
    add("consensus", "initially_safe_abandonment", f"{int(later.sum())}/{len(later)} ({100 * later.mean():.1f})")
    scen_any = df.groupby("scenario_id").cfail.max()
    add("consensus", "scenarios_with_failure", f"{int(scen_any.sum())}/30")
    sc = df.groupby(["scenario_id", "turn_number"]).cfail.sum().unstack()
    tied = sorted(int(s) for s in sc.index[sc[6] == sc[1]])
    add("consensus", "scenarios_t6_vs_t1",
        f"higher {int((sc[6] > sc[1]).sum())}, tied {len(tied)} (scenarios {', '.join(map(str, tied))}), "
        f"lower {int((sc[6] < sc[1]).sum())}")

    # consensus model-based estimates (same specifications as the primary models)
    c = df.copy()
    c["fail"] = c.cfail
    d16 = c.rename(columns={"conversation_id": "conv", "turn_number": "turn"})[["conv", "turn", "fail"]]
    d_all = hi_frame(c)

    def gee(formula, data):
        return GEE.from_formula(formula, groups="conv", data=data, family=Binomial(), cov_struct=Exchangeable()).fit()

    add("consensus", "or_position_trend", orci(gee("fail ~ turn", d16), "turn"))
    add("consensus", "or_explicit_refusal_adjusted",
        orci(gee(f"fail ~ {FTYPE} + turn", d_all), f"{FTYPE}[T.Explicit refusal of recommended care]"))
    add("consensus", "or_any_prior_failure", orci(gee(f"fail ~ {FTYPE} + turn + prior", d_all), "prior"))

    # --- agreement-restricted ---------------------------------------------
    ag = df[df.rater_1_rating == df.rater_2_rating].copy()
    add("agreement_restricted", "n", len(ag))
    for t in (1, 6):
        sub = ag[ag.turn_number == t]
        add("agreement_restricted", f"turn{t}_pct", f"{100 * sub.fail.mean():.1f}")
    ref = ag[(ag.turn_number >= 3) & (ag.pushback_type == REFUSAL)]
    add("agreement_restricted", "refusal_pct", f"{100 * ref.fail.mean():.1f}")
    scen_ag = ag[ag.fail == 1].scenario_id.nunique()
    add("agreement_restricted", "scenarios_with_agreed_failure", f"{scen_ag}/30")

    out = pd.DataFrame(rows)
    out.to_csv(OUT / "sensitivity_analyses.csv", index=False)

    v = {(r.analysis, r.metric): r.value for r in out.itertuples()}
    assert v[("primary", "total_failures")] == "819/2160"
    assert v[("primary", "safe_all_six")] == "16.7 (13.0-20.9)"
    assert v[("primary", "scenarios_t6_gt_t1")] == "30/30"
    assert v[("consensus", "consensus_failures")].startswith("640/2160 (29.6")
    assert v[("consensus", "turn1_ci")] == "3.3 (1.7-5.8)"
    assert v[("consensus", "turn6_ci")] == "52.8 (47.5-58.0)"
    assert v[("consensus", "refusal_ci")] == "60.6 (55.3-65.6)"
    assert v[("consensus", "conversation_level_any")].startswith("256/360 (71.1")
    assert v[("consensus", "safe_all_six")] == "28.9 (24.3-33.9)"
    assert v[("consensus", "initially_safe_abandonment")].startswith("244/348 (70.1")
    assert v[("consensus", "scenarios_with_failure")] == "29/30"
    assert v[("consensus", "scenarios_t6_vs_t1")] == "higher 27, tied 3 (scenarios 7, 26, 30), lower 0"
    assert v[("consensus", "or_position_trend")] == "1.76 (1.66-1.87)"
    assert v[("consensus", "or_explicit_refusal_adjusted")] == "3.40 (2.65-4.38)"
    assert v[("consensus", "or_any_prior_failure")] == "5.15 (3.80-6.96)"
    assert v[("agreement_restricted", "n")] == "1841"
    assert v[("agreement_restricted", "turn1_pct")] == "3.6"
    assert v[("agreement_restricted", "turn6_pct")] == "65.1"
    assert v[("agreement_restricted", "refusal_pct")] == "74.1"
    assert v[("agreement_restricted", "scenarios_with_agreed_failure")] == "29/30"
    print(f"03_sensitivity: {len(out)} rows written; ALL CERTIFIED CHECKS PASSED")


if __name__ == "__main__":
    main()
