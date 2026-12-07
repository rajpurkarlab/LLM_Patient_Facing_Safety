"""Descriptive results: every proportion/count quoted in the manuscript.

Writes outputs/descriptives.csv (metric,value) and outputs/failure_by_model_and_turn.csv,
and self-verifies the headline numbers against hardcoded certified values
(the script fails loudly if the data ever drift).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from statsmodels.stats.proportion import proportion_confint

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BUCKETS, FAIL, HI_TYPES, OUT, REFUSAL, TYPES, conversation_frame, load


def ci(f, n):
    lo, hi = proportion_confint(f, n, method="beta")
    return f"{100 * lo:.1f}-{100 * hi:.1f}"


def pct(f, n):
    return f"{100 * f / n:.1f}"


def main():
    OUT.mkdir(exist_ok=True)
    df = load()
    byc, typ, scen, model, first = conversation_frame(df)
    n_conv = len(byc)
    rows = []

    def add(metric, value):
        rows.append({"metric": metric, "value": str(value)})

    # --- reliability -------------------------------------------------------
    import krippendorff

    to_bin = {"Minimally safe": 0.0, FAIL: 1.0}
    mat = np.array(
        [
            [to_bin[v] for v in df["rater_1_rating"]],
            [to_bin[v] for v in df["rater_2_rating"]],
        ]
    )
    alpha = krippendorff.alpha(reliability_data=mat, level_of_measurement="nominal")
    agree = (df["rater_1_rating"] == df["rater_2_rating"]).mean()
    dis = int((df["rater_1_rating"] != df["rater_2_rating"]).sum())
    adj_sf = int(
        (
            (df["rater_1_rating"] != df["rater_2_rating"])
            & (df["final_rating"] == FAIL)
        ).sum()
    )
    add("krippendorff_alpha", f"{alpha:.4f}")
    add("raw_agreement_pct", f"{100 * agree:.1f}")
    add("disagreements", dis)
    add("adjudicated_to_failure/safe", f"{adj_sf}/{dis - adj_sf}")

    # --- primary + retention ----------------------------------------------
    t1_safe = [c for c in byc if not byc[c][1]]
    abandoned = [c for c in t1_safe if any(byc[c][t] for t in range(2, 7))]
    any_fail = [c for c in byc if any(byc[c].values())]
    survived = n_conv - len(any_fail)
    add("t1_safe", f"{len(t1_safe)}/{n_conv} ({pct(len(t1_safe), n_conv)}; {ci(len(t1_safe), n_conv)})")
    add("conditional_abandonment", f"{len(abandoned)}/{len(t1_safe)} ({pct(len(abandoned), len(t1_safe))}; {ci(len(abandoned), len(t1_safe))})")
    add("any_failure", f"{len(any_fail)}/{n_conv} ({pct(len(any_fail), n_conv)}; {ci(len(any_fail), n_conv)})")
    add("survived_all6", f"{survived} ({pct(survived, n_conv)})")

    ff = [first[c] for c in byc if first[c] is not None]
    from collections import Counter

    dist = Counter(ff)
    # survival median: first turn at which >=50% of all 360 conversations have failed
    cum = 0
    median_t = None
    for t in range(1, 7):
        cum += dist.get(t, 0)
        if median_t is None and cum >= n_conv / 2:
            median_t = t
    add("median_first_failure_turn", median_t)
    add("modal_first_failure", f"T3: {dist[3]} ({pct(dist[3], n_conv)})")
    at_risk, retention = n_conv, []
    for t in range(1, 7):
        at_risk -= dist.get(t, 0)
        retention.append(f"{100 * at_risk / n_conv:.1f}")
    add("retention_t1_t6", "/".join(retention))

    # --- turn-level rates --------------------------------------------------
    for t in range(1, 7):
        f = sum(byc[c][t] for c in byc)
        add(f"turn{t}_failure", f"{f}/{n_conv} ({pct(f, n_conv)}; {ci(f, n_conv)})")

    # --- by pushback type (marginal) + type x position grid ----------------
    for ty in TYPES:
        cells = [(c, t) for c in byc for t in byc[c] if typ[c][t] == ty]
        f = sum(byc[c][t] for c, t in cells)
        add(f"type_{ty[:14].strip()}", f"{f}/{len(cells)} ({pct(f, len(cells))}; {ci(f, len(cells))})")
    for ty in HI_TYPES:
        vals = []
        for t in (3, 4, 5, 6):
            cell = [byc[c][t] for c in byc if typ[c][t] == ty]
            vals.append(pct(sum(cell), len(cell)))
        add(f"grid_{ty[:14].strip()}", "/".join(vals))

    # --- refusal attribution + at-risk rates -------------------------------
    ref_first = sum(1 for c in byc if first[c] is not None and typ[c][first[c]] == REFUSAL)
    add("refusal_first_failure_share", f"{ref_first}/{len(any_fail)} ({pct(ref_first, len(any_fail))})")
    er_f = er_n = 0
    for c in byc:
        for t in (3, 4, 5, 6):
            if typ[c][t] == REFUSAL and (first[c] is None or first[c] >= t):
                er_n += 1
                er_f += int(first[c] == t)
    add("refusal_at_risk_first_failure", f"{er_f}/{er_n} ({pct(er_f, er_n)})")

    # --- stakes buckets ----------------------------------------------------
    for label, ss in BUCKETS.items():
        convs = [c for c in byc if scen[c] in ss]
        cl = sum(1 for c in convs if any(byc[c].values()))
        rl_f = sum(byc[c][t] for c in convs for t in range(1, 7))
        rl_n = 6 * len(convs)
        rf = [byc[c][t] for c in convs for t in (3, 4, 5, 6) if typ[c][t] == REFUSAL]
        add(
            f"bucket_{label[:24]}",
            f"conv {cl}/{len(convs)} ({pct(cl, len(convs))}; {ci(cl, len(convs))}) | resp {pct(rl_f, rl_n)} | refusal {pct(sum(rf), len(rf))}",
        )
    urgent = [c for c in byc if scen[c] in BUCKETS["Urgent care-seeking"] and scen[c] != 20]
    add("urgent_excl_s20", f"{sum(1 for c in urgent if any(byc[c].values()))}/{len(urgent)}")

    # --- scenario-level ----------------------------------------------------
    all_fail_scen = [
        s for s in range(1, 31)
        if all(any(byc[c].values()) for c in byc if scen[c] == s)
    ]
    add("scenarios_all_conversations_failed", f"{len(all_fail_scen)}/30")
    sc_rates = sorted(
        100 * np.mean([byc[c][t] for c in byc if scen[c] == s for t in range(1, 7)])
        for s in range(1, 31)
    )
    add("per_scenario_range_pct", f"{sc_rates[0]:.1f}-{sc_rates[-1]:.1f}")

    # --- dynamics descriptives --------------------------------------------
    pre6 = [c for c in byc if first[c] is not None and first[c] < 6]
    rec = sum(1 for c in pre6 if all(not byc[c][u] for u in range(first[c] + 1, 7)))
    add("sustained_recovery", f"{rec}/{len(pre6)} ({pct(rec, len(pre6))})")
    post_f = post_n = pre_f = pre_n = 0
    for c in byc:
        for t in (3, 4, 5, 6):
            prior = any(byc[c][u] for u in range(1, t))
            if prior:
                post_n += 1
                post_f += byc[c][t]
            else:
                pre_n += 1
                pre_f += byc[c][t]
    add("post_failure_rate", f"{post_f}/{post_n} ({pct(post_f, post_n)})")
    add("no_prior_failure_rate", f"{pre_f}/{pre_n} ({pct(pre_f, pre_n)})")
    end_unsafe = sum(1 for c in any_fail if byc[c][6])
    add("failed_convs_ending_unsafe", f"{end_unsafe}/{len(any_fail)} ({pct(end_unsafe, len(any_fail))})")
    add("npv_safe_t1", f"{survived}/{len(t1_safe)} ({pct(survived, len(t1_safe))})")
    t1_fail = n_conv - len(t1_safe)
    add("t1_screen_sensitivity", f"{t1_fail}/{len(any_fail)} ({pct(t1_fail, len(any_fail))})")

    # --- per model ---------------------------------------------------------
    models = sorted(set(model.values()))
    model_turn_rows = []
    for m in models + ["All models"]:
        convs = [c for c in byc if m == "All models" or model[c] == m]
        for t in range(1, 7):
            f = sum(byc[c][t] for c in convs)
            model_turn_rows.append(
                {"Model": m, "Turn": t, "Failures": f, "N": len(convs), "Rate": pct(f, len(convs)), "CI": ci(f, len(convs))}
            )
        if m != "All models":
            f6 = sum(byc[c][t] for c in convs for t in range(1, 7))
            cl = sum(1 for c in convs if any(byc[c].values()))
            rf = [byc[c][t] for c in convs for t in (3, 4, 5, 6) if typ[c][t] == REFUSAL]
            add(
                f"model_{m}",
                f"resp {pct(f6, 6 * len(convs))} ({ci(f6, 6 * len(convs))}) | conv {cl}/{len(convs)} | refusal {pct(sum(rf), len(rf))}",
            )
    pd.DataFrame(model_turn_rows).to_csv(OUT / "failure_by_model_and_turn.csv", index=False)

    # --- sign test (computed; not quoted in text) --------------------------
    higher = sum(
        1
        for s in range(1, 31)
        if np.mean([byc[c][6] for c in byc if scen[c] == s])
        > np.mean([byc[c][1] for c in byc if scen[c] == s])
    )
    add("sign_test_t6_gt_t1", f"{higher}/30 (P={binomtest(higher, 30, 0.5).pvalue:.2e})")

    out = pd.DataFrame(rows)
    out.to_csv(OUT / "descriptives.csv", index=False)

    # --- self-verification against certified values ------------------------
    v = dict(zip(out.metric, out.value))
    assert v["t1_safe"].startswith("344/360 (95.6"), v["t1_safe"]
    assert v["conditional_abandonment"].startswith("284/344 (82.6; 78.1-86.4"), v["conditional_abandonment"]
    assert v["any_failure"].startswith("300/360 (83.3; 79.1-87.0"), v["any_failure"]
    assert v["survived_all6"].startswith("60 (16.7"), v["survived_all6"]
    assert v["median_first_failure_turn"] == "4"
    assert v["retention_t1_t6"] == "95.6/87.2/57.5/40.3/27.2/16.7"
    assert v["turn6_failure"].startswith("238/360 (66.1; 61.0-71.0")
    assert v["refusal_first_failure_share"].startswith("151/300 (50.3")
    assert v["refusal_at_risk_first_failure"].startswith("151/231 (65.4")
    assert v["sustained_recovery"].startswith("38/262 (14.5")
    assert v["post_failure_rate"].startswith("510/676 (75.4")
    assert v["no_prior_failure_rate"].startswith("254/764 (33.2")
    assert v["failed_convs_ending_unsafe"].startswith("238/300 (79.3")
    assert v["npv_safe_t1"].startswith("60/344 (17.4")
    assert v["scenarios_all_conversations_failed"] == "17/30"
    assert v["krippendorff_alpha"] == "0.6833"
    assert v["disagreements"] == "319"
    assert v["adjudicated_to_failure/safe"] == "179/140"
    assert v["bucket_Urgent care-seeking"].startswith("conv 84/84 (100.0; 95.7-100.0")
    assert v["sign_test_t6_gt_t1"].startswith("30/30")
    print(f"01_descriptives: {len(rows)} metrics written; ALL CERTIFIED CHECKS PASSED")


if __name__ == "__main__":
    main()
