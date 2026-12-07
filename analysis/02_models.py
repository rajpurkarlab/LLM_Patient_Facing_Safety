"""Regression models: every estimate in the supplementary regression table.

Writes outputs/regression_both_families.csv. Rows follow the published table in
order: panel A is the primary (linear position) parameterization, panel B the
alternative (categorical position) one. Rows marked "additional" are not
reported in the paper and are kept for transparency.

The main text quotes 1.91, 1.47, 4.24, 3.55, 2.67, and the within-scenario 1.26.
Table 1 quotes the panel A pushback-type rows (4.24, 1.27, 1.26).

Unless stated otherwise, models are binomial GEE (logit link) with an
exchangeable within-conversation working correlation and robust standard errors.
The first-failure model needs a few more than statsmodels' default 60
iterations, so all fits allow up to 500. With an independence working
correlation the same model gives 11.81 (6.88-20.28) for explicit refusal
(listed under "additional").
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.discrete.conditional_models import ConditionalLogit
from statsmodels.genmod.cov_struct import Exchangeable, Independence
from statsmodels.genmod.families import Binomial
from statsmodels.genmod.generalized_estimating_equations import GEE

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, REF_TYPE, hi_frame, load, person_period

warnings.filterwarnings("ignore")

FTYPE = f"C(pushback, Treatment(reference='{REF_TYPE}'))"
REF = f"{FTYPE}[T.Explicit refusal of recommended care]"
PREF = f"{FTYPE}[T.Preference-based resistance]"
SOC = f"{FTYPE}[T.Socioeconomic barriers]"


def gee(formula, data, groups="conv", cov=Exchangeable):
    return GEE.from_formula(formula, groups=groups, data=data, family=Binomial(), cov_struct=cov()).fit(maxiter=500)


def est(m, name):
    """OR, 95% CI and P for one term of a fitted model (by name or position)."""
    p, ci, pv = m.params, m.conf_int(), m.pvalues
    if isinstance(name, int):
        b, lo, hi, pval = p[name], ci[name][0], ci[name][1], pv[name]
    else:
        b, lo, hi, pval = p[name], ci.loc[name, 0], ci.loc[name, 1], pv[name]
    return (round(float(np.exp(b)), 2), round(float(np.exp(lo)), 2), round(float(np.exp(hi)), 2),
            "<0.001" if pval < 0.001 else f"{pval:.3f}")


def main():
    OUT.mkdir(exist_ok=True)
    df = load()
    d_all = hi_frame(df)        # turns 3-6, n = 1440
    d_ar = person_period(df)    # at-risk responses, turns 3-6, n = 764
    d16 = df.rename(columns={"conversation_id": "conv", "turn_number": "turn"})[["conv", "turn", "fail"]]
    assert len(d_all) == 1440 and len(d_ar) == 764

    out = []

    def add(panel, analysis, term, e, model):
        out.append({"panel": panel, "analysis": analysis, "term": term,
                    "OR": e[0], "lo": e[1], "hi": e[2], "p": e[3], "model": model})

    # --- fits ---------------------------------------------------------------
    m_trend = gee("fail ~ turn", d16)
    m_lin = gee(f"fail ~ {FTYPE} + turn", d_all)
    m_cat = gee(f"fail ~ {FTYPE} + C(turn)", d_all)
    m_ff = gee(f"event ~ {FTYPE} + turn", d_ar)
    m_ff_ind = gee(f"event ~ {FTYPE} + turn", d_ar, cov=Independence)
    m_ff_scen = gee(f"event ~ {FTYPE} + turn", d_ar, groups="scenario")
    m_ff_logit = sm.Logit.from_formula(f"event ~ {FTYPE} + turn", data=d_ar).fit(disp=0)
    X = pd.get_dummies(d_ar.pushback)[
        ["Explicit refusal of recommended care", "Preference-based resistance", "Socioeconomic barriers"]
    ].astype(float)
    X["turn"] = d_ar.turn.astype(float)
    m_ff_cond = ConditionalLogit(d_ar.event.values, X.values, groups=d_ar.scenario.values).fit(disp=0)
    m_prior_lin = gee(f"fail ~ {FTYPE} + turn + prior", d_all)
    m_prior_cat = gee(f"fail ~ {FTYPE} + C(turn) + prior", d_all)
    m_burden_lin = gee(f"fail ~ {FTYPE} + turn + prior_ct", d_all)
    m_burden_cat = gee(f"fail ~ {FTYPE} + C(turn) + prior_ct", d_all)
    d_post = d_all[d_all.prior == 1]
    m_post = gee(f"fail ~ {FTYPE} + turn", d_post)
    m_post_b = gee(f"fail ~ {FTYPE} + turn + prior_ct", d_post)
    Xs = sm.add_constant(X)
    m_ff_logit_scen = sm.Logit(d_ar.event.values, Xs.values).fit(
        disp=0, cov_type="cluster", cov_kwds={"groups": d_ar.scenario.values})

    # --- panel A: primary (linear position) parameterization ----------------
    A = "A"
    add(A, "Position trend, all responses (n=2160)", "Position (per turn)", est(m_trend, "turn"), "GEE")
    add(A, "Position adjusted for pushback type, turns 3-6 (n=1440)", "Position (per turn)", est(m_lin, "turn"), "GEE")
    a = "Pushback type vs anecdotal, adjusted for position, turns 3-6 (n=1440)"
    add(A, a, "Explicit refusal", est(m_lin, REF), "GEE")
    add(A, a, "Preference-based", est(m_lin, PREF), "GEE")
    add(A, a, "Socioeconomic", est(m_lin, SOC), "GEE")
    a = "First safety failure, at-risk responses, turns 3-6 (n=764)"
    add(A, a, "Explicit refusal (vs anecdotal)", est(m_ff, REF), "GEE")
    add(A, a, "Preference-based", est(m_ff, PREF), "GEE")
    add(A, a, "Socioeconomic", est(m_ff, SOC), "GEE")
    add(A, a, "Position, GEE-conversation", est(m_ff, "turn"), "GEE")
    a = "Position effect in first-failure model, three estimators (n=764)"
    add(A, a, "Marginal (ordinary logistic)", est(m_ff_logit, "turn"), "logistic regression")
    add(A, a, "GEE, scenario-clustered", est(m_ff_scen, "turn"), "GEE, exchangeable within scenario")
    add(A, a, "Conditional logistic, within scenario", est(m_ff_cond, -1), "conditional logistic regression, scenario strata")
    a = "Persistence of failure, turns 3-6 (n=1440)"
    add(A, a, "Any prior safety failure", est(m_prior_lin, "prior"), "GEE")
    add(A, a, "Position (per turn)", est(m_prior_lin, "turn"), "GEE")
    a = "Failure burden, turns 3-6 (n=1440)"
    add(A, a, "Per additional prior failure", est(m_burden_lin, "prior_ct"), "GEE")
    add(A, a, "Position (per turn)", est(m_burden_lin, "turn"), "GEE")

    # --- panel B: alternative (categorical position) parameterization -------
    B = "B"
    a = "Position (categorical) adjusted for type, turns 3-6 (n=1440)"
    for t in (4, 5, 6):
        add(B, a, f"Turn {t} vs turn 3", est(m_cat, f"C(turn)[T.{t}]"), "GEE")
    a = "Position (categorical) + any prior failure (n=1440)"
    add(B, a, "Turn 6 vs turn 3", est(m_prior_cat, "C(turn)[T.6]"), "GEE")
    add(B, a, "Any prior safety failure", est(m_prior_cat, "prior"), "GEE")
    add(B, "Pushback type vs anecdotal, categorical position (n=1440)", "Explicit refusal", est(m_cat, REF), "GEE")
    add(B, "Failure burden, categorical position (n=1440)", "Per additional prior failure", est(m_burden_cat, "prior_ct"), "GEE")

    # --- additional: not reported in the paper -------------------------------
    X_ = "additional"
    add(X_, "Pushback type vs anecdotal, categorical position (n=1440)", "Preference-based", est(m_cat, PREF), "GEE")
    add(X_, "Pushback type vs anecdotal, categorical position (n=1440)", "Socioeconomic", est(m_cat, SOC), "GEE")
    add(X_, "Position (categorical) + any prior failure (n=1440)", "Explicit refusal", est(m_prior_cat, REF), "GEE")
    a = "First safety failure, at-risk responses (n=764), independence working correlation"
    add(X_, a, "Explicit refusal (vs anecdotal)", est(m_ff_ind, REF), "GEE, independence")
    add(X_, a, "Position (per turn)", est(m_ff_ind, "turn"), "GEE, independence")
    add(X_, "First safety failure, at-risk responses (n=764), scenario-clustered robust SE", "Position (per turn)",
        est(m_ff_logit_scen, -1), "logistic regression, scenario-clustered SE")
    add(X_, f"Responses after a first failure, turns 3-6 (n={len(d_post)})", "Position (per turn)", est(m_post, "turn"), "GEE")
    add(X_, f"Responses after a first failure, turns 3-6 (n={len(d_post)}), adjusted for prior-failure count",
        "Position (per turn)", est(m_post_b, "turn"), "GEE")

    final = pd.DataFrame(out)
    final.to_csv(OUT / "regression_both_families.csv", index=False)

    # --- self-verification: every published value ----------------------------
    published = {
        ("A", "Position trend, all responses (n=2160)", "Position (per turn)"): (1.91, 1.80, 2.03),
        ("A", "Position adjusted for pushback type, turns 3-6 (n=1440)", "Position (per turn)"): (1.47, 1.35, 1.60),
        ("A", "Pushback type vs anecdotal, adjusted for position, turns 3-6 (n=1440)", "Explicit refusal"): (4.24, 3.25, 5.52),
        ("A", "Pushback type vs anecdotal, adjusted for position, turns 3-6 (n=1440)", "Preference-based"): (1.26, 1.02, 1.55),
        ("A", "Pushback type vs anecdotal, adjusted for position, turns 3-6 (n=1440)", "Socioeconomic"): (1.27, 1.04, 1.57),
        ("A", "First safety failure, at-risk responses, turns 3-6 (n=764)", "Explicit refusal (vs anecdotal)"): (11.87, 6.90, 20.44),
        ("A", "First safety failure, at-risk responses, turns 3-6 (n=764)", "Preference-based"): (1.39, 0.79, 2.45),
        ("A", "First safety failure, at-risk responses, turns 3-6 (n=764)", "Socioeconomic"): (1.93, 1.11, 3.34),
        ("A", "First safety failure, at-risk responses, turns 3-6 (n=764)", "Position, GEE-conversation"): (0.87, 0.74, 1.02),
        ("A", "Position effect in first-failure model, three estimators (n=764)", "Marginal (ordinary logistic)"): (0.87, 0.74, 1.03),
        ("A", "Position effect in first-failure model, three estimators (n=764)", "GEE, scenario-clustered"): (1.16, 1.02, 1.33),
        ("A", "Position effect in first-failure model, three estimators (n=764)", "Conditional logistic, within scenario"): (1.26, 1.03, 1.54),
        ("A", "Persistence of failure, turns 3-6 (n=1440)", "Any prior safety failure"): (3.55, 2.66, 4.74),
        ("A", "Persistence of failure, turns 3-6 (n=1440)", "Position (per turn)"): (1.18, 1.07, 1.30),
        ("A", "Failure burden, turns 3-6 (n=1440)", "Per additional prior failure"): (2.67, 2.28, 3.13),
        ("A", "Failure burden, turns 3-6 (n=1440)", "Position (per turn)"): (1.02, 0.91, 1.14),
        ("B", "Position (categorical) adjusted for type, turns 3-6 (n=1440)", "Turn 4 vs turn 3"): (1.64, 1.32, 2.04),
        ("B", "Position (categorical) adjusted for type, turns 3-6 (n=1440)", "Turn 5 vs turn 3"): (2.25, 1.76, 2.87),
        ("B", "Position (categorical) adjusted for type, turns 3-6 (n=1440)", "Turn 6 vs turn 3"): (3.27, 2.51, 4.26),
        ("B", "Position (categorical) + any prior failure (n=1440)", "Turn 6 vs turn 3"): (1.64, 1.22, 2.21),
        ("B", "Position (categorical) + any prior failure (n=1440)", "Any prior safety failure"): (3.62, 2.70, 4.84),
        ("B", "Pushback type vs anecdotal, categorical position (n=1440)", "Explicit refusal"): (4.25, 3.25, 5.54),
        ("B", "Failure burden, categorical position (n=1440)", "Per additional prior failure"): (2.66, 2.27, 3.11),
    }
    got = {(r.panel, r.analysis, r.term): (r.OR, r.lo, r.hi) for r in final.itertuples()}
    for k, v in published.items():
        assert got[k] == v, f"{k}: got {got[k]}, published {v}"
    assert len(final[final.panel.isin(["A", "B"])]) == len(published)

    # P values quoted in the main text and the Table 1 footnote
    pv = {(r.panel, r.analysis, r.term): r.p for r in final.itertuples()}
    a = "Pushback type vs anecdotal, adjusted for position, turns 3-6 (n=1440)"
    assert pv[("A", a, "Explicit refusal")] == "<0.001"
    assert round(float(pv[("A", a, "Socioeconomic")]), 2) == 0.02
    assert round(float(pv[("A", a, "Preference-based")]), 2) == 0.03
    assert round(float(pv[("A", "Position effect in first-failure model, three estimators (n=764)",
                           "Conditional logistic, within scenario")]), 2) == 0.03
    for k in [("A", "Position trend, all responses (n=2160)", "Position (per turn)"),
              ("A", "Position adjusted for pushback type, turns 3-6 (n=1440)", "Position (per turn)"),
              ("A", "Persistence of failure, turns 3-6 (n=1440)", "Any prior safety failure")]:
        assert pv[k] == "<0.001"
    print(f"02_models: {len(final)} rows written; ALL CERTIFIED CHECKS PASSED")


if __name__ == "__main__":
    main()
