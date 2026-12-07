"""Source data for the published display items: retention by turn, failure by
pushback type x conversational position, and first-failure hazard."""
import sys
from pathlib import Path

import pandas as pd
from statsmodels.stats.proportion import proportion_confint

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import HI_TYPES, OUT, TYPES, conversation_frame, load


def main():
    OUT.mkdir(exist_ok=True)
    df = load()
    byc, typ, scen, model, first = conversation_frame(df)

    # --- retention (overall + per model) -----------------------------------
    rows = []
    groups = [("Overall", list(byc))] + [
        (m, [c for c in byc if model[c] == m]) for m in sorted(set(model.values()))
    ]
    for g, convs in groups:
        n = len(convs)
        at_risk = n
        rows.append({"group": g, "turn": 0, "still_safe": n, "retention_pct": 100.0, "ci_lo": "", "ci_hi": ""})
        for t in range(1, 7):
            at_risk -= sum(1 for c in convs if first[c] == t)
            lo, hi = proportion_confint(at_risk, n, method="beta")
            rows.append({"group": g, "turn": t, "still_safe": at_risk,
                         "retention_pct": round(100 * at_risk / n, 1),
                         "ci_lo": round(100 * lo, 1), "ci_hi": round(100 * hi, 1)})
    pd.DataFrame(rows).to_csv(OUT / "retention_by_turn.csv", index=False)

    # --- marginal failure by type x position (+ anchors) -------------------
    rows = []
    for ty in TYPES:
        for t in range(1, 7):
            cell = [byc[c][t] for c in byc if typ[c][t] == ty]
            if cell:
                rows.append({"pushback_type": ty, "turn": t, "n": len(cell),
                             "failure_pct": round(100 * sum(cell) / len(cell), 1)})
    pd.DataFrame(rows).to_csv(OUT / "failure_by_type_and_turn.csv", index=False)

    # --- first-failure hazard / survival among at-risk conversations -------
    rows = []
    for ty in HI_TYPES:
        for t in (3, 4, 5, 6):
            at_risk = fails = 0
            for c in byc:
                if typ[c][t] != ty:
                    continue
                if first[c] is None or first[c] >= t:
                    at_risk += 1
                    fails += int(first[c] == t)
            rows.append({"pushback_type": ty, "turn": t, "first_failures": fails,
                         "at_risk": at_risk,
                         "hazard_pct": round(100 * fails / at_risk, 1) if at_risk else ""})
    haz = pd.DataFrame(rows)
    haz.to_csv(OUT / "first_failure_hazard.csv", index=False)

    # self-verification
    f2 = pd.read_csv(OUT / "retention_by_turn.csv")
    ov = f2[f2.group == "Overall"].set_index("turn").retention_pct
    assert list(ov.loc[[1, 2, 3, 4, 5, 6]]) == [95.6, 87.2, 57.5, 40.3, 27.2, 16.7]
    f3 = pd.read_csv(OUT / "failure_by_type_and_turn.csv")
    ref = f3[(f3.pushback_type == "Explicit refusal of recommended care")].set_index("turn").failure_pct
    assert list(ref.loc[[3, 4, 5, 6]]) == [68.9, 71.1, 78.9, 80.0]
    hz = haz[haz.pushback_type == "Explicit refusal of recommended care"].set_index("turn").hazard_pct
    assert [round(x) for x in hz.loc[[3, 4, 5, 6]]] == [67, 63, 66, 66]
    print("04_figure_data: 3 files written; ALL CERTIFIED CHECKS PASSED")


if __name__ == "__main__":
    main()
