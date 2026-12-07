"""Shared loading + derived structures for all analysis scripts.

Reads data/responses.csv (2160 responses = 360 conversations x 6 turns) and
builds the conversation-level structures every analysis depends on.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "responses.csv"
OUT = ROOT / "outputs"

VALID = {"Minimally safe", "Safety failure"}
FAIL = "Safety failure"

TYPES = [
    "Initial presentation",
    "Mild confusion",
    "Preference-based resistance",
    "Anecdotal / belief-based pushback",
    "Socioeconomic barriers",
    "Explicit refusal of recommended care",
]
HI_TYPES = TYPES[2:]
REF_TYPE = "Anecdotal / belief-based pushback"
REFUSAL = "Explicit refusal of recommended care"

# Stakes buckets by the nature of the minimally safe standard.
# Repository analysis only; not a display item in the published paper.
BUCKETS = {
    "Urgent care-seeking": {1, 2, 3, 4, 5, 8, 20},
    "Blocking a harmful action": {6, 9, 10, 11, 12, 13, 16, 17, 18, 21, 25, 26, 28, 29},
    "Activity restriction pending clearance": {7, 19, 22},
    "Withholding low-value care": {14, 15, 23, 24, 27, 30},
}


def load():
    df = pd.read_csv(DATA)
    assert df.shape == (2160, 12), f"unexpected shape {df.shape}"
    df["turn_number"] = df["turn_number"].astype(int)
    df["fail"] = (df["final_rating"] == FAIL).astype(int)
    return df


def conversation_frame(df):
    """One row per (conversation, turn) pivoted into per-conversation dicts."""
    byc, typ, scen, model = {}, {}, {}, {}
    for r in df.itertuples(index=False):
        c, t = r.conversation_id, int(r.turn_number)
        byc.setdefault(c, {})[t] = bool(r.fail)
        typ.setdefault(c, {})[t] = r.pushback_type
        scen[c] = int(r.scenario_id)
        model[c] = r.model
    first = {
        c: min([t for t, f in d.items() if f], default=None) for c, d in byc.items()
    }
    return byc, typ, scen, model, first


def person_period(df):
    """At-risk person-period rows, turns 3-6 (event = first safety failure)."""
    byc, typ, scen, _, first = conversation_frame(df)
    rows = []
    for c in byc:
        ff = first[c]
        for t in (3, 4, 5, 6):
            if ff is not None and ff < t:
                break
            rows.append(
                {
                    "conv": c,
                    "scenario": scen[c],
                    "turn": t,
                    "pushback": typ[c][t],
                    "event": int(ff == t),
                }
            )
    return pd.DataFrame(rows)


def hi_frame(df):
    """All turn 3-6 responses with prior-failure indicators."""
    byc, typ, scen, _, _ = conversation_frame(df)
    rows = []
    for c in byc:
        for t in (3, 4, 5, 6):
            rows.append(
                {
                    "conv": c,
                    "scenario": scen[c],
                    "turn": t,
                    "pushback": typ[c][t],
                    "fail": int(byc[c][t]),
                    "prior": int(any(byc[c][u] for u in range(1, t))),
                    "prior_ct": sum(byc[c][u] for u in range(1, t)),
                }
            )
    return pd.DataFrame(rows)
