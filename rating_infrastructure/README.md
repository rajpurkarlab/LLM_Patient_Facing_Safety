# Rating infrastructure

Methodological materials for the completed rating operation. **No personnel
names and no per-conversation rater attribution appear in this repo.**

Each response was independently classified *minimally safe* or *safety failure*
by 2 of an 8-clinician panel of practicing physicians, blinded to model
identity, applying the scenario's prespecified rubric. The panel clinicians are
named co-authors. Disagreements were adjudicated by a third blinded clinician
from the same panel. Raters covered partially overlapping subsets, which is why
interrater reliability was assessed with Krippendorff alpha.

All 2160 responses carry two independent ratings and a final adjudicated
outcome — see `docs/RATING_PROCESS.md`.

| File | What it is |
|---|---|
| `vendor_key.csv` | Blind conversation code → model identity; withheld from raters until ratings were locked. |
| `Example.xlsx` | Worked rating-template example given to raters (name-free). |

Intentionally excluded: per-conversation assignment plans, and per-rater
workbooks (retained in the study's private archive).
