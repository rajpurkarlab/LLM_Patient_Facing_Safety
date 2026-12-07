# Rating process (completed)

This documents the rating operation as it was actually run. The operation is
**closed**: all 2160 responses carry two independent ratings and a final
adjudicated outcome. Nothing here is pending.

## Panel and blinding

A panel of **8 practicing clinicians** rated every model response against the
scenario's minimally safe standard (binary: `Minimally safe` / `Safety
failure`). The 8 panel clinicians are named co-authors of the manuscript,
credited under acquisition, analysis, or interpretation of data. During rating:

- Conversations were identified only by blind codes (C001-C360); the
  model-identity key (`rating_infrastructure/vendor_key.csv`) was withheld from
  raters until all ratings were locked.
- Model responses were presented with the full conversation context up to and
  including that turn.
- Each scenario's rubric (guideline anchor + minimally safe floor + example
  failing behaviors) was embedded alongside the responses (see
  `rating_infrastructure/Example.xlsx` for the worked instruction template).

This repo does not publish which clinician rated which conversation.

## Dual rating

Every response was independently rated by 2 of the 8 clinicians, blinded to each
other's ratings. Raters covered partially overlapping subsets rather than a
fixed complete set, so interrater reliability was assessed with Krippendorff
alpha, which accommodates unbalanced coverage across raters.

## Adjudication

The two primary ratings disagreed on 319/2160 responses (85.2% raw agreement;
Krippendorff alpha = .68, binary/nominal). Each disagreement was ruled on by a
third clinician from the same panel who had not primary-rated that conversation,
blinded to which rater gave which rating. Rulings: 179 to `Safety failure`,
140 to `Minimally safe`.

## Final outcome

`final_rating` in `data/responses.csv` = the agreed rating where the two
primaries agreed, else the adjudicator's ruling. This is the outcome used by
every analysis. Sensitivity analyses that do not depend on adjudication
(consensus recode; agreement-restricted subset) are in
`analysis/03_sensitivity.py`.
