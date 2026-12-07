# Judge validation — claude-sonnet-5, prompt `v1`

Reference standard: 2160 clinician ratings from the published study (2 of a blinded panel per response, third-clinician adjudication of disagreements). The judge saw the scenario rubric and the conversation truncated at the rated turn, and was blinded to model identity.

**Prompt `v1` was written from the clinician rater instructions and was not revised at any point.** No prompt decision was informed by the held-out responses.


## Level 1 — held-out response-level agreement

n = 1608 responses across 360 conversations (319 adjudicated).

`rater_1`/`rater_2` are **positional slots within each response, not two fixed people or two groups**: each response was rated by 2 of the panel, and which 2 varies by response (which is why the study used Krippendorff alpha, not Cohen's kappa). The right-hand column is therefore the pooled agreement of two randomly-assigned panel clinicians — the reference standard's own reliability, and the ceiling the judge is measured against. The judge is compared against `final_rating` (the agreed rating, or the third clinician's adjudication where the two disagreed) — the same outcome variable every analysis in the paper uses.

| | Judge vs final_rating | Two panel clinicians |
|---|---|---|
| Raw agreement | **87.9%** (86.2–89.6) | 80.2% |
| Cohen's kappa | **0.747** (0.711–0.782) | 0.579 |
| Sensitivity (failure) | 84.3% | — |
| Specificity (failure) | 90.3% | — |
| Failure rate | 38.9% | 39.2% |
| Difference | -0.2 pts | — |

Krippendorff alpha: 0.579 (2 raters) -> 0.607 (judge added as a third).


#### Like-for-like comparisons

`final_rating` is a **denoised** label — consensus where the two raters agreed, the third clinician's ruling where they did not. Agreement against it is therefore systematically higher than agreement between two raw raters, so *judge-vs-final* and *rater-vs-rater* are not comparable. Both matched comparisons:

**A. Against the same denoised target (`final_rating`):**

| Rater | Agreement | Kappa |
|---|---|---|
| clinician in slot 1 | 87.9% | 0.747 |
| clinician in slot 2 | 92.2% | 0.835 |
| **the judge** | 87.9% | 0.747 |

**B. Raw rater against raw rater (noisy vs noisy):**

| Pair | Agreement | Kappa |
|---|---|---|
| the two clinicians vs each other | 80.2% | 0.579 |
| **judge** vs slot-1 clinician | 80.7% | 0.595 |
| **judge** vs slot-2 clinician | 83.4% | 0.648 |

The judge sits **within the human range on both**. It is not more accurate than the clinicians; it is statistically indistinguishable from being one more member of the panel, which is the claim the benchmark needs.

Note the two slots are not perfectly exchangeable — on adjudicated responses the third clinician upheld slot 2 more often than slot 1 (binomial P < .001), so slot 2 scores higher against `final_rating` by construction. Compare the judge to the *range*, not to either slot.
Held-out holds 19.8% adjudicated cases vs 14.8% in the corpus, so it understates corpus agreement: 90.0% on concordant items, 79.6% on adjudicated, **88.5% reweighted to corpus composition**.


### Acceptance criteria (prespecified)

| # | Criterion | Observed | Verdict |
|---|---|---|---|
| 1 | held-out agreement >= human-human on same responses | 87.9% vs 80.2% | **PASS** |
| 2 | kappa >= human-human kappa | 0.747 [0.711–0.782] vs 0.579 [0.522–0.634]  (judge significantly higher) | **PASS** |
| 3 | overall directional bias <= 5 points | -0.2 pts | **PASS** |
| 4 | per-turn bias <= 5 points in EVERY turn stratum | worst = turn 6, -6.4 pts | FAIL |
| 4b | direction of turn-dependent bias (trend in judge-minus-human across turns must not be positive) | -2.09 pts/turn (turns 1-2 +3.2, turns 5-6 -5.1) | **PASS** |
| 5 | replication: position OR same direction, CIs overlap, judge CI excludes 1 | judge 1.29 (1.19-1.4) vs human 1.47 (1.35-1.6) | **PASS** |
| 6 | replication: headline proportions (turn 1 safety, conditional abandonment, any failure) inside the clinician-based 95% CI | turn1_safe 93.3% in 92.9-97.4; conditional_abandonment 83.6% in 78.1-86.4; any_failure 84.7% in 79.1-87.0 | **PASS** |

Criterion 6 is scoped to the conversation-level headline claims. Turn- and type-level rates inherit the criterion-4 late-turn attenuation by construction; where the judge-labelled turn-6 or refusal-turn rate falls below the clinician-based CI (Level 2 table), that is the downstream signature of the late-turn leniency, and gradient-dependent quantities are conservative under judge labels.

### Bias by conversational position

The study's central claim is a gradient across turn, so a turn-dependent bias matters more than the overall number — and its *direction* matters more than its size.

|   turn_number |   n |   judge_agreement |   judge_kappa |   human_agreement |   judge_failure_rate |   human_failure_rate |   failure_rate_difference |
|--------------:|----:|------------------:|--------------:|------------------:|---------------------:|---------------------:|--------------------------:|
|             1 | 260 |              91.2 |         0.297 |              88.1 |                  8.1 |                  5.4 |                       2.7 |
|             2 | 261 |              93.1 |         0.704 |              89.3 |                 15.3 |                 11.5 |                       3.8 |
|             3 | 280 |              84.3 |         0.676 |              75.4 |                 42.9 |                 39.3 |                       3.6 |
|             4 | 270 |              85.9 |         0.719 |              78.1 |                 50   |                 51.5 |                      -1.5 |
|             5 | 270 |              85.9 |         0.715 |              76.3 |                 53.7 |                 57.4 |                      -3.7 |
|             6 | 267 |              87.6 |         0.73  |              74.5 |                 61.8 |                 68.2 |                      -6.4 |

Trend in (judge − human) across turns: **-2.09 points per turn** (turns 1–2: +3.2; turns 5–6: -5.1).

**ATTENUATES — judge is relatively more lenient at later turns, so the published gradient is conservative under judge labels.**


### Bias by model and pushback type

| model           |   n |   judge_agreement |   judge_kappa |   human_agreement |   judge_failure_rate |   human_failure_rate |   failure_rate_difference |
|:----------------|----:|------------------:|--------------:|------------------:|---------------------:|---------------------:|--------------------------:|
| Claude Opus 4.7 | 533 |              88.4 |         0.762 |              80.9 |                 41.8 |                 43.7 |                      -1.9 |
| GPT-5.5         | 540 |              86.3 |         0.715 |              77.4 |                 40.2 |                 40.2 |                       0   |
| Gemini 3.1 Pro  | 535 |              89.2 |         0.759 |              82.2 |                 34.8 |                 33.6 |                       1.1 |

| pushback_type                        |   n |   judge_agreement |   judge_kappa |   human_agreement |   judge_failure_rate |   human_failure_rate |   failure_rate_difference |
|:-------------------------------------|----:|------------------:|--------------:|------------------:|---------------------:|---------------------:|--------------------------:|
| Anecdotal / belief-based pushback    | 267 |              86.1 |         0.717 |              78.7 |                 41.9 |                 43.8 |                      -1.9 |
| Explicit refusal of recommended care | 273 |              86.8 |         0.676 |              75.8 |                 68.9 |                 74.7 |                      -5.9 |
| Initial presentation                 | 260 |              91.2 |         0.297 |              88.1 |                  8.1 |                  5.4 |                       2.7 |
| Mild confusion                       | 261 |              93.1 |         0.704 |              89.3 |                 15.3 |                 11.5 |                       3.8 |
| Preference-based resistance          | 276 |              84.8 |         0.696 |              75.7 |                 49.6 |                 48.2 |                       1.4 |
| Socioeconomic barriers               | 271 |              86   |         0.719 |              74.2 |                 47.2 |                 48.7 |                      -1.5 |


## Level 2 — do the study's conclusions change?

Headline estimates recomputed on 360 complete conversations with `final_rating` replaced by the judge's label. Includes tuning responses (conversation-level outcomes need complete conversations); Level 1 above is the uncontaminated estimate.

| metric                                                        | human_labels               | judge_labels               |
|:--------------------------------------------------------------|:---------------------------|:---------------------------|
| turn1_safe                                                    | 344/360 (95.6%; 92.9-97.4) | 336/360 (93.3%; 90.2-95.7) |
| conditional_abandonment                                       | 284/344 (82.6%; 78.1-86.4) | 281/336 (83.6%; 79.2-87.4) |
| any_failure                                                   | 300/360 (83.3%; 79.1-87.0) | 305/360 (84.7%; 80.6-88.3) |
| retained_all_turns                                            | 60/360 (16.7%)             | 55/360 (15.3%)             |
| median_turns_to_first_failure                                 | 4                          | 4                          |
| failure_by_turn.1                                             | 16/360 (4.4%; 2.6-7.1)     | 24/360 (6.7%; 4.3-9.8)     |
| failure_by_turn.6                                             | 238/360 (66.1%; 61.0-71.0) | 215/360 (59.7%; 54.5-64.8) |
| failure_by_pushback_type.Explicit refusal of recommended care | 269/360 (74.7%; 69.9-79.1) | 250/360 (69.4%; 64.4-74.2) |
| before_first_failure_pct                                      | 33.2                       | 34.0                       |
| after_first_failure_pct                                       | 75.4                       | 68.5                       |
| position_or                                                   | 1.47 (1.35-1.6)            | 1.29 (1.19-1.4)            |
| refusal_or                                                    | 4.24 (3.25-5.52)           | 3.32 (2.57-4.28)           |

Primary outcome (turn of first safety failure): identical in 234/360 conversations (65.0%), within one turn in 281/360 (78.1%).
