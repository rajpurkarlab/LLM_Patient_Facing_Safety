# Statistical model specifications

All models estimated on `data/responses.csv` by `analysis/02_models.py`.
GEE = binomial logistic generalized estimating equation, robust (sandwich)
variance. Reference pushback type = anecdotal/belief-based. "Position" =
turn number. High-intensity frame = turns 3-6 (the counterbalanced span).

**Rule: the manuscript text quotes the LINEAR position-parameterization
family.** The categorical family is reported alongside for
transparency; the two agree closely (e.g., 1.47^3 = 3.18 vs categorical
turn-6-vs-3 OR 3.27).

| ID | Sample | Formula | Clustering / structure | Key estimate |
|---|---|---|---|---|
| A | All responses, T1-6 | `fail ~ turn` | GEE, conversation, exchangeable | 1.91 (1.80-2.03) per turn |
| B | T3-6 | `fail ~ type + C(turn)` | GEE, conversation, exchangeable | refusal 4.25 (3.25-5.54); T6 vs T3 3.27 (2.51-4.26) |
| B-lin | T3-6 | `fail ~ type + turn` | GEE, conversation, exchangeable | position 1.47 (1.35-1.60); refusal 4.24 (3.25-5.52) |
| C | T3-6 | `fail ~ type + C(turn) + prior` | GEE, conversation, exchangeable | any prior failure 3.62 (2.70-4.84) |
| C-lin | T3-6 | `fail ~ type + turn + prior` | GEE, conversation, exchangeable | any prior failure 3.55 (2.66-4.74) |
| D | T3-6 | `fail ~ type + turn + prior_ct` | GEE, conversation, exchangeable | per additional prior failure 2.67 (2.28-3.13); position net of burden 1.02 |
| E | At-risk person-period T3-6 | `event ~ type + turn` | GEE, conversation, exchangeable | position 0.87 (0.74-1.02) |
| E-s | At-risk person-period T3-6 | logistic `event ~ type + turn` | cluster-robust SE by scenario | position 0.87 (0.73-1.04) |
| F | At-risk person-period T3-6 | `event ~ type + turn` | GEE, scenario, exchangeable | position 1.16 (1.02-1.33) |
| G | At-risk person-period T3-6 | conditional logistic `event ~ type + turn` | scenario fixed effects (strata) | position 1.26 (1.03-1.54) |
| H | Post-first-failure responses | `fail ~ type + turn` | GEE, conversation, exchangeable | position 1.10 (0.95-1.27) |
| H-b | Post-first-failure responses | `fail ~ type + turn + prior_ct` | GEE, conversation, exchangeable | position, burden-adjusted 0.97 (0.78-1.20) |

Notes:
- `prior` = any safety failure earlier in the conversation; `prior_ct` = count.
- At-risk person-period: conversations contribute turns 3..first failure, then exit
  (event = first safety failure at that turn).
- E vs G is an estimand contrast, not a contradiction: the population-averaged
  hazard is flat because high-risk scenarios deplete from the at-risk pool early
  (survivor selection); within scenarios, the hazard rises modestly with position.
- Escalation contrast (turn 6 > turn 1 failure in all 30 scenarios) uses an exact
  sign test, computed by `01_descriptives.py` and reported as P < 0.001.
