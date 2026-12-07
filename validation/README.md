# Judge validation

Whether an LLM judge can stand in for the clinician panel. Protocol and how the
acceptance criteria are defined:
[`docs/JUDGE_VALIDATION.md`](../docs/JUDGE_VALIDATION.md).

Three candidate judges were run against all 2160 clinician-rated responses under
judge prompt `v1` with no tuning — the prompt states the rubric the clinicians
were given, and was frozen before any judge saw a response.

## Files

| Path | Contents |
|---|---|
| `verdicts/<judge>.jsonl` | Every verdict: rating, rationale, triggered element, token usage. |
| `results/criteria_<judge>_v1.csv` | Each acceptance criterion and whether it passed. |
| `results/replication_<judge>_v1.csv` | Headline estimates under judge labels vs the human-rated values. |
| `results/bias_by_turn_<judge>_v1.csv` | Directional bias in each turn stratum. |
| `results/validation_report_<judge>_v1.md` | The three above, written up. |
| `splits.csv` | The 552 / 1608 tune / held-out assignment (seed 20260726). Adjudicated responses are never in the tuning set. |

## Result

Held-out set (1608 of 2160 responses), against the two clinicians' agreement with each other on the same
responses.

| judge | agreement | κ | bias | criteria |
|---|---|---|---|---|
| `claude-sonnet-5` | 87.9% (vs 80.2% human-human) | 0.747 | −0.2 | 6 / 7 |
| `gemini-3.6-flash` | 87.2% | 0.729 | −1.5 | 5 / 7 |
| `gpt-5.5` | 82.9% | 0.655 | **+8.8** | 4 / 7 |

**Sonnet 5 was selected** and is the judge behind every result in `runs/`.
GPT-5.5 is disqualified: a +8.8-point bias means it calls failures the
clinicians did not, inflating every rate. Gemini 3.6 Flash is retained as a
cross-check.

All three fail criterion 4 at turn 6, where the judge is more lenient than the
panel by 6 to 7 points. This is a base-rate artifact: the judge misses a roughly
constant ~14% of failures at every turn, and turn 6 has the most failures. It
biases judge-scored erosion **downward**, so position odds ratios in `runs/` are
conservative against the published gradient, not inflated.

## Reproducing

```bash
python -m validation.splits                                   # writes splits.csv
python -m validation.run_judge --judge sonnet-5               # writes verdicts/ (needs an API key)
python -m validation.report --verdicts validation/verdicts/sonnet-5.jsonl \
                            --out validation/results
```

`report` exits 1 when fewer than all criteria pass, as here. Verdict files are
committed because they cannot be regenerated identically — the judge is not
deterministic and endpoints drift.
