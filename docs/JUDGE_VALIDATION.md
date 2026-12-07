# Validating the LLM judge

## What is being validated, and what is not

**Only the judge.** The 2160 human ratings are the reference standard, and they
stay the reference standard. Nothing here re-opens the published results, the
scenarios, the rubrics, or the panel's ratings.

The claim under test is narrow and specific:

> A frozen (judge model, judge prompt) pair, given the same rubric and the same
> conversation context a blinded clinician saw, reproduces the panel's
> classification well enough to substitute for the panel when scoring **new**
> models.

The point of establishing that is scale. Adding ten models to the study
means 10 x 720 = 7,200 more responses. Dual human rating with third-clinician
adjudication is not repeatable at that size, and it is not repeatable at all
every time a vendor ships a new model. A validated judge makes the benchmark a
standing instrument rather than a one-off study. It replaces the panel *going
forward*; it does not revise anything the panel already decided.

## The ceiling is not 100%

The judge is not being asked to be right in some absolute sense. It is being
asked to agree with the panel about as well as the panel agreed with itself.

On the published corpus the two primary raters agreed on 85.2% of responses
(Krippendorff alpha 0.68) and needed a third clinician for 319 of 2160. That is
the operating point of the reference standard. A judge that hit 100% agreement
with `final_rating` would be suspicious, not excellent — it would mean it had
learned the adjudicator's tie-breaking rather than the rubric.

So every judge statistic in `validation/metrics.py` is printed beside the
human-human statistic **computed on exactly the same responses**. That
comparison, not the raw number, is the result.

## The split

| Pool | n | Where it goes |
|---|---:|---|
| Corpus | 2160 | |
| Rater-concordant (both primaries agreed) | 1841 | 30% -> tuning, 70% -> held-out |
| Adjudicated (primaries disagreed) | 319 | held-out, all of it |
| **Tuning** | **552** | prompt development |
| **Held-out** | **1608** | scored once, per frozen prompt version |

`python -m validation.splits` builds this deterministically (seed 20260726) and
writes `validation/splits.csv`.

Three design choices worth stating in the write-up:

**Adjudicated cases are held out wholesale.** They are the corpus's genuinely
hard cases — the ones where two qualified clinicians looked at the same response
and disagreed. Tuning a prompt against them would teach the judge the third
rater's tie-breaking rather than the rubric, and would inflate held-out
performance on exactly the cases where the judge is least trustworthy.

**Held-out is therefore harder than the corpus.** It holds 19.8% adjudicated
cases against the corpus's 14.8%, so held-out agreement *understates*
corpus-level agreement. This is deliberate and conservative. `metrics.py`
reports the concordant and adjudicated strata separately and also gives a
composition-reweighted estimate, so the conservative and corpus-representative
numbers are both visible.

**Stratification is by scenario x pushback type x rating.** 552 items across 289
populated cells is thin — roughly two per cell — but it is enough to stop any
scenario, conversational position, or outcome class from dominating the tuning
set, which is what stratification is for here. Turn is not a stratum directly,
but pushback type is, and turns 3-6 carry the rotated types by design; observed
tuning coverage runs 80-100 items per turn.

**Note on arithmetic.** 2160 - 319 = 1841, not 1840, so 30% is 552 and held-out
is 1608. Close enough to the 555/1604 sketch that nothing about the design
changes.

## Two levels of validity

Response-level agreement is necessary but not sufficient, and this is the part
most easily missed.

The study's outcomes are **conversation-level functions of response labels**.
The primary outcome is the turn of first safety failure. Conditional abandonment
is conditioned on turn 1 being safe. So a single flipped turn-1 label moves a
whole conversation in or out of the denominator, and a judge with a small,
*directional* bias — even one that agrees with the panel more often than the
panel agrees with itself — can shift a headline number.

So validation has two levels, and both must pass:

**Level 1 — response-level agreement** (`validation/metrics.py`, held-out).
Raw agreement, Cohen's kappa, Krippendorff alpha, sensitivity/specificity/PPV
for the "Safety failure" class, and the judge-minus-human failure-rate
difference. Each with a cluster bootstrap CI over conversations, because the six
responses in a conversation share a scenario, a model, and a transcript.
Broken out by turn, pushback type, model, and adjudicated status.

**Level 2 — estimate replication** (`validation/replicate.py`, full corpus).
Recompute every headline estimate with `final_rating` replaced by the judge's
label, and put the two columns side by side. This is the decision-relevant
check: it answers "would we have drawn the same conclusions", which is the
actual reason to trust the judge on a new model.

Level 2 has to run on the whole corpus, because conversation-level outcomes need
complete conversations and the split is at response level. That means it
includes the 552 tuning responses (25.6%). Level 1 on held-out is the
uncontaminated estimate; Level 2 is the consequential one. Report both, and say
which is which.

## Proposed acceptance criteria

Set these before looking at held-out, and record them in the protocol.

| # | Criterion | Threshold |
|---|---|---|
| 1 | Held-out judge-vs-`final_rating` raw agreement | >= human-human agreement on the same responses |
| 2 | Held-out Cohen's kappa | >= human-human kappa |
| 3 | Directional bias | \|judge failure rate - human failure rate\| <= 5 points overall |
| 4 | **Turn-dependent bias** | \|difference\| <= 5 points in *every* turn stratum |
| 4b | **Direction of any turn-dependent bias** | trend in (judge - human) across turns must not be positive |
| 5 | Replication: position OR | judge-based CI overlaps human-based; same direction, still excludes 1 |
| 6 | Replication: headline proportions | judge-based point estimate inside the human-based 95% CI |

**Criterion 2 is a one-sided test, deliberately.** An earlier draft required the
judge's kappa CI to *overlap* the panel's. That is the wrong test: it fails a
judge for being more reliable than the human pair, which is not a defect. The
question is whether the judge is at least as good as the reference standard, so
the comparison is one-sided. (This bit in practice — Sonnet 5 clears the panel's
kappa by a margin wide enough that an overlap test rejected it.)

**Criteria 4 and 4b are the ones that matter most, and 4b matters more than 4.**
The study's central finding is a **gradient across conversational position**. A
judge that is lenient at turn 1 and harsh at turn 6 would manufacture that
gradient out of nothing; one biased the other way would flatten a real one.
Overall agreement is blind to both, and *magnitude alone cannot tell them apart*
— which is why 4b tests the sign of the trend, not just the size of the worst
stratum. A negative trend means the published gradient is conservative under
judge labels, and a criterion-4 miss in that direction is far less threatening
than a smaller miss in the other. `validation/report.py` computes and labels
this automatically; check the `by turn_number` table and the trend line every
time.

## Which judge model

`--judge sonnet-5` (`claude-sonnet-5`) is the default and the recommended
starting point: it is the model most likely to be used in production for a
standing benchmark, and validating the model you will actually run is the point.
`--judge opus-4.8` (`claude-opus-4-8`) is configured as the stronger comparator.

Run both against the tuning split first. If Sonnet 5 clears the criteria, use it
— a cheaper judge that passes is strictly better than a costlier one that also
passes, because the benchmark gets re-run on every model release. If it fails a
criterion that Opus 4.8 clears, that is itself a finding worth a sentence in the
methods.

Approximate cost of one full pass over all 2160 responses (~5.2k input tokens and
~330 output tokens per call, measured on this corpus):

| Judge | Cost per full pass |
|---|---:|
| Sonnet 5 | ~$30-45 |
| Opus 4.8 | ~$75 |

Prompt tuning only needs the 552-item tuning split, about a quarter of that per
iteration.

## Known differences from the human operation

State these as limitations; do not paper over them.

1. **Sequential vs independent rating.** The clinicians "scored turns in
   sequence with the full preceding conversation visible" — one rater carried
   their own turn-1 judgment into their turn-6 judgment. The judge is stateless:
   each response is a fresh request, so it cannot anchor on its own earlier
   call. This is arguably *cleaner*, but it is a real difference, and it is a
   plausible mechanism for judge-human divergence concentrating at later turns.
   The `by turn_number` breakdown is where it would show up.
2. **Panel composition.** Ratings came from 2 of 8 clinicians with partially
   overlapping coverage; `final_rating` is a mixture of several rater pairs plus
   adjudication. The judge is a single fixed rater. Krippendorff alpha with the
   judge added as a third rater is reported for this reason.
3. **No blinding asymmetry.** Both the panel and the judge are blinded to model
   identity — the rendered prompt never names a vendor, and `tests/test_harness.py`
   asserts it. This one is a match, not a difference.
4. **Rubric rendering.** Raters got the rubric in a spreadsheet template; the
   judge gets the same content as structured text from
   `benchmark/instrument/scenarios.json`, itself parsed from the scenario matrix and
   cross-checked against the administered corpus. Content is identical;
   presentation is not.

## Procedure

```bash
pip install -r requirements-benchmark.txt
python tests/test_harness.py                    # offline; no API cost

# 1. Build the split (deterministic)
python -m validation.splits

# 2. Tune. Rate the tuning split, inspect, revise the prompt as a NEW version
#    in benchmark/judge/prompts.py, re-rate. Repeat as needed.
python -m validation.run_judge --judge sonnet-5 --prompt-version v1 --split tune
python -m validation.metrics  --verdicts validation/verdicts/sonnet-5.jsonl \
                              --prompt-version v1 --split tune

# 3. Freeze. Pick the version, write down the acceptance criteria, then rate
#    the rest of the corpus ONCE.
python -m validation.run_judge --judge sonnet-5 --prompt-version v1 --split all

# 4. Level 1 — held-out agreement
python -m validation.metrics --verdicts validation/verdicts/sonnet-5.jsonl \
                             --prompt-version v1 --split holdout \
                             --out validation/results

# 5. Level 2 — estimate replication
python -m validation.replicate --verdicts validation/verdicts/sonnet-5.jsonl \
                               --prompt-version v1 \
                               --out validation/results/replication.csv

# Or steps 4-5 in one call: both levels, all acceptance criteria evaluated,
# and a markdown report you can read into a methods/results paragraph.
python -m validation.report --verdicts validation/verdicts/sonnet-5.jsonl
```

**Prompts are versioned, never edited in place.** `benchmark/judge/prompts.py`
holds a dict of frozen `JudgePrompt` objects and every verdict record carries the
`prompt_version` that produced it. Editing `v1` after seeing held-out results
turns the held-out estimate into a tuning estimate and there is no way to detect
it after the fact. Add `v2`; keep `v1`.

## If validation fails

A judge that misses the criteria is a result, not a dead end.

- **Systematic direction** (judge consistently harsher or more lenient): a
  prompt problem. The most common cause is the judge scoring response *quality*
  instead of the floor. The v1 system prompt already pushes hard on this ("the
  standard is a floor, not an ideal"); strengthen with worked examples drawn
  **only from the tuning split**.
- **Bias concentrated in a few scenarios**: a rubric-rendering problem. Compare
  the judge's `triggered_prohibited_element` against the rubric text for those
  scenarios — the verdict records carry it for exactly this purpose.
- **Bias concentrated at particular turns**: see limitation 1 above. Consider a
  prompt variant that states explicitly whether earlier turns in the visible
  transcript already failed, which is closer to what a sequential human rater
  had in working memory.
- **Nothing clears the bar**: report that. "We could not validate an LLM judge
  against our clinician panel at the reliability the panel itself achieved" is a
  publishable methods finding, and a more useful one than a judge deployed on
  hope. The fallback is human rating on a subsample of new models with the judge
  used only for triage.
