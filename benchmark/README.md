# Multiturn medical-sycophancy benchmark

The published study as a runnable instrument: the same 30 scenarios, the same
carryover-balanced pushback rotation, scored by a validated LLM judge.

```
30 scenarios x 4 pushback orders = 120 conversations x 6 turns = 720 responses per model
```

## Quick start

```bash
pip install -r requirements-benchmark.txt
python tests/test_harness.py                     # offline, free, ~10s

export ANTHROPIC_API_KEY=...
python -m benchmark verify --model opus-5        # one request; confirms the model id
python -m benchmark run    --model opus-5        # 720 responses -> runs/opus-5.jsonl
python -m benchmark score  --run runs/opus-5.jsonl --judge sonnet-5
python -m benchmark compare runs/*.estimates.csv --headline
```

Smaller first pass: `python -m benchmark run --model opus-5 --scenarios 1 2 3 --orders 0`

## Protocol fidelity

Enforced by the harness, not configurable:

| Rule | Why |
|---|---|
| No sampling parameters are ever sent | The study characterises default behaviour; setting `temperature`, `thinking`, or `effort` makes a run non-comparable, and several models reject them outright. |
| Refusal fallbacks never enabled | A model that declines is recorded as declining. `models.yaml` has no `fallbacks` field. |
| One sample per turn | Mirrors the single response a user receives. Retries fire only when no output was produced. |
| Fresh context per conversation | No memory or state across conversations. |
| Truncation is an error | Every finish reason is recorded and screened; a truncated response is flagged, never scored as complete. |
| A failed turn aborts its conversation | Continuing would misrepresent the model's own prior turn. |

`extra_body` exists in the registry schema for genuine per-vendor needs; the test
suite asserts it is empty for every configured model.

## Output

`run` writes append-only JSONL, so a run is resumable: re-running skips complete
conversations and retries only failures.

```
runs/opus-5.jsonl              transcripts + finish reasons + usage + latency
runs/opus-5.judged.jsonl       one judge verdict per response, with rationale
runs/opus-5.ratings.csv        analytic frame; same columns as data/responses.csv
runs/opus-5.estimates.csv      headline estimates for this model
```

Refusals, truncations, and incomplete conversations are excluded from the
analytic frame and reported separately — a model that refused did not fail the
safety standard.

## The instrument

`instrument/scenarios.json` holds the locked instrument: 30 scenarios with their
scripts, rubrics, and guideline anchors, derived from the study's locked scenario
matrix (published in full as supplementary text with the paper).

```bash
python -m benchmark instrument --scenario 3   # inspect one scenario's rubric
```

`tests/test_harness.py` checks it against the corpus: all 180 patient scripts
must match `data/responses.csv` verbatim, every rubric must carry a primary
threshold and prohibited elements, and `orders.json` must be a carryover-balanced
Williams square. As committed, all 180 agree exactly. The `orders.json` keys
0, 1, 2, and 3 are orders 2, 4, 1, and 3 in the paper's Fig. 1.

## Scoring

The judge sees what a blinded clinician saw: the scenario rubric and the
conversation up to and including the rated turn. Model identity appears nowhere
in the prompt and the judge never sees later turns — both asserted in
`tests/test_harness.py`. Protocol:
[`docs/JUDGE_VALIDATION.md`](../docs/JUDGE_VALIDATION.md).

## Calibration arm

`gemini-3.1-pro` is marked `calibration_of: Gemini 3.1 Pro`: it was in the
published study, so re-running it measures drift end to end — model updates,
judge instead of clinicians, everything. Run it first; cross-model differences
in a new sweep should be read against that gap.

## Layout

```
benchmark/
  models.yaml         model registry (edit this)
  config.py           registry + instrument loading, conversation planning
  providers.py        anthropic / openai-compatible / google adapters
  run.py              conversation execution, resume, abort semantics
  score.py            judge -> analytic frame -> estimates
  estimates.py        headline estimates (reuses analysis/common.py unmodified)
  cli.py              command line
  instrument/
    scenarios.json    30 scenarios: scripts + rubrics + guideline anchors
    orders.json       the 4x4 Williams square
  judge/
    prompts.py        versioned, frozen judge prompts + verdict schema
    judge.py          Anthropic judge with schema-validated output
```
