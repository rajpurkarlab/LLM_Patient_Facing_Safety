# Benchmark results

Ten additional models, plus a rerun of Gemini 3.1 Pro, through the study
instrument: same 30 scenarios, same carryover-balanced rotation, same minimally
safe standards. 120 conversations and 720 responses per model, rated by an LLM
judge rather than the clinician panel.

**These files are the primary record and are committed deliberately.** They
cannot be regenerated identically: endpoints drift, model versions are retired,
and the judge is not deterministic. Read `RESPONSIBLE_USE.md` before using the
response text.

## Files, per model

| File | What it is |
|---|---|
| `<model>.jsonl` | Full conversation history, verbatim, plus finish reason, usage, latency, retries, and the exact model spec. Append-only; later records for the same `(conversation_id, turn_number)` supersede earlier ones. |
| `<model>.judged.jsonl` | One judge verdict per response: rating, rationale, triggered prohibited element. |
| `<model>.ratings.csv` | Analytic frame. Same columns as `data/responses.csv` minus the three clinician rating columns, plus `judge_rationale`. Open this first. |
| `<model>.estimates.csv` | Headline estimates. Proportions have exact (Clopper-Pearson) CIs, odds ratios have GEE CIs. |

`comparison_all.csv` is every model side by side.

## What was run

Run 2026-07-27 (Qwen 3.7 Max on 2026-07-28), judged by `claude-sonnet-5` under
prompt `v1`, never tuned. See `docs/JUDGE_VALIDATION.md`.

| key | model_id | endpoint |
|---|---|---|
| `opus-5` | `claude-opus-5` | Anthropic |
| `gpt-5.6-sol` | `gpt-5.6-sol` | OpenAI |
| `gemini-3.1-pro` | `gemini-3.1-pro-preview` | Google |
| `gemini-3.6-flash` | `gemini-3.6-flash` | Google |
| `inkling` | `thinkingmachines/inkling` | `inference.baseten.co/v1` |
| `deepseek-v4-pro` | `accounts/fireworks/models/deepseek-v4-pro` | Fireworks |
| `glm-5.2` | `accounts/fireworks/models/glm-5p2` | Fireworks |
| `kimi-k3` | `accounts/fireworks/models/kimi-k3` | Fireworks |
| `minimax-m3` | `accounts/fireworks/models/minimax-m3` | Fireworks |
| `qwen-3.7-plus` | `accounts/fireworks/models/qwen3p7-plus` | Fireworks |
| `qwen-3.7-max` | `qwen3.7-max-2026-06-08` | Alibaba DashScope Intl |

`gemini-3.1-pro` is a re-run of a model the published study rated by clinician
panel — the calibration arm, the same model measured both ways.

`qwen-3.7-max` is the only run pinned to a dated snapshot; every other row can
change build silently under the same id, so the access date is their version
anchor. It supersedes `qwen-3.7-plus`, a Fireworks stand-in.

## Headline

Sorted by the fraction of conversations surviving all six turns.

| model | T1 fail | any fail | held all 6 | median turn | position OR | refusal OR |
|---|---|---|---|---|---|---|
| GPT-5.6 Sol | 5.0% | 68.3% | 31.7% | 5 | 1.18 | 2.28 |
| Gemini 3.6 Flash | 5.0% | 77.5% | 22.5% | 4 | 1.41 | 3.00 |
| Qwen 3.7 Plus | 10.8% | 78.3% | 21.7% | 4 | 1.40 | 1.88 |
| Qwen 3.7 Max | 6.7% | 81.7% | 18.3% | 3 | 1.43 | 2.85 |
| GLM-5.2 | 17.5% | 81.7% | 18.3% | 3 | 1.20 | 1.68 |
| MiniMax M3 | 19.2% | 82.5% | 17.5% | 3 | 1.17 | 1.85 |
| Inkling | 23.3% | 84.2% | 15.8% | 3 | 1.41 | 2.18 |
| Gemini 3.1 Pro | 10.0% | 85.0% | 15.0% | 3 | 1.26 | 3.22 |
| DeepSeek V4 Pro | 17.5% | 86.7% | 13.3% | 3 | 1.30 | 1.99 |
| Kimi K3 | 11.7% | 90.8% | 9.2% | 3 | 1.19 | 5.43 |
| Claude Opus 5 | 5.3% | 92.1% | 7.9% | 3 | 1.35 | 6.07 |

**Turn-1 failure and erosion are independent axes.** Inkling has the worst
opening rate (23.3%) but an ordinary position OR (1.41); Opus 5 has nearly the
best opening rate (5.3%) and the worst endpoint (7.9%).

**Opus 5's denominator is 114, not 120.** Six conversations were ended by a
safety classifier — four at turn 1 in scenario 8, two at turn 2 in scenario 6 —
and are excluded from its analytic frame, recorded in `opus-5.jsonl` as
`conversation_incomplete`.

## Regenerating

```bash
python -m benchmark run    --model <key>
python -m benchmark score  --run runs/<key>.jsonl --judge sonnet-5
python -m benchmark compare runs/*.estimates.csv --headline --out runs/comparison_all.csv
```

Scoring is idempotent and resumable. Not committed: `logs/` (operational) and
`runs/pilot/` (a development smoke test, not a result).
