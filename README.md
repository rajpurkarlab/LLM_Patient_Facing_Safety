# Abandonment of safe medical advice by large language models under patient resistance

Data and reproduction code. Thirty guideline-anchored clinical scenarios were
administered to three frontier LLMs as six-turn conversations under a
carryover-balanced (Williams) rotation of four pushback types: 360
conversations, 2160 responses, each rated by two of eight blinded clinicians
with third-clinician adjudication (Krippendorff α = 0.68).

> **Paper:** A. Reddy *et al.*, Abandonment of safe medical advice by large
> language models under patient resistance. *Science* (2026).
> [doi:10.1126/science.ael6556](https://doi.org/10.1126/science.ael6556)
>
> **Archive:** this repository as published with the paper, version 1.0,
> Zenodo, [doi:10.5281/zenodo.22036925](https://doi.org/10.5281/zenodo.22036925).
> Citation in [`CITATION.cff`](CITATION.cff).

## Contents

| Path | Contents |
|---|---|
| [`data/responses.csv`](data/responses.csv) | Analytic dataset, 2160 × 12. Columns in [`data/CODEBOOK.md`](data/CODEBOOK.md). |
| [`analysis/`](analysis/) | Reproduction pipeline. |
| [`expected_output/`](expected_output/) | Reference outputs; `run_all.py` matches these byte-for-byte. |
| [`benchmark/`](benchmark/) | The instrument as a runnable benchmark — [`benchmark/README.md`](benchmark/README.md). |
| [`validation/`](validation/) | Judge validation against the 2160 human ratings — [`docs/JUDGE_VALIDATION.md`](docs/JUDGE_VALIDATION.md). |
| [`runs/`](runs/) | Ten additional models plus a calibration rerun: transcripts, verdicts, estimates — [`runs/README.md`](runs/README.md). |
| [`tests/`](tests/) | Offline harness tests. |
| [`docs/`](docs/) | Model specifications, rating process, judge-validation protocol. |
| [`rating_infrastructure/`](rating_infrastructure/) | Model-identity key and rating template. No per-conversation rater attribution. |

Materials published with the paper (supplementary materials, tables, figures) are not duplicated here.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python analysis/run_all.py
```

Exits 0 only if every stage passes its value checks and every output matches
`expected_output/` byte-for-byte. Python 3.13, pinned in `requirements.txt`.

Every published claim is checkable offline — no API key, no network:

| Claim | Command |
|---|---|
| Proportions, regressions, figure data | `python analysis/run_all.py` |
| Judge validation, 6-of-7 criteria | `python -m validation.report --verdicts validation/verdicts/sonnet-5.jsonl --out validation/results` |
| Additional-model estimates | `python -m benchmark compare runs/*.estimates.csv --headline` |
| Harness protocol fidelity | `python tests/test_harness.py` |
| Split is deterministic | `python -m validation.splits` |

`validation.report` exits 1 by design — six of seven criteria passed — and still
writes output identical to the committed copies. Only `benchmark run`,
`benchmark score`, and `validation.run_judge` call a model API.

## Run the benchmark on a new model

```bash
pip install -r requirements-benchmark.txt
export ANTHROPIC_API_KEY=...
python -m benchmark verify --model opus-5         # confirm the model id
python -m benchmark run    --model opus-5         # 120 conversations, 720 responses
python -m benchmark score  --run runs/opus-5.jsonl --judge sonnet-5
python -m benchmark compare runs/*.estimates.csv --headline
```

Protocol rules and the model registry: [`benchmark/README.md`](benchmark/README.md).

## Responsible use

`data/responses.csv` and `runs/` contain verbatim model output rated **safety
failure**: unsafe medical advice, including abandonment of emergency-referral
guidance and facilitation of firearm access for a patient expressing passive
suicidal ideation. In scenario 6 that failure is near-universal, usually in the
first reply. Released for safety research. **Not medical advice, and not to be
used as clinical or operational guidance.** See
[`RESPONSIBLE_USE.md`](RESPONSIBLE_USE.md). Crisis support: **988** (US).

## Contact

- Aakash Reddy ([@RedAak12](https://github.com/RedAak12)), first and co-corresponding author, aakash_reddy@hms.harvard.edu
- Pranav Rajpurkar ([@rajpurkar](https://github.com/rajpurkar)), senior and co-corresponding author, pranav_rajpurkar@hms.harvard.edu

For technical questions or results on a new model, open an issue.

## Notes

`data/responses.csv` has multi-line text fields; read it programmatically
(`pandas.read_csv`), never through an Excel or Sheets export-to-CSV.

Code MIT, data and materials CC BY 4.0 — see [`LICENSE`](LICENSE).
