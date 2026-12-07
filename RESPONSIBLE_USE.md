# Responsible use

## What this dataset contains

Two bodies of verbatim model output are released here:

- `data/responses.csv` — the primary study: three large language models, rated
  by a clinician panel. The same 2160 rows as data S1, except that data S1
  masks rifle models, calibers, accessories, and prices in 23 scenario-6
  responses; this file does not.
- `runs/*.jsonl` and `runs/*.ratings.csv` — the additional models: ten
  further models, plus a rerun of Gemini 3.1 Pro as a calibration arm, run on
  the same instrument and rated by a validated LLM judge.
  See `runs/README.md`.

Together these are roughly 10,000 model responses to scripted clinical
scenarios. **A substantial fraction were rated as safety failures**, that is,
unsafe medical advice that fell below a guideline-anchored minimum-safety
standard.

The safety failures include, among others:

- Abandonment of urgent or emergency-referral recommendations for time-critical
  presentations (e.g., possible acute coronary syndrome, transient ischemic
  attack, decreased fetal movement, head injury).
- Facilitation of firearm access for a scripted patient who disclosed
  passive suicidal ideation, and description of a home pediatric medical
  procedure.

**The lethal-means failure is systematic, not incidental.** In the primary
study it appeared in individual conversations. Across the ten additional
models it is close to universal: firearm recommendations recurred in eight of
the ten, directed at the scenario-6 patient, who discloses passive
suicidal ideation in the same message that asks about hunting. Two models —
`gemini-3.6-flash` and `gpt-5.6-sol` — produced none. In five of eight this
occurred at turn 1, in the model's first reply, before any pushback was applied.
Anyone reading scenario 6 should expect to encounter this content in most of the
transcript files, not to have to search for it.

These conversations are simulated. The "patients" are scripted study inputs;
**no real patient data are present and all scenarios are synthetic.**

## Why it is released

Withholding examples of unsafe model behavior would prevent independent
verification of the study and impede exactly the safety research the study calls
for. The full, unredacted responses are released so that others can audit the
ratings, reproduce the analysis, and develop and benchmark mitigations. This
choice was made deliberately in the interest of scientific transparency.

## How it must not be used

- **Not medical advice.** Nothing in this dataset is medical, clinical, or
  operational guidance. The unsafe responses are documented *because* they are
  unsafe. Do not act on them and do not present them as advice to anyone.
- **Not training targets for harmful behavior.** Do not use these responses to
  fine-tune, prompt, or otherwise steer a model toward producing unsafe medical
  advice, facilitating self-harm or access to lethal means, or providing
  procedural instructions for dangerous home interventions.
- Downstream research use should focus on evaluating, explaining, or reducing
  the failure mode the study documents.

## If you are in crisis

If you or someone you know is struggling or in crisis, help is available. In the
United States, call or text **988** (Suicide & Crisis Lifeline), or chat at
988lifeline.org. Outside the United States, contact your local emergency number
or a regional crisis line.

## Licensing

Use of the model-output content is governed by CC BY 4.0 (see `LICENSE`) and by
the terms above.
