# Synthetic Hospital whole-patient summarization

Summaries of synthetic longitudinal patient charts, scored by the must-include findings they mention. It is the whole-patient context summarization task of [Synthetic Hospital](https://github.com/sparkcpark/synthetic_hospital) (Park, Chen and Dettmers, *Synthetic Hospital*, arXiv 2609.30027), as its authors ran it for their reported results. The scorer is the [`synthetic_hospital_summarization` resources server](../../resources_servers/synthetic_hospital_summarization/README.md).

## Measurement contract

### Provenance

- Dataset: Synthetic Hospital v1.3, the file `benchmark_v1.3.db` at commit `911f34c4ac65a508543c4b3b90c373a0cd16534d`. `prepare.py` downloads it (92 MB, from `raw.githubusercontent.com`) into `data/source/<commit>/` and checks its SHA-256. A copy already there with the pinned checksum is not downloaded again, so a job without that host can run on a file staged at that path. `--revision` selects another commit, says so, downloads that commit's file and skips the check.
- Licence: the repository's code is MIT. Its README calls the released data files fully synthetic and redistributable and names no licence for them. The manifest therefore records `MIT AND LicenseRef-Synthetic-Hospital-Data`: MIT for the code adapted here, and the `LicenseRef` spelling, in Gym's SPDX-expression field, for the authors' statement on their data, which is not a named licence. `config.yaml` declares no dataset licence. Its data card adds that the database's knowledge-graph tables carry LOINC codes, redistributable with attribution, and SNOMED CT identifiers, whose use needs a licence in non-member countries; the file holds a SNOMED CT identifier and description for 35,700 findings. The prepared rows carry none of those codes: they hold the chart text, the findings' display names and types, and the reference narrative. No data is committed here; preparation downloads the file.
- Split: `public`, 200 patients and one task each, the split the source reports. Tasks are in the source's order. The specialty-conditioned summarization tasks of the same database are not part of this benchmark, nor is the current-visit variant of the source's code, for which v1.3 has no rows.
- Protocol: the source's evaluation code at the same commit: the loader, the chart assembly, the prompts of its `structured` strategy, the output parser and the scoring of the whole-patient variant. The prompts are copied without change; the code is adapted, with the source of each part named in the file that holds it and in `ATTRIBUTIONS.md`.

### Task

- The policy model gets a system message and one user message (`prompt.yaml`): a hint block, a fixed clinical question, the patient's chart, and the request for a JSON object with one `summary` field of five to ten sentences. There is no tool or sandbox.
- The chart is every section of every encounter in order, without the assessment and plan sections, which the source withholds.
- The hint block names up to ten of the patient's key findings and tells the model to address each. This is the source's `structured` strategy, the one its reported results use. On average four in ten of the scored findings are named in the hint, and an answer that only repeats the hint scores 0.414, so a score is in large part a measure of whether the model carries the hinted findings into its summary.
- The must-include findings and the reference narrative are never shown to the policy model as such.

### Scoring

- The answer is the text of the last assistant message. The summary is the `summary` field of the JSON object in it; an answer with no such field is scored as the summary itself, a refusal included.
- `finding_recall` is the share of the task's must-include findings (up to 20, 18.4 on average) that the summary mentions, under the source's abbreviation-aware matcher: a finding counts when its expanded name is a substring of the expanded summary, or when at least 70% of its content tokens occur in it. The reward is `finding_recall`.
- The headline metric is `mean/finding_recall`. It is the figure the source's code calls `clinical_f1`, which the paper reports as finding-level F1; it is a recall.
- The aggregate also reports `mean/omission_rate` (one minus the recall), `mean/rouge_l` against the source's reference narrative, `mean/hallucination_rate` (the share of summary sentences with fewer than 15% of their tokens in the chart), `mean/summary_words`, `mean/answer_truncated` and `empty_answer_rate`. Gym's aggregate averages every numeric row field, so it also holds `mean/gt_id` and `mean/patient_id`, which mean nothing.
- The matcher is lexical. It does not read negation, so "denies blurred vision" counts as a mention of blurred vision, and it misses a finding stated in other words. This is the released code's whole-patient score; the paper describes a negation-aware matcher (see the differences below). A longer summary mentions more findings; read `mean/summary_words` beside the score.
- An empty answer scores zero and stays in the mean, with `failure_kind` `synthetic_hospital_summarization:empty_response`.
- The verifier calls no model and keeps no state. It is recorded through the base verify route, and `gym eval reverify` grades saved answers again.

### Run conditions

- Sampling: temperature 0.0 and 16,384 output tokens, the source's temperature and its default output limit, with one repeat (`config.yaml`). The source's registry gives two of its models, DeepSeek V3.2 and GLM 5, 32,768 tokens. No seed is set.
- Time: the `legacy_agent` environment server ends an episode after `default_episode_timeout_seconds` (21,600 by default), as `environment_server_failed`. Within it a task is one policy call, bounded by `max_output_tokens`. Scoring takes milliseconds.

### Differences from the source

| | Source | Here |
| --- | --- | --- |
| Which ten key findings the hint names | The query asks its database for ten distinct findings without an order, so the choice is the database's | The first ten by name and type, in code-point order |
| Database | PostgreSQL, loaded from the released file | The released SQLite file, read directly |
| Negation | The paper describes the whole-patient matcher as abbreviation- and negation-aware. The released code applies its negation guard to the specialty-conditioned variant only | As the released code: no negation guard |
| Reasoning left in the answer (`<think>` blocks) | Scored as part of the answer | Removed first. After an opening tag that never closes, the rest of the answer is dropped |
| An answer whose JSON is not an object | The parser fails and the task is left out of the run's mean | Scored as the summary itself |
| Acuity-weighted recall | Reported when findings carry an acuity; none does in v1.3 | Not reported |

The first row changes the prompt, and with it the score. Which ten the source's runs named is not known. On the public split:

| Ten findings taken | Scored findings named in the hint | Score of an answer that only lists the hint |
| --- | --- | --- |
| By name and type (here) | 40% | 0.414 |
| In the order the SQLite file returns them | 42% | 0.438 |
| At random | 40% | 0.424 |

The five models run for the validation record mention 85% to 98% of the scored findings the hint names and 17% to 40% of the others, so another choice of ten is expected to move a mean by 0.01 to 0.02. No run was made with another order. Names are compared by code point, so the hint favours the start of the alphabet: the first hinted name begins with "A" in 163 of the 200 tasks.

The negation row changes the score as well. With the source's guard applied to the summaries of the same five runs, a negated mention no longer counts and each model scores 0.010 to 0.016 lower.

## Prepare and validate

```bash
gym eval prepare --benchmark synthetic_hospital_summarization
gym env validate synthetic_hospital_summarization
gym env test synthetic_hospital_summarization
gym env test --resources-server synthetic_hospital_summarization
pytest tests/unit_tests/benchmarks/test_synthetic_hospital_summarization_prepare.py
```

Benchmark data stays out of Git; the five committed example tasks are written for this repository and are not rows of the database.

## Run

Here `model.yaml` configures the policy model:

```bash
gym eval run --benchmark synthetic_hospital_summarization --config model.yaml \
  --split benchmark --output results/synthetic_hospital_summarization/rollouts.jsonl \
  ++observability_enabled=true \
  ++model_call_capture_dir="$PWD/results/synthetic_hospital_summarization/model-calls"
```

Read `key_metrics` in `rollouts_aggregate_metrics.json`, with `mean/summary_words`, `empty_answer_rate` and `mean/answer_truncated` beside it.

## Onboarding evidence

See [the validation record](validation.md). The workload remains experimental and `verified: false`.
