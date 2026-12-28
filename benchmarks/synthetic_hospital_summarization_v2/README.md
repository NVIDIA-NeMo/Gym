# Synthetic Hospital whole-patient summarization v2

Unhinted, length-capped summaries of synthetic longitudinal patient charts, scored by a 4-way semantic and polarity-aware LLM judge (`openai/openai/gpt-6.2-sol` by default). The scorer is the [`synthetic_hospital_summarization_v2` resources server](../../resources_servers/synthetic_hospital_summarization_v2/README.md).

This v2 benchmark leaves [`synthetic_hospital_summarization`](../synthetic_hospital_summarization/README.md) (upstream v1.3 parity) completely untouched for paper comparability while addressing its three measured confounding artifacts: leaked `key_findings_hint` prompts (`0.414` copy-only floor), lexical false negatives/false positives in `matcher.py` (`15%–28%` missed paraphrases and `6%–8%` negated/`"not documented"` false positives), and verbosity gaming (`r = +0.90` between word count and pure recall).

## Measurement contract

### Provenance

- Dataset: Synthetic Hospital v1.3, the exact same pinned file `benchmark_v1.3.db` at commit `911f34c4ac65a508543c4b3b90c373a0cd16534d`, SHA-256 verified (`8fb8eb114508f272588b6121ca78cff53a6fc2e5f47d7aa01bfbb5bcef4e6ddb`).
- Licence: `MIT AND LicenseRef-Synthetic-Hospital-Data` (MIT for the adapted code; `LicenseRef` for the released data, matching v1.3). `config.yaml` declares no dataset licence. No data is committed here; preparation downloads the database.
- Splits:
  - `public` (default benchmark split): **200** unconditioned whole-patient tasks.
  - `train` (optional RL training split via `python benchmarks/synthetic_hospital_summarization_v2/prepare.py --split train`): **800** unconditioned whole-patient tasks.

### Task

- The policy model receives a system message and one user message (`prompt.yaml`) containing the clinical question and the patient's longitudinal EHR (`ehr_text`, all encounter sections in order except assessments and plans), asking for a concise **5–10 sentence** (at most **250 words**) summary in JSON (`{"summary": "..."}`).
- **No hints:** `key_findings_hint` and `structured_hints` are completely absent from the prepared rows and prompts. Models must synthesize clinically salient findings directly from the multi-visit chart.
- `must_include_findings` and `reference_summary` are never shown to the policy model.

### Scoring and deterministic length cap

- The answer is read from the last assistant message (with `<think>` / `<thinking>` blocks stripped first) and parsed from the JSON `summary` field, with graceful plain-text fallback when no JSON `summary` field is present.
- **Anti-verbosity cap (RL-friendly):** Before semantic judging, the summary is deterministically truncated to at most `max_sentences = 10` sentences (clinical-abbreviation and decimal aware) AND at most `max_words = 250` words (both configurable in the resources server). Truncating the evaluated text rather than cliff-zeroing rewards prevents length-stuffing while keeping smooth RL gradients. Every row logs `summary_words`, `summary_sentences`, `capped_words`, `capped_sentences`, `sentence_cap_exceeded`, `word_cap_exceeded`, `cap_exceeded`, and `semantic_recall_per_100_words`.
- **4-way semantic + polarity-aware judge:** A judge model classifies every numbered finding in `must_include_findings` strictly from the capped summary into one of four exact labels:
  - `SUPPORTED`: accurately conveyed with matching polarity (crediting clinical paraphrases, synonyms, abbreviations like `BMI`/`CRP`, age-sex phrasing, and properly negative-framed findings such as `"Absence of odor"`).
  - `OPPOSITE_POLARITY`: concept mentioned with contradicted/negated polarity.
  - `NOT_DOCUMENTED`: mentioned only to state it is absent/not documented in the record.
  - `MISSING`: not conveyed in the summary.
- **Reward and metrics:** `reward = semantic_recall = supported_rate` (fraction of `must_include_findings` labeled `SUPPORTED`, bounded to `[0, 1]`). Primary metric is `mean/semantic_recall`. Rows and aggregates also report `supported_rate`, `opposite_polarity_rate`, `not_documented_rate`, `missing_rate`, `omission_rate`, `rouge_l`, `hallucination_rate`, and `empty_answer_rate`. Masked judge failures are excluded from quality means and tracked in Gym's coverage metrics (`coverage/masked_rollouts`) and rollout failure records (`rollouts_failures.jsonl` / `FailureReportRow`).
- An empty summary scores `0.0` (`missing_rate = 1.0`) without calling the judge, with `failure_kind` `synthetic_hospital_summarization_v2:empty_response`.
- A judge that fails (HTTP/transport/timeout) or returns unparseable labels after `judge_max_attempts` masks the row as `judge_failed` (excluded from means; recoverable via `gym eval reverify --judge-failed-only`).

### The judge

| Parameter | Default (Inference Hub) | OpenRouter override |
| --- | --- | --- |
| `judge_base_url` / `JUDGE_BASE_URL` | `https://inference-api.nvidia.com/v1` | `https://openrouter.ai/api/v1` |
| `judge_model_name` | `openai/openai/gpt-6.2-sol` | `openai/gpt-6.2-sol` |

Where a reported number needs a second-family check, override `++judge_model_name=anthropic/claude-opus-5.5` (on OpenRouter); in the 200-patient agreement study (`validation.md`), `openai/gpt-6.2-sol` and `anthropic/claude-opus-5.5` agreed on `97.06%` of binary `SUPPORTED` judgments ($\kappa = 0.9273$, patient-level $r = 0.9782$, `0` failures).

### Run conditions

- Sampling: temperature `0.0` and `16,384` output tokens, one repeat (`config.yaml`).
- Judge sampling: temperature `0.0`, `4,096` output tokens, up to `3` attempts, `300s` timeout.

## Prepare and validate

```bash
gym eval prepare --benchmark synthetic_hospital_summarization_v2
gym env validate synthetic_hospital_summarization_v2
gym env test synthetic_hospital_summarization_v2
gym env test --resources-server synthetic_hospital_summarization_v2
pytest tests/unit_tests/benchmarks/test_synthetic_hospital_summarization_v2_prepare.py
```

To also prepare the 800-patient train split for RL:

```bash
python benchmarks/synthetic_hospital_summarization_v2/prepare.py --split train
```

Benchmark data stays out of Git; the five committed example tasks are synthetic and unhinted.

## Run

```bash
export JUDGE_BASE_URL=https://openrouter.ai/api/v1 JUDGE_API_KEY=...
gym eval run --benchmark synthetic_hospital_summarization_v2 --config model.yaml \
  --split benchmark --output results/synthetic_hospital_summarization_v2/rollouts.jsonl \
  ++judge_model_name=openai/gpt-6.2-sol \
  ++observability_enabled=true \
  ++model_call_capture_dir="$PWD/results/synthetic_hospital_summarization_v2/model-calls"
```

Read `key_metrics` in `rollouts_aggregate_metrics.json`, together with `mean/summary_words`, `mean/summary_sentences`, `mean/cap_exceeded`, `mean/semantic_recall_per_100_words`, and `empty_answer_rate`; check Gym's coverage metrics (`coverage/masked_rollouts`) and rollout failure records (`rollouts_failures.jsonl`) for judge failures.

## Onboarding evidence

See [the validation record](validation.md). The workload remains experimental and `verified: false`.
