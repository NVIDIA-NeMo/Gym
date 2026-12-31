# ACI-Bench

Clinical notes written from doctor-patient dialogues and rated by an LLM jury, following the ACI-Bench protocol of [MedHELM](https://crfm.stanford.edu/helm/medhelm/latest/). The scorer is the [`aci_bench` resources server](../../resources_servers/aci_bench/README.md).

## Measurement contract

### Provenance

- Dataset: [ACI-Bench](https://github.com/wyim/aci-bench) (Yim et al., *Aci-bench: a Novel Ambient Clinical Intelligence Dataset for Benchmarking Automatic Visit Note Generation*, Scientific Data, 2023), CC BY 4.0. Cite the paper when you use the data.
- Revision: commit `e75b383172195414a7a68843ec4876e83e5409f7`, the one MedHELM pins, files under `data/challenge_data_json/`. `prepare.py` checks each file's SHA-256; `--revision` selects another commit, says so, and skips the check.
- Split: the three test sets, 40 encounters each and 120 in all, in MedHELM's order (`test1`, `test3`, `test2`). Nothing is filtered. The train and validation sets are not used.
- Protocol: MedHELM in [HELM](https://github.com/stanford-crfm/helm) at commit `63754d05db6f874e41a395880fb573890a13e791` (Apache-2.0): the `aci_bench` scenario, run spec, annotator and jury metric. The two prompts are HELM's text: the policy prompt in `prompt.yaml` and the jury prompt in the resources server, each with its source recorded in the file or beside it and in `ATTRIBUTIONS.md`. The code is written for Gym.

### Task

- The policy model sees one user message: MedHELM's instruction to write a note with four sections, then the dialogue (`prompt.yaml`). There is no system message, tool or sandbox. The reference note is never shown to the policy model.
- Each row carries `encounter_id`, `test_set`, `dialogue` and `reference_note`.

### Scoring

- Each judge reads the dialogue, the model's note and the reference note with MedHELM's prompt, and rates accuracy, completeness and clarity from 1 to 5 (temperature 0, 16,384 output tokens).
- `jury_score` is the mean of all ratings of a row, on the 1–5 scale. The headline metric is `mean/jury_score`, in the aggregate's `key_metrics` with `mean/jury_accuracy`, `mean/jury_completeness` and `mean/jury_clarity`. Gym's `reward` is `(jury_score - 1) / 4`, bounded to [0, 1] for the manifest contract.
- **Compare `mean/jury_score`, not `mean/reward`, with MedHELM's Jury Score, and only when the jury is MedHELM's.** The default jury is Jury B (see [The jury](#the-jury)), not MedHELM's.
- The aggregate also reports each judge's mean rating over the rows it rated (`jury_score/<judge>`), the mean ROUGE-1, ROUGE-2 and ROUGE-L F-measures against the reference note (`mean/rouge_1` and so on, with stemming, as in MedHELM), `empty_answer_rate` and `mean/answer_truncated`. Each rating in a row names the model that answered for the judge.
- The note is the last assistant message. Reasoning left in its text (`<think>` or `<thinking>` blocks) is removed before the jury sees it.
- An empty answer is not sent to the jury. It takes the lowest rating (`jury_score` 1, reward 0) and stays in the mean, with `failure_kind` `aci_bench:empty_response`.
- An answer cut off at the output limit is rated as written and marked `answer_truncated`.
- A judge that is unavailable, or whose reply stays unusable after `judge_max_attempts`, masks the row as `judge_failed`. Masked rows leave the mean and are graded again from the saved answer with `gym eval reverify --judge-failed-only`.
- Grading path: the resources server observes the jury's grading (`observe_llm_judge_grading` with `call_judge`), so a rated row binds its jury replies to the response and reward. An empty answer asks no judge and is bound by the shared verifier record.

### Run conditions

- Sampling: temperature 0.0 and 768 output tokens, as in MedHELM, with one repeat (`config.yaml`). No seed is set, for the policy model or the judges.
- A model that reasons before it answers needs a larger limit, because its reasoning counts against it: at 768 (or even 4,000) tokens, reasoning models can exhaust the budget before emitting a note and take an empty-answer score of 1.0. Pass `--max-output-tokens 16384` for reasoning models. Check `empty_answer_rate` and `mean/answer_truncated` before reading a score.
- A model that rejects a sampling temperature runs with `++responses_create_params.temperature=null`.
- Time: the `legacy_agent` environment server ends an episode after `default_episode_timeout_seconds` (21,600 by default), as `environment_server_timeout`. Within it, a task is one policy call, bounded by `max_output_tokens`, and one accepted reply from each judge. A judge reply is asked for at most `judge_max_attempts` times (3), and each attempt, with `call_judge`'s own transport retries, is bounded by `judge_timeout_seconds` (600), enforced in both the resources server and the HTTP client timeout to accommodate 16,384-token reasoning judge replies; an attempt that exceeds it masks the row as `judge_failed`. A full run therefore makes at least 120 policy calls and 360 judge calls.
- Resume: a resumed run keeps its settled rows and takes another `--concurrency`; Gym refuses to resume with another output limit or another judge model, which change what is measured.
- Submitted runs: set the run-level recovery controls under the benchmark in `driver.benchmarks`. A model failure such as a context-limit rejection is final, infrastructure faults are retried within the saved budget, and judge failures are graded again from the saved answer:

  ```yaml
  resumable:
    max_retries: 3
    max_walltime: "02:00:00"
    recovery_outcome_policy:
      by_failure_kind:
        model_context_limit: fail
      default_action: retry
  ```

### The jury

The default jury is **Jury B** (one proprietary model + two open-weight models across three distinct model families), chosen to remove the ceiling compression, length bias (`r = +0.546`), and low inter-judge agreement (`QWK 0.32–0.35`) measured on the earlier MedHELM-proxy jury (`validation.md` gives the full 11-model comparison):

| Seat | Default here (Inference Hub) | OpenRouter override | Legacy MedHELM proxy | Override keys |
| --- | --- | --- | --- | --- |
| `aci_bench_judge_1` | `openai/openai/gpt-6.2-sol` | `openai/gpt-6.2-sol` | `azure/openai/gpt-4.1` | `judge_1_model_name`, `judge_gpt_model_name` |
| `aci_bench_judge_2` | `nvidia/deepseek-ai/deepseek-v4.1-flash-1017` | `deepseek/deepseek-v4.1-flash-1017` | `nvidia/meta/llama-3.3-70b-instruct` | `judge_2_model_name`, `judge_deepseek_model_name`, `judge_llama_model_name` |
| `aci_bench_judge_3` | `nvidia/zai-org/glm-5.3` | `z-ai/glm-5.3` | `azure/anthropic/claude-sonnet-4-6` | `judge_3_model_name`, `judge_glm_model_name`, `judge_claude_model_name` |

The judges share one OpenAI-compatible endpoint, set with `JUDGE_BASE_URL` and `JUDGE_API_KEY` or the `judge_base_url` and `judge_api_key` overrides. Gateway model names are aliases, not pinned snapshots; record them with each result. Scores from different juries are separate measurement series and should not be compared directly.

**OpenRouter Jury B override:**

```bash
export JUDGE_BASE_URL=https://openrouter.ai/api/v1 JUDGE_API_KEY=...
gym eval run --benchmark aci_bench --config model.yaml \
  --split benchmark --output results/aci_bench/rollouts.jsonl \
  ++judge_1_model_name=openai/gpt-6.2-sol \
  ++judge_2_model_name=deepseek/deepseek-v4.1-flash-1017 \
  ++judge_3_model_name=z-ai/glm-5.3
```

**MedHELM-parity CLI override** (historical comparison with the previous default jury; MedHELM originally ran `gpt-4o-2024-05-13`, `llama-3.3-70b-instruct` and `claude-3-7-sonnet-20250219` on Stanford Health Care's deployments, and the gateway proxy below stays within 0.02–0.08 of published MedHELM scores):

```bash
gym eval run --benchmark aci_bench --config model.yaml \
  --split benchmark --output results/aci_bench/rollouts.jsonl \
  ++judge_gpt_model_name=azure/openai/gpt-4.1 \
  ++judge_llama_model_name=nvidia/meta/llama-3.3-70b-instruct \
  ++judge_claude_model_name=azure/anthropic/claude-sonnet-4-6
```

### Differences from MedHELM

| | MedHELM | Here |
| --- | --- | --- |
| Judge unavailable or reply unusable | That judge is dropped and the row is scored on the others | The reply is asked again; if it stays unusable the row is masked, never scored on part of the jury |
| No judge left | Score 1 | Row masked |
| Rating outside 1–5 or not a whole number | Truncated to an integer and averaged | Reply rejected and asked again |
| Reply that is not valid JSON | Read if one closing brace repairs a missing delimiter; otherwise that judge is dropped | Read if one closing brace repairs it; otherwise asked again |
| Other keys in a judge's reply | Any key with a `score` is averaged | Only the three criteria count |
| Reasoning left in the answer | Sent to the jury | Removed first |
| BERTScore | Reported when a GPU is available | Not reported |

## Prepare and validate

```bash
gym eval prepare --benchmark aci_bench
gym env validate aci_bench
gym env test aci_bench
gym env test --resources-server aci_bench
pytest tests/unit_tests/benchmarks/test_aci_bench_prepare.py
```

Benchmark data stays out of Git; the five committed example tasks are synthetic.

## Run

Here `model.yaml` configures the policy model, and the jury's endpoint and key come from the environment:

```bash
export JUDGE_BASE_URL=... JUDGE_API_KEY=...
gym eval run --benchmark aci_bench --config model.yaml \
  --split benchmark --output results/aci_bench/rollouts.jsonl \
  ++observability_enabled=true \
  ++model_call_capture_dir="$PWD/results/aci_bench/model-calls"
```

Read `key_metrics` in `rollouts_aggregate_metrics.json`, with `empty_answer_rate`, `mean/answer_truncated` and the number of masked rows beside it.

## Onboarding evidence

See [the validation record](validation.md). The Score check is met against MedHELM's own code run on the same models. Against MedHELM's published scores, whose jury ran on deployments that are not public, the default jury is within 0.02 to 0.08; that gap is accepted. The workload remains experimental and `verified: false`.
