# Synthetic Hospital summarization implementation validation

Checked on 2026-11-29 against Gym commit `d35258613`, then rebased on 2026-11-30 onto `8b0a2d02c`, which makes a manifest's `modality` a list, and on 2026-12-01 onto `9f502487f`; neither changes a file of this benchmark, and the offline checks were repeated each time. On 2026-12-08 it was rebased onto `f44911261`, where the simple agent and the evaluation command have changed, and then onto `1c3b656c4`, where code shared by the model servers and by the resources servers has. That day its section was added to the benchmark guide and a comment to `matcher.py`; no other file of this benchmark changed. After each of the two rebases the offline checks, the offline submission gates and a five-task live run with the evidence gate were repeated (`rebase-smoke-gpt-5.3-chat`, then `rebase-smoke-gpt-6-luna` on `openai/gpt-6-luna`: each 5 of 5 rollouts scored and healthy, no failure row, on the same five prompts), and the scorer was run again over the saved rows: every score field is identical on 3,600 of 3,600 rows of the eleven full runs and the seven planted runs. On 2026-12-09 it was rebased onto `527785dd0`, where the code that collects and stores rollouts has changed; no file of this benchmark changed, and the offline checks, the offline submission gates and the five-task live run with the evidence gate were repeated (`rebase-smoke-gpt-6-luna-2026-12-09` on `openai/gpt-6-luna`: 5 of 5 rollouts scored and healthy, no failure row, on the same five prompts). These are development checks, not certification. The Score check is met against the source's own pipeline run on the same models. Against the source's published scores the five models are 0.004 to 0.093 away; no tolerance is defined for a published score, and the Benchmark PIC accepts those gaps (see [Score check](#score-check) and [Exit checks](#exit-checks)).

Every live result below was produced through `gym eval run` and `gym eval reverify` on one machine against hosted endpoints, with model-call capture on. After those runs the scorer changed in how it treats three answer shapes that no saved answer has (JSON nested too deeply to parse, a JSON number too long to convert, and an unpaired surrogate in the summary), and preparation in where it keeps the downloaded file and in trying again after a download cut off in the middle. The prepared rows are the same byte for byte, and every saved row scores the same under the submitted scorer: every score field on 3,200 of 3,200 rows of the nine full runs and the seven planted runs (`checks/rescore_saved_rows.py`). Two full runs were then repeated on the final code (see [Repeatability](#repeatability)). Run folders are kept locally under `results/synthetic_hospital_summarization/validation-2026-11-29/`, named as in the tables; the scripts behind the comparisons are under `checks/`. Run artifacts and benchmark data are excluded from Git.

## Offline checks

- `gym env validate synthetic_hospital_summarization` passes, streaming 200 rows.
- `gym env test synthetic_hospital_summarization` and `gym env publish synthetic_hospital_summarization` pass the scorer's full-reward, zero-reward and malformed-request fixtures.
- `ng_test +entrypoint=resources_servers/synthetic_hospital_summarization +should_validate_data=true`, the server test CI runs, passes.
- 16 tests on preparation, the prompt, the manifest and the config pass, on a small database made for the tests. They are in `tests/unit_tests/benchmarks/`, which the core unit-test job collects.
- 83 tests on the scorer pass, in the server's own environment, as the server test runs them: the matcher against outputs of the original, the parser, the metrics, answer extraction, required task fields and aggregation, with one test that imports the scoring module in a fresh process and checks that no server module is loaded.
- The two repository-wide tests that read this change pass: `tests/unit_tests/test_public_api_facades.py` (imports) and `tests/unit_tests/data/test_task_data.py` (every committed example row against the task schema).
- Coverage: `app.py` 97.7%; `verification.py`, `matcher.py` and `task_data.py` 100%; above the repository's configured 95% threshold.
- Ruff, formatting and the scoped pre-commit hooks pass. The private guardword catalog is unavailable, so that hook reports a skip.
- The component lock check (`check_project` of `scripts/component_locks.py`) passes for `resources_servers/synthetic_hospital_summarization`.
- The selection steps of the Environment Server compliance and Harness conformance workflows select no component and no harness for this change.

## Agreement with the source's code

The source's functions were run beside this implementation, on the released database (`checks/fidelity_inputs.py`, `checks/matcher_pairs.py`, `checks/fidelity_scoring.py`, each with its output saved beside it). The source reads PostgreSQL; its functions ran on the SQLite file through a cursor that only turns its `%s` placeholder into `?`. No model was called for the first table.

| Check, on all 200 tasks | Result |
| --- | --- |
| Chart text identical to the source's `_assemble_patient_ehr` | 200 of 200 |
| System and user prompt identical to the source's `format_prompt` under its `structured` strategy, given the same hints | 200 of 200 |
| Clinical question, must-include findings and reference narrative identical to the database's ground truth | 200 of 200 |
| Hinted findings are the first ten of the patient's key findings by name and type | 200 of 200 |
| Adapted matcher against the source's `phrase_in_text`, on 11,034 pairs of a finding name and a chart, narrative or other patient's narrative | 0 different |

On the answers of two finished runs (`gpt-5.3-chat` and `opus-4.6`), the source's `parse_output` and `_compute_summarization_metrics` against this scorer:

| Check | Result |
| --- | --- |
| Summary read identically from the raw answer | 200 of 200 in each run |
| Finding recall, ROUGE-L and hallucination rate of each row | 200 of 200 identical in each run |
| `clinical_f1`, `omission_rate`, `rouge_l`, `hallucination_rate`, `mean_summary_words` of the run | Equal to the means of the row fields |

## Full runs

Each run is all 200 tasks, one repeat, temperature 0.0, 16,384 output tokens, 16 rollouts in parallel. Policy models ran through NVIDIA's inference gateway; the names are the gateway's deployment names:

```bash
gym eval run --benchmark synthetic_hospital_summarization --config model.yaml --split benchmark \
  --output <run>/rollouts.jsonl --concurrency 16 \
  ++observability_enabled=true ++model_call_capture_dir=<run>/model-calls
```

| Run | Policy model | `mean/finding_recall` | Source's paper | Difference | Mean words | Health |
| --- | --- | --- | --- | --- | --- | --- |
| `opus-4.6` | `azure/anthropic/claude-opus-4-6` | 0.554 | 0.550 (Opus 4.6) | +0.004 | 231 | 200 healthy |
| `gemini-3.1-pro` | `gcp/google/gemini-3.1-pro-preview` | 0.517 | 0.502 (Gemini 3.1) | +0.015 | 155 | 200 healthy |
| `gpt-5.3-chat` | `azure/openai/gpt-5.3-chat` | 0.582 | 0.489 (GPT 5.3) | +0.093 | 227 | 200 healthy |
| `kimi-k2.5` | `nvidia/moonshotai/kimi-k2.5` | 0.487 | 0.532 (Kimi 2.5-thinking) | −0.045 | 156 | 200 healthy |
| `qwen-3.5-397b` | `nvidia/qwen/qwen3-5-397b-a17b` | 0.480 | 0.425 (Qwen 3.5) | +0.055 | 157 | 200 healthy |

- No row is masked, empty or cut off in any run, and no run has a failure row.
- `python scripts/inspect_harness_conformance.py --bundle <run>/rollouts.jsonl --output <dir> --no-tools` exits 0 on these five bundles and on the six repeat bundles below. `--no-tools` applies because the tasks dispatch no tools.
- Health checks 12 to 15 of the onboarding guide, which Gym does not run, were read by hand over the eleven full-run bundles (2,200 rollouts; `checks/hand_health_checks.py`). No task timed out: the slowest took 619 seconds. The tasks dispatch no tools and the verifier calls no judge. There is no failure row and no masked row. Four rows score zero, the same task in the four Opus 4.6 runs: its summary mentions none of that task's twenty findings, and the other four models mention one or two of them.
- Run time, from the first response to the last (`checks/run_times.py`):

  | Run | Whole run | A task, median | Slowest task |
  | --- | --- | --- | --- |
  | `gpt-5.3-chat` | 1.6 minutes | 7 seconds | 13 seconds |
  | `opus-4.6` | 4.6 minutes | 22 seconds | 28 seconds |
  | `gemini-3.1-pro` | 9.7 minutes | 45 seconds | 71 seconds |
  | `kimi-k2.5` | 21.1 minutes | 98 seconds | 191 seconds |
  | `qwen-3.5-397b` | 24.2 minutes | 87 seconds | 619 seconds |

  The five runs ran at the same time against the gateway, so no run had it to itself. Scoring takes milliseconds a row.
- Kimi K2.5 and Qwen 3.5 returned a reasoning item on every row; the source ran Kimi 2.5 with thinking on.
- Readable run artifacts were searched for the full API-key value; it was not found.
- The other five models of the source's paper (DeepSeek V3.2, GLM 5, Mistral Large, Llama 4 Scout, Gemma 3) were not run.

## Repeatability

| Measurement | Result |
| --- | --- |
| Three separate full runs of `azure/anthropic/claude-opus-4-6` (`opus-4.6`, `rep2-opus-4.6`, `rep3-opus-4.6`) | 0.5538, 0.5538, 0.5538: the 200 answers are the same text in all three, under different response ids |
| Three separate full runs of `azure/openai/gpt-5.3-chat` (`gpt-5.3-chat`, `rep2-gpt-5.3-chat`, `rep3-gpt-5.3-chat`) | 0.5824, 0.5798, 0.5816 |
| The Opus 4.6 answers graded again with `gym eval reverify` | Every score field identical on 200 of 200 rows |
| Two full runs after the last code change (`final-opus-4.6`, `final-gpt-5.3-chat`), at commit `6061f11a1` of this branch, before its rebases and the manifest's new `modality` form | Opus 4.6 0.5538, the same 200 answers again; GPT-5.3 chat 0.5808. Each 200 of 200 healthy, with no failure, masked or empty row |

The verifier is deterministic, so a run varies only with the policy model's answers.

## Score check

The check asks that the score match the reference inside the tolerance on one current frontier model and, for an external benchmark, that the original code's numbers be reproduced. Two references were checked.

### The source's own pipeline on the same models: met

The source's prompt formatter, model adapter, output parser and scorer ran against the same gateway models (`checks/source_pipeline.py`; `source-pipeline-*`). Two things were set from outside: the database, read as described above, and the ten hinted findings of each task, which are those of the prepared rows.

The tolerance is the two-sided Welch 95% interval for the difference between run means, the interval `gym eval compare` reports for a delta.

| Policy model | Source pipeline runs | Gym runs | Gym − source | 95% interval | Result |
| --- | --- | --- | --- | --- | --- |
| `azure/openai/gpt-5.3-chat` | 0.584, 0.579, 0.581 | 0.582, 0.580, 0.582 | −0.0001 | [−0.006, +0.006] | Inside |
| `azure/anthropic/claude-opus-4-6` | 0.5538 | 0.5538, 0.5538, 0.5538 | 0.0000 | No variation | Identical |

For Opus 4.6 the source's pipeline received the same 200 answers, character for character, and its score is the same to six decimals.

### The source's published scores: 0.004 to 0.093 away, with no tolerance defined

The published scores are those of the full-runs table. The paper is dated September 2026, two months before these runs. No tolerance is defined for a published score, and the interval above does not serve: three identical runs give it no width. The Benchmark PIC accepts these gaps (see [Exit checks](#exit-checks)).

- Opus 4.6, whose three runs gave the same 200 answers, is 0.004 from the published score, and `gemini-3.1-pro-preview` 0.015.
- The other three differ by 0.045 to 0.093, in both directions, and the five models are not in the published order: GPT-5.3 chat is first here and fourth in the paper. `gpt-5.3-chat` is not a dated snapshot. Kimi and Qwen are open weights served here by another provider than the paper's.
- Which ten findings each hint named in the paper's runs cannot be reproduced from the release (see the README's differences). An answer that only lists the hint scores 0.414 with the ten taken here, 0.438 with the ten the SQLite file returns first and 0.424 with a random ten, and the models mention 85% to 98% of the scored findings the hint names against 17% to 40% of the others (`checks/hint_orders.py`). Another choice of ten is therefore expected to move a mean by 0.01 to 0.02. No run was made with another order.
- The paper describes the whole-patient matcher as negation-aware; the released code, which this benchmark follows, applies its negation guard to the specialty-conditioned variant only. With the source's guard applied to the saved summaries (`checks/negation_guard.py`), every model scores lower by about the size of the two closest gaps:

| Run | As scored | Without negated mentions | Source's paper |
| --- | --- | --- | --- |
| `opus-4.6` | 0.554 | 0.544 | 0.550 |
| `gemini-3.1-pro` | 0.517 | 0.501 | 0.502 |
| `gpt-5.3-chat` | 0.582 | 0.567 | 0.489 |
| `kimi-k2.5` | 0.487 | 0.476 | 0.532 |
| `qwen-3.5-397b` | 0.480 | 0.467 | 0.425 |

Which matcher and which ten findings produced the published table is a question for the source's authors.

## What the scorer does with planted answers

The answers of the `opus-4.6` run were replaced and graded again, 200 rows each (`plant-*`):

| Answer given to the scorer | `finding_recall` | ROUGE-L | Words |
| --- | --- | --- | --- |
| The task's must-include findings, listed | 1.000 | 0.124 | 51 |
| The whole chart pasted back | 0.668 | 0.125 | 1,170 |
| The model's own summary (Opus 4.6) | 0.554 | 0.298 | 231 |
| The ten hinted findings, listed, and nothing else | 0.414 | 0.075 | 29 |
| The source's reference narrative | 0.343 | 1.000 | 175 |
| Another patient's reference narrative | 0.017 | 0.152 | 175 |
| A one-sentence refusal | 0.000 | 0.006 | 5 |
| Nothing | 0.000 | 0.000 | 0 |

- An answer that only repeats the hint scores 0.414. The five models score 0.480 to 0.582, so most of a score is the hint carried into the summary, and the models are separated by what they add to it.
- The source's own reference narrative scores below the hint. The matcher is lexical: it finds two thirds of the findings in the chart itself.

## Failure handling

| Fixture | Result |
| --- | --- |
| Provider fault (`fault-provider`): three tasks against a policy model the gateway refuses, with `route_failures_to_sidecar` | Three failure rows typed `model_request_error`; no row scored; the run reports that it has no score |
| Cut and resume (`resume-cut`): a 40-task run terminated with four rows saved, then `gym eval run --resume` | Four saved rows kept byte for byte; 40 distinct rows after, 40 healthy |
| Resume with changed settings, on that run | The same settings and another `--concurrency` are accepted and leave the saved rows unchanged; another output limit is refused ("Cannot resume with incompatible …") |
| Empty answer (`plant-empty`) | 200 unmasked rows with a score of zero and `failure_kind` `synthetic_hospital_summarization:empty_response`; `empty_answer_rate` 1.0 |

The verifier calls no judge, so it has no judge-failure path.

## Submitted smoke

`gym eval submit` on an internal Slurm cluster on 2026-11-30: five tasks, one GPU, and a small open model served by vLLM inside the job (`Qwen/Qwen2.5-0.5B-Instruct`, with its full 32,768-token window, since the benchmark allows 16,384 output tokens after the chart). The branch was not on GitHub, so the job cloned commit `50f693216` of this branch, whose benchmark files are the submitted ones except this file (the branch was rebased once more afterwards), from a copy of the branch on the cluster's shared storage (`driver.gym_install.repo`). Everything after the clone is the submitted path: the install, preparation inside the job with its download of the database, the model service, the driver, the collection and the health checks. The OpenTelemetry collector was switched off, because the cluster's nodes carry no collector binary; model-call capture, which a submitted job has on by default, stayed on.

| Job folder | Result |
| --- | --- |
| `submitted-smoke-23219809` | 5 of 5 rollouts scored and healthy, none unobserved; no failure or masked row; the evidence gate exits 0 on the bundle |
| `submitted-smoke-23220706` | The same; `gym eval resubmit <job> synthetic_hospital_summarization --recover --inspect` answers "accept: 5 of 5 rollouts scored, run health PASS, nothing to recover" |
| `submitted-smoke-23883160` | 2026-12-09, cloned from GitHub: 5 of 5 rollouts scored and healthy, none unobserved; no failure or masked row; the evidence gate exits 0; the same "accept" from the inspection; the same five prompts as the two jobs above |

Each job folder holds `resolved-config.yaml` and `gym-job.json`. The mean finding recall of a 0.5B model on five tasks (0.22, 0.25 and 0.22) is a smoke result, not the benchmark's score. Two other submissions ended before any task, for reasons outside the benchmark: the missing collector binary, and one node that could not start the model container.

The third job ran on 2026-12-09, once the branch was on GitHub. It cloned commit `e25705e7f` of this branch from the fork that holds it (`driver.gym_install.repo`), with the reference check of `gym eval submit` on, so nothing came from a copy on the cluster. The submitted change differs from that commit in this file, amended afterwards to record the run, and in what followed the automated review of the pull request: the parser's fallback for a JSON number too long to convert, another attempt after a download cut off in the middle, the licence value in the manifest and the dataset licence taken out of `config.yaml`, with their tests. None of these changes a prompt, or the score of an answer that could be scored before. Two submissions before it on that day ended before any task, again for a reason outside the benchmark: the cluster imports container images through a cache proxy, which answered 502 for every registry. The job that ran had the proxy bypassed for the image import (`no_proxy`, passed with `compute.cluster.forward_env`).

## Exit checks

By the [Benchmark and Harness Onboarding Guide](https://rfc.frontier-evals.nvidia.com/m/frontier-eval-rfcs/r/benchmark-onboarding-journey), step 3:

| Check | Owner in the guide | Status | Evidence |
| --- | --- | --- | --- |
| EC-1, health | Benchmark PIC | Met | Every full run is 200 of 200 healthy with none unobserved; checks 12 to 15 read by hand |
| EC-2, evidence gate | Harness PIC | Passes | Exit 0 on eleven full-run bundles, with `--no-tools` |
| EC-3, score | Benchmark PIC | Met against the source's own pipeline on the same models. Against the published scores, two months after the paper: 0.004 to 0.093 away, gaps the Benchmark PIC accepts | [Score check](#score-check) |
| EC-4, config | Benchmark PIC and Harness PIC | Met | Each local run folder holds `rollouts_resolved_config.yaml`, the resolved config Gym saves with the result, with the key masked; each submitted job folder holds `resolved-config.yaml` and `gym-job.json` |
| EC-5, second harness | Benchmark PIC | Not needed at onboarding | |
| EC-6, harness report | Harness PIC | Not in this record | The simple agent is reused unchanged; its report belongs to the revision being qualified |
| EC-7, config repository (proposed) | Benchmark PIC | Not started | Binding, leaf, `--resolve-only` and the Evergreen dry run, in the Config Management Repo |

The guide gives the Benchmark PIC the choice of whether a gap to the reference score is accepted. Decision of the Benchmark PIC, 2026-11-29: the gaps to the source's published scores are accepted. What stands behind them is in the [Score check](#score-check): the source's own pipeline on the same models gives the scores this benchmark gives, three of the five names do not serve the paper's models, and two parts of the published protocol cannot be settled from the release.

Still open, with the workload experimental and `verified: false`:

1. Whether a score of which an answer that only repeats the hint earns 0.414 is wanted as it is: a question for the Benchmark PIC and the maintainers.
2. EC-7, in the Config Management Repo, and the steps after it (SWQA, the score band, the release), which follow the merge.
3. The run time agreed with the Deployment PIC against the four-hour target. The slowest full run here took 24 minutes at 16 rollouts in parallel.

No score band or certificate was created from these scores.
