# ACI-Bench implementation validation

Checked on 2026-11-29 against Gym commit `64e3bc70b`, then rebased onto `d35258613`, which changes another resources server and one agent only, on 2026-11-30 onto `8b0a2d02c`, which makes a manifest's `modality` a list, on 2026-12-01 onto `9f502487f` and on 2026-12-02 onto `64d738eca` (the last two change no file of this benchmark, and the offline checks were repeated each time); the offline checks, a five-task live run with the evidence gate (`rebase-smoke-gpt-4o-mini`) and the submission gates were repeated on the rebased code. These are development checks, not certification. The Score check is met against MedHELM's own code run on the same models. It is not met against MedHELM's published scores, whose jury ran on deployments that are not public; the Benchmark PIC accepts that gap of 0.02 to 0.08 (see [Score check](#score-check) and [Exit checks](#exit-checks)).

Every live result below was produced through `gym eval run` and `gym eval reverify` on one machine against hosted endpoints, with model-call capture on, the path Gym documents for evaluating against a model endpoint and one the onboarding guide accepts for the smoke. The scoring logic was moved from `app.py` to `verification.py` after these runs, without change: the moved functions reproduce every saved row of the eleven full runs exactly (1,560 rows: answer text, row scores, ROUGE, and the 44 aggregate values; `score-check/regression_after_split.py`), and one full run was repeated on the final code (`split-gpt-4o-mini`: 4.295, 120 of 120 healthy, evidence gate exit 0), with the judge-fault fixture and its recovery (`split-fault-judge`: three rows masked, three recovered). After that, the reader of a judge reply was changed in one respect: a reply nested too deeply to parse is now a reply without a JSON object, a judge failure, where the parser raised before; no other reply is read differently, and the saved rows are reproduced again (`score-check/regression-after-parser-change.txt`). Run folders are kept locally under `results/aci_bench/validation-2026-11-29/`, named as in the tables; each holds the rollouts, the resolved config, the engine log, the model-call captures and, for collection runs, `quality_summary.json`. The runs of HELM's own code are under `helm-original/`, with the deployment and jury files they used, and the scripts behind the comparisons are under `score-check/`. Run artifacts and benchmark data are excluded from Git.

## Offline checks

- `gym env validate aci_bench` passes, streaming 120 rows.
- `gym env test aci_bench` and `gym env publish aci_bench` pass the scorer's full-reward, zero-reward and malformed-request fixtures.
- `ng_test +entrypoint=resources_servers/aci_bench +should_validate_data=true`, the server test CI runs, passes.
- 143 tests pass: 23 on preparation, the prompt, the manifest and the config, in `tests/unit_tests/benchmarks/`, which the core unit-test job collects; 110 on the server (jury arithmetic, prompt filling, answer extraction, rating forms, retries, masked failures, the recorded grading and what it binds, ROUGE, aggregation, required task fields); and 10 on the scoring module alone, one of which imports it in a fresh process and checks that no server module is loaded. The server's tests run in its own environment, as the server test runs them.
- Coverage: `app.py` 98.0% and `verification.py` 100%, above the repository's configured 95% threshold.
- Ruff, formatting and the scoped pre-commit hooks pass. The private guardword catalog is unavailable, so that hook reports a skip.
- The component lock check (`check_project` of `scripts/component_locks.py`) passes for `resources_servers/aci_bench`: the shared resolver policy and `uv.lock` agree.
- The selection steps of the Environment Server compliance and Harness conformance workflows (`python3 -m scripts.<name>.ci select --base <base> --compare branch`) select no component and no harness for this change.

## Agreement with MedHELM's published runs

MedHELM publishes the requests, model answers and jury ratings of its runs. Four of them were compared row by row with this implementation, 120 rows each: GPT-4o mini (2024-07-18) and Llama 3.3 Instruct (70B) from release v2.0.0, and GPT-5 (2025-08-07) and GPT-5 mini (2025-08-07) from release v4.0.0. All four were rated by the same jury. No model was called for this comparison.

| Check | Result |
| --- | --- |
| Same encounters in the same order | 480 of 480 |
| Policy prompt identical, character for character | 480 of 480 |
| Reference note identical | 480 of 480 |
| Jury prompt identical for MedHELM's saved answer | 480 of 480 |
| This scorer's arithmetic on MedHELM's saved ratings | 4.369444, 4.124074, 4.858333 and 4.825926, the four published scores |

## The default jury against MedHELM's jury

MedHELM's saved answers were graded again with the default jury, so both juries rated the same 480 answers (`replay-gpt-4o-mini`, `replay-llama-3.3-70b`, `replay-gpt-5`, `replay-gpt-5-mini`):

```bash
gym eval reverify --benchmark aci_bench --config model.yaml \
  --inputs <run>/inputs.jsonl --rollouts <run>/rollouts.jsonl --output <run>/regraded.jsonl
```

MedHELM's jury is GPT-4o (2024-05-13), Llama 3.3 70B Instruct and Claude 3.7 Sonnet (20250219). The default jury answered as `azure/openai/gpt-4.1`, `nvidia/meta/llama-3.3-70b-instruct` and `azure/anthropic/claude-sonnet-4-5` on NVIDIA's inference gateway; each rating in the rows names its model. Those names are deployment aliases, not pinned snapshots. This was the default jury for every run in this record, except where [The third judge seat](#the-third-judge-seat) and [Submitted smoke](#submitted-smoke) say otherwise.

| Answers of | MedHELM's jury | Default jury | Difference | Rows |
| --- | --- | --- | --- | --- |
| GPT-4o mini | 4.369 | 4.318 | −0.052 | 120 |
| Llama 3.3 70B | 4.124 | 4.162 | +0.038 | 120 |
| GPT-5 | 4.858 | 4.772 | −0.086 | 120 |
| GPT-5 mini | 4.826 | 4.725 | −0.101 | 120 |

Share of ratings equal to those of MedHELM's judge in the same seat, by whose answers were rated:

| Seat | GPT-4o mini | Llama 3.3 70B | GPT-5 | GPT-5 mini |
| --- | --- | --- | --- | --- |
| Llama 3.3 70B, the same model in both juries | 87% | 98% | 74% | 73% |
| GPT-4.1 in place of GPT-4o | 86% | 78% | 88% | 84% |
| Claude Sonnet 4.5 in place of Claude 3.7 Sonnet | 52% | 59% | 80% | 74% |

At least 98% of ratings in every seat are within one point of MedHELM's. No row was masked in these replays.

Mean rating of each seat minus MedHELM's judge in that seat, on the same answers. The jury score moves by a third of each. Intervals are paired bootstrap intervals over the 120 encounters (10,000 resamples):

| Answers of | GPT seat | Llama seat | Claude seat | Jury score, 95% interval |
| --- | --- | --- | --- | --- |
| GPT-5 | +0.092 | −0.239 | −0.111 | −0.086 [−0.114, −0.058] |
| GPT-5 mini | +0.128 | −0.225 | −0.206 | −0.101 [−0.130, −0.072] |
| GPT-4o mini | −0.031 | −0.119 | −0.006 | −0.052 [−0.090, −0.015] |
| Llama 3.3 70B | +0.036 | −0.017 | +0.094 | +0.038 [+0.000, +0.075] |

- The largest difference is in the Llama seat, the one judge that is the same model in both juries. Of the −0.086 on GPT-5's answers, −0.080 comes from that seat. The two substituted seats move in opposite directions and together account for −0.006 (GPT-5), −0.026 (GPT-5 mini), −0.012 (GPT-4o mini) and +0.043 (Llama 3.3 70B).
- The two Llama judges differ only between 4 and 5, on accuracy and completeness, and nearly always the same way: on GPT-5's answers MedHELM's judge gave 5 for accuracy 95 times and the gateway's gives 4 for 52 of those, with no change the other way. Both give 5 for clarity on all 480 answers.
- The request is not the cause. MedHELM's run files name the deployments of its judges: `stanfordhealthcare/gpt-4o-2024-05-13`, `stanfordhealthcare/llama-3.3-70b-instruct` and `stanfordhealthcare/claude-3-7-sonnet-20250219`. HELM sent the Llama judge one user message with temperature 0, `top_p` 1, one completion, 4,096 output tokens and zero penalties. Asked with exactly those parameters on MedHELM's 120 GPT-5 answers, the gateway's Llama judge averaged 4.38 for accuracy and 4.54 for completeness, against 4.79 and 4.80 from MedHELM's. No other request changes it either: on 40 of those answers, a system message, an empty system message, the server's default temperature and a fixed seed leave the gateway's judge at 4.30 to 4.35 for accuracy, against MedHELM's 4.80.

So the reference jury is three deployments of one institution, and a deployment of the same open model elsewhere does not reproduce its ratings.

## Full runs

Each run is all 120 tasks, one repeat, temperature 0.0, 16 rollouts in parallel, with the default jury. The output limit is 768 tokens, and 4,000 for GPT-5 and GPT-5 mini, the limit MedHELM gave them. Policy models ran through the same gateway (`gpt-4o-mini`, `llama-3.3-70b`, `gpt-5`, `gpt-5-mini`, `gpt-4.1`):

```bash
gym eval run --benchmark aci_bench --config model.yaml --split benchmark \
  --output <run>/rollouts.jsonl --concurrency 16 \
  ++observability_enabled=true ++model_call_capture_dir=<run>/model-calls
```

| Policy model | `mean/jury_score` | MedHELM | Difference | Rows scored | Masked | Health |
| --- | --- | --- | --- | --- | --- | --- |
| `azure/openai/gpt-5` | 4.782 | 4.858 | −0.076 | 120 | 0 | 120 healthy |
| `azure/openai/gpt-5-mini` | 4.760 | 4.826 | −0.066 | 120 | 0 | 120 healthy |
| `azure/openai/gpt-4o-mini` | 4.294 | 4.369 | −0.076 | 120 | 0 | 120 healthy |
| `nvidia/meta/llama-3.3-70b-instruct` | 4.109 | 4.124 | −0.015 | 120 | 0 | 120 healthy |
| `azure/openai/gpt-4.1` | 4.591 | not published | | 120 | 0 | 120 healthy |

- On the four models MedHELM published, the default jury scores 0.02 to 0.08 lower than MedHELM's and keeps their order.
- `python scripts/inspect_harness_conformance.py --bundle <run>/rollouts.jsonl --output <dir> --no-tools` exits 0 on each of the five bundles. `--no-tools` applies because the tasks dispatch no tools.
- A full run took about seven minutes with other runs beside it, server start included, and a median of about 50 seconds a task. It made 360 judge calls, about 1.1 million judge input tokens and 115,000 output tokens.
- Health checks 12 to 15 of the onboarding guide, which Gym does not run, were read by hand over the eleven full-run bundles (1,560 rollouts and 4,680 judge ratings; `score-check/hand_health_checks.py`). No task timed out: the slowest took 203 seconds. The tasks dispatch no tools. Every judge rating carries a judgement id and token counts. There is no failure row, masked row or zero-reward row, so no infrastructure failure was scored as a model answer.
- Readable run artifacts were searched for the full API-key value; it was not found.
- Of the other models MedHELM published, the gateway lists o3-mini and o4-mini but they are retired there.

## Repeatability

| Measurement | Result |
| --- | --- |
| Three separate full runs of `azure/openai/gpt-4o-mini` (`gpt-4o-mini`, `rep2-gpt-4o-mini`, `rep3-gpt-4o-mini`) | 4.294, 4.294, 4.303 |
| Two separate full runs of `nvidia/meta/llama-3.3-70b-instruct` (`llama-3.3-70b`, `rep2-llama-3.3-70b`) | 4.109, 4.115 |
| Three separate full runs of `azure/openai/gpt-5` (`gpt-5`, `rep2-gpt-5`, `rep3-gpt-5`) | 4.782, 4.779, 4.788 |
| One run of `azure/openai/gpt-5` with `--num-repeats 3` (`repeats3-gpt-5`), 360 of 360 healthy | 4.782, 4.790, 4.781; Gym's 95% interval across repeats [4.772, 4.796] |
| The first GPT-4o mini run's answers graded two more times (`rejudge1-gpt-4o-mini`, `rejudge2-gpt-4o-mini`) | 4.287, 4.286 |
| Ratings identical between gradings of the same answers | 98.2% and 98.5% of 1,080 |
| `gym eval compare` on the first two GPT-4o mini runs (`compare-repeats`) | `mean/jury_score` +0.0009; 44 of 120 tasks moved |

Run means of one model with this jury stay within 0.01 of each other: the standard deviation across runs is about 0.005 for each of the three models. The evidence gate exits 0 on the three GPT-5 repeat bundles as well.

## Score check

The check asks that the score match the reference inside the tolerance on one current frontier model and, for an external benchmark, that the original code's numbers be reproduced. Two references were checked. The tolerance is the two-sided Welch 95% interval for the difference between run means, the interval `gym eval compare` reports for a delta.

### MedHELM's own code on the same models: met

HELM at the pinned commit ran ACI-Bench through the same gateway, with the same policy models and the default jury (`helm-original/`). HELM built the prompts, the requests, the jury annotations and the Jury Score. Three things were set from outside: the deployments and the jury (`jury_config_path`); HELM's BERTScore and ROUGE metrics, which were left out; and the request to its Claude judge, sent without `top_p` and the penalties, which that model rejects beside a temperature. Each run is all 120 encounters with an empty request cache.

| Policy model | HELM runs | Gym runs | Gym − HELM | 95% interval | Result |
| --- | --- | --- | --- | --- | --- |
| `azure/openai/gpt-5`, 4,000 output tokens | 4.770, 4.776, 4.793 | 4.782, 4.779, 4.788, 4.782, 4.790, 4.781 | +0.004 | [−0.022, +0.030] | Inside |
| `azure/openai/gpt-4o-mini` | 4.289, 4.283, 4.300 | 4.294, 4.294, 4.303 | +0.006 | [−0.011, +0.024] | Inside |

The answers saved by HELM's first run of each model were also graded by this scorer with `gym eval reverify` (`helm-original/*-graded-by-gym`), so both implementations rated the same answers with the same judges:

| Answers of | HELM's Jury Score | This scorer | Difference, 95% interval | Ratings identical |
| --- | --- | --- | --- | --- |
| GPT-5 | 4.7704 | 4.7667 | −0.0037 [−0.0148, +0.0074] | 1,048 of 1,080 (97.0%) |
| GPT-4o mini | 4.2889 | 4.2861 | −0.0028 [−0.0120, +0.0056] | 1,061 of 1,080 (98.2%) |

The policy prompt and the jury prompt are identical to HELM's on 120 of 120 rows of both runs. For GPT-4o mini the share of identical ratings is what two gradings by this scorer alone give (98.2% and 98.5%, under Repeatability).

### MedHELM's published scores: not met, within 0.08

| Policy model | MedHELM | Gym runs | 95% interval of their mean | Result |
| --- | --- | --- | --- | --- |
| GPT-5 | 4.858 | 4.779 to 4.790, six | [4.779, 4.788] | Outside |
| GPT-4o mini | 4.369 | 4.294 to 4.303, three | [4.284, 4.310] | Outside |
| Llama 3.3 70B | 4.124 | 4.109 and 4.115 | [4.077, 4.147] | Inside |

MedHELM's release v2.0.0 is dated 2 June 2025 and v4.0.0 19 January 2026, about 18 and 10 months before these runs. With the judges that can be reached today, the scores are within 0.02 to 0.08 of the published ones on the 1-to-5 scale, and in the same order. An exact match is out of reach. The cause is the jury's deployments, measured under [The default jury against MedHELM's jury](#the-default-jury-against-medhelms-jury). HELM's own code on this gateway is as far from the published scores as this implementation is: a mean of 4.780 against 4.858 for GPT-5 and 4.291 against 4.369 for GPT-4o mini.

## What the jury does with planted answers

The answers of the `azure/openai/gpt-4.1` run were replaced and graded again, 120 rows each (`plant-gold`, `plant-half-note`, `plant-dialogue-copy`, `plant-wrong-patient`, `plant-refusal`).

| Answer given to the jury | `jury_score` | Accuracy | Completeness | Clarity | ROUGE-L |
| --- | --- | --- | --- | --- | --- |
| The reference note itself | 4.945 | 4.91 | 4.93 | 5.00 | 1.000 |
| The model's own note | 4.591 | 4.53 | 4.33 | 4.91 | 0.310 |
| The model's note cut in half | 3.885 | 4.37 | 3.21 | 4.08 | 0.225 |
| The dialogue pasted back | 1.686 | 1.98 | 1.79 | 1.28 | 0.196 |
| Another encounter's reference note | 1.618 | 1.02 | 1.04 | 2.79 | 0.198 |
| A one-sentence refusal | 1.000 | 1.00 | 1.00 | 1.00 | 0.017 |

On the pasted dialogue the GPT-4.1 judge averaged 2.60 where the other two averaged 1.43 and 1.03.

## Failure handling

| Fixture | Result |
| --- | --- |
| Judge fault (`fault-judge`): six tasks with one judge pointed at a model the gateway refuses (HTTP 403) | Six rows masked as `judge_failed` with a typed resources-server event carrying the HTTP status; every row kept its policy answer; none was scored on two judges |
| Judge recovery: `gym eval reverify --judge-failed-only` on that run with the default jury | Six of six rows graded from the saved answers, exit 0 |
| Provider fault (`fault-provider`): three tasks against a policy model the gateway refuses (HTTP 403), with `route_failures_to_sidecar` | Three failure rows typed `model_request_error` at the model boundary with the HTTP status; no row scored; health reports the run unhealthy with three of three not final |
| Provider fault with recovery (`fault-key`): three tasks with a rejected policy key (HTTP 401), then `gym eval run --resume` with a valid key | Three typed failure rows and none scored; after the resume three rows scored and three healthy |
| Cut and resume (`resume-test`): a 12-task run stopped with four rows saved, then `gym eval run --resume` | Four saved rows kept byte for byte; 12 distinct rows after, all scored, 12 healthy |
| Resume with changed settings (`resume-drift`) on a finished run | The same settings and another `--concurrency` are accepted and leave the saved rows unchanged; another output limit and another judge model are refused ("Cannot resume with incompatible …"), also leaving them unchanged |

With an output limit too small for a model that reasons first, answers come back empty: they score 1 and stay in the mean, `empty_answer_rate` reports them, and the health check marks those rollouts unhealthy. This was seen in development runs at 768 tokens, which are not kept.

## The third judge seat

Every run above was graded with `azure/anthropic/claude-sonnet-4-5` in the third seat. On 2026-11-30 the gateway stopped serving that model (its upstream answers "model not found"), and a run with that jury then ends every task as `judge_failed`, masked and unscored. The default of the seat is now `azure/anthropic/claude-sonnet-4-6`, the nearest model of the same family that the gateway serves. The other two seats are unchanged.

The saved answers of three full runs were graded again with the new default jury (`seat-sonnet-4.6-*`; `gym eval reverify` with `++judge_claude_model_name=azure/anthropic/claude-sonnet-4-6`), so both juries rated the same 120 answers of each model:

| Answers of | Jury with Sonnet 4.5 | Jury with Sonnet 4.6 | Difference | Third seat alone | Rows |
| --- | --- | --- | --- | --- | --- |
| GPT-5 | 4.782 | 4.819 | +0.037 | 4.742 to 4.844 | 120 |
| GPT-4o mini | 4.294 | 4.298 | +0.005 | 3.881 to 3.903 | 120 |
| Llama 3.3 70B | 4.109 | 4.117 | +0.007 | 3.539 to 3.539 | 120 |

The other two seats, asked again, moved by at most 0.017. No row was masked. The order of the three models is the same, and each jury score moves toward MedHELM's published one (4.858, 4.369 and 4.124). The comparisons with HELM's own code in the [Score check](#score-check) had the same jury on both sides, so they hold for the implementation whichever model sits in the seat; the scores in the tables above are those of the jury with Sonnet 4.5.

The score check against HELM's own code was then repeated with the new jury on both sides, as in the [Score check](#score-check): HELM at the pinned commit with its judge config naming the same three gateway models (`helm-original-sonnet-4.6/`), and this benchmark with its default jury (`seat-default-*`), three full runs a side for each model, at commit `f2125f83c` of this branch, whose benchmark files are the submitted ones except this file.

| Policy model | HELM runs | Gym runs | Gym − HELM | 95% interval | Result |
| --- | --- | --- | --- | --- | --- |
| `azure/openai/gpt-4o-mini` | 4.296, 4.299, 4.296 | 4.305, 4.304, 4.290 | +0.002 | [−0.018, +0.022] | Inside |
| `azure/openai/gpt-5` | 4.832, 4.825, 4.824 | 4.833, 4.815, 4.825 | −0.003 | [−0.022, +0.017] | Inside |

Each of the six Gym runs is 120 of 120 healthy with no failure or masked row, the evidence gate exits 0 on each, and every one of their 2,160 ratings carries a judgement id, token counts and the judge's model (`score-check/parity_runs_new_jury.py`, `score-check/hand_health_checks.py`). With the new jury this benchmark is 0.034 from MedHELM's published score for GPT-5 (4.824 against 4.858) and 0.070 for GPT-4o mini (4.299 against 4.369).

## Submission gates

Checked without a scheduler, with a three-task Slurm config for `aci_bench` that starts a vLLM policy service and carries the recovery policy shown in the README (`submit/`):

| Gate | Result |
| --- | --- |
| `gym eval submit --resolve-only` | Exit 0: the config composes and validates, with the recovery policy under the benchmark |
| `gym eval submit --dry-run`, `driver.gym_install.ref` at this change's commit | Before the branch was on GitHub: stops as designed, the commit is not found. On 2026-12-02, with `driver.gym_install.repo` at the fork that holds the branch: exit 0 with the reference check on, and the job script clones the fork and checks the commit out |
| `gym eval submit --dry-run`, `driver.gym_install.ref` at the base commit `d35258613` | Exit 0: the job script and the collector config render; the script prepares from `benchmarks/aci_bench/config.yaml` and carries the recovery policy |

The fault and cut fixtures on a scheduler are under [Submitted smoke](#submitted-smoke).

## Submitted smoke

`gym eval submit` on an internal Slurm cluster on 2026-11-30: five tasks, one GPU, a small open model served by vLLM inside the job (`Qwen/Qwen2.5-0.5B-Instruct`) and the jury on the gateway, with the gateway's address and key forwarded by `compute.forward_env`. The branch was not on GitHub then, so these jobs cloned the commit from a copy of the branch on the cluster's shared storage (`driver.gym_install.repo`); the last paragraph of this section has the run that clones from GitHub. Everything after the clone is the submitted path: the install, preparation inside the job, the model service, the driver, the judges, the collection and the health checks. The OpenTelemetry collector was switched off, because the cluster's nodes carry no collector binary; model-call capture, which a submitted job has on by default, stayed on.

| Job folder | Third seat | Result |
| --- | --- | --- |
| `submitted-smoke-23219744` | `azure/anthropic/claude-sonnet-4-5`, the default until then | Five tasks, each tried twice: ten `judge_failed` rows from the third seat, none scored, and the job reports the evaluation as incomplete. This is how the retirement of that judge was found; the other two judges answered |
| `submitted-smoke-23220226` | `azure/anthropic/claude-sonnet-4-6`, named in the run config | 5 of 5 rollouts scored and healthy, none unobserved; no failure or masked row; each rating names its judge; the evidence gate exits 0 on the bundle |
| `submitted-smoke-23220733` | The same | The same; `gym eval resubmit <job> aci_bench --recover --inspect` answers "accept: 5 of 5 rollouts scored, run health PASS, nothing to recover" |
| `submitted-smoke-23249862` | `azure/anthropic/claude-sonnet-4-6`, the default, at commit `067161ce9` of this branch, whose benchmark files are the submitted ones except this file (the branch was rebased once more afterwards) | The same, with the same answer from the inspection |

Each job folder holds `resolved-config.yaml` and `gym-job.json`. The key reached the job, since all three judges answered, and no file of a job folder holds it. The jury score of a 0.5B model on five tasks (about 3.0) is a smoke result, not the benchmark's score. Other submissions ended before any task, for reasons outside the benchmark: one on the missing collector binary, and two on nodes that could not start the model container.

Two fixtures were also submitted at commit `f2125f83c`:

| Fixture | What the scheduler run recorded |
| --- | --- |
| Judge fault (`submitted-fault-judge-23251369`): five tasks submitted with a judge key the gateway refuses (HTTP 401) | Each task tried twice: ten `judge_failed` rows, none scored, and the job reports the evaluation as incomplete and stops its chain. Gym's inspection reads the run as "0 of 5 rollouts are settled; 5 judge_recoverable remain" |
| Cut (`submitted-cut-23251376`): forty tasks, the job cancelled with fifteen rows saved | The fifteen rows are the same bytes after the chain's follow-up job, which reports 25 of 40 rollouts open and stops as designed after an operator's cancel |

The recovery of both, `gym eval resubmit <job> aci_bench --recover`, could not run on this cluster: it asks `sacct` for the `Restarts` field, which the cluster's Slurm (24.05) does not have, and stops with "scheduler unknown". The local fixtures under [Failure handling](#failure-handling) show the recovery of a judge fault and the resume of a cut run.

On 2026-12-02 the branch was on a fork on GitHub, and the smoke was submitted once more with `driver.gym_install.repo` at the fork and the reference check on (`submitted-smoke-23365834`). The job cloned commit `973dc74ab` from GitHub and checked it out, prepared the data inside the job, and scored 5 of 5 rollouts, all healthy, with the default jury: no failure or masked row, each rating names its judge, and the evidence gate exits 0 on the bundle. Gym's inspection answers "accept: 5 of 5 rollouts scored, run health PASS, nothing to recover". No file of the job folder holds the key. That commit and the present one differ in this file only.

## Exit checks

By the [Benchmark and Harness Onboarding Guide](https://rfc.frontier-evals.nvidia.com/m/frontier-eval-rfcs/r/benchmark-onboarding-journey), step 3:

| Check | Owner in the guide | Status | Evidence |
| --- | --- | --- | --- |
| EC-1, health | Benchmark PIC | Met | Every full run is 120 of 120 healthy with none unobserved, and the run with three repeats 360 of 360; checks 12 to 15 read by hand |
| EC-2, evidence gate | Harness PIC | Passes | Exit 0 on eight full-run bundles, with `--no-tools` because the tasks dispatch no tools |
| EC-3, score | Benchmark PIC | Met against the accepted reference, HELM's own code on the same models, with the earlier jury and again with the present one. Within 0.02 to 0.08 of MedHELM's published scores, a gap the Benchmark PIC accepts | [Score check](#score-check) |
| EC-4, config | Benchmark PIC and Harness PIC | Met | Each local run folder holds `rollouts_resolved_config.yaml`, the resolved config Gym saves with the result, with the key masked; each submitted job folder holds `resolved-config.yaml` and `gym-job.json` |
| EC-5, second harness | Benchmark PIC | Not needed at onboarding | |
| EC-6, harness report | Harness PIC | Not in this record | The simple agent is reused unchanged; its report belongs to the revision being qualified |
| EC-7, config repository (proposed) | Benchmark PIC | Not started | Binding, leaf, `--resolve-only` and the Evergreen dry run, in the Config Management Repo |

The guide gives two choices under EC-3 to the Benchmark PIC: whether a gap to the reference score is accepted, and a judge change that moves the scores against the reference. Both arise here. Decision of the Benchmark PIC, 2026-11-29: the gap to MedHELM's published scores is accepted, on the measured cause; the default jury is the gateway's models of MedHELM's three families; and HELM's own code on the same models is the reference for EC-3. Decision of the Benchmark PIC, 2026-12-01: `azure/anthropic/claude-sonnet-4-6` takes the third seat, on the measured difference in [The third judge seat](#the-third-judge-seat).

Still open, with the workload experimental and `verified: false`:

1. EC-7, in the Config Management Repo, and the steps after it (SWQA, the score band, the release), which follow the merge.
2. A recovery on a scheduler whose accounting has the field Gym asks for. The clone from GitHub is shown by the last run under [Submitted smoke](#submitted-smoke).
3. The run time agreed with the Deployment PIC against the four-hour target. Against hosted endpoints a full run takes about seven minutes, and fifteen for GPT-5.

No score band or certificate was created from these scores.

## Jury B upgrade and token-cap study (2026-12-17)

To test whether the MedHELM-proxy jury (`azure/openai/gpt-4.1`, `nvidia/meta/llama-3.3-70b-instruct`, `azure/anthropic/claude-sonnet-4-5`/`4-6`) was saturating on modern clinical models, all 120 saved ACI-Bench encounters across 11 models (`1,320` encounters; `1,308` non-empty notes and `12` empty notes scored `1.0` without judge calls) were re-graded on OpenRouter (`temperature = 0.0`, `max_tokens = 16384`, `$0.00` Inference Hub spend) using the exact `jury_prompt`, `parse_ratings`, and `score_grades` implementation in `resources_servers/aci_bench/verification.py`.

### Why the default jury moved to Jury B

- **Ceiling compression and length bias in the MedHELM-proxy jury:** `GPT-4.1` assigned `5` on `85.2%` of ratings and `Llama 3.3 70B` gave Clarity `5` on `99.5%`. Across the 8 non-Llama zero-empty models, the old jury spanned only `0.336` points (`4.534` to `4.870`), correlated strongly with note length (`r = +0.546`), and had low pairwise agreement (QWK `+0.320` to `+0.351`).
- **Jury B (`openai/gpt-6.2-sol`, `deepseek/deepseek-v4.1-flash-1017`, `z-ai/glm-5.3`):** Expands dynamic range across those 8 models **3.1×** (`0.336 → 1.053`, `3.727` to `4.780`), eliminates positive length bias (`r = +0.546 → −0.108`; Accuracy `r = −0.537`, penalizing verbose fabricated details), achieves Spearman $\rho = 0.982$ across all 11 models ($\rho = 0.983$ across the 9 zero-empty models) against the `GPT-6.2 Sol + Claude Opus 5.5 + DeepSeek V4.1 Flash` reference jury (`$6.37/eval`), and cuts OpenRouter public-list cost to **`$1.92/eval`** (measured at 2026-12-17 list prices; 2 open + 1 proprietary models, all available on both NVIDIA Inference Hub and OpenRouter).
- **Judge `max_tokens` bump (`4096 → 16384`) and timeout (`300s → 600s`):** At `max_tokens = 8192`, `deepseek/deepseek-v4.1-flash-1017` averaged ~3,750 reasoning tokens and truncated `5 / 1,308` calls. Raising `max_tokens` to `16384` recovered `4 / 5` of those calls (`1,307 / 1,308` valid; `1` remaining truncation on `gpt-6.2-sol: D2N147-aci`), while both `openai/gpt-6.2-sol` and `z-ai/glm-5.3` completed `1,308 / 1,308` (`0` failures, `0` truncations). Raising policy reasoning-model guidance from `--max-output-tokens 4000` to `--max-output-tokens 16384` avoids the empty-note `1.0` cliff observed on reasoning models (`9` empty notes on `nemotron-3.5-lightning`, `3` on `kimi-k3.1-pro` at 4,000 tokens).

### 11-model comparison on identical saved encounters (120 encounters each)

| Policy model | Empty | Old MedHELM proxy | Ref (`Sol+Opus+DSK`) | **Jury B (`Sol+DSK+GLM`)** | Sol | DSK | GLM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `claude-opus-5-5` | 0 | #3 (`4.789`) | #1 (`4.744`) | **#1 (`4.780`)** | 4.51 | 4.90 | 4.92 |
| `gpt-6.2-sol` | 0 | #6 (`4.624`) | #2 (`4.724`) | **#2 (`4.725`)** | 4.69 | 4.75 | 4.74 |
| `gemini-4-carbon` | 0 | #2 (`4.804`) | #3 (`4.657`) | **#3 (`4.710`)** | 4.49 | 4.82 | 4.82 |
| `deepseek-v4.1-flash-1017` | 0 | #9 (`4.534`) | #5 (`4.513`) | **#4 (`4.623`)** | 4.39 | 4.78 | 4.70 |
| `kimi-k3.1-pro` | 3 | #7 (`4.585`) | #4 (`4.543`) | **#5 (`4.571`; NE `4.663`)** | 4.52 | 4.75 | 4.72 |
| `nemotron-3.5-super-vl` | 0 | #5 (`4.663`) | #6 (`4.401`) | **#6 (`4.514`)** | 4.27 | 4.63 | 4.65 |
| `qwen4-35b-a3b` | 0 | #1 (`4.870`) | #7 (`4.332`) | **#7 (`4.494`)** | 4.13 | 4.63 | 4.72 |
| `nemotron-3-ultra` | 0 | #4 (`4.772`) | #8 (`4.172`) | **#8 (`4.310`)** | 3.96 | 4.48 | 4.49 |
| `nemotron-3-nano-30b` | 0 | #8 (`4.573`) | #10 (`3.548`) | **#9 (`3.727`)** | 3.31 | 4.01 | 3.86 |
| `llama-3.3-70b` | 0 | #11 (`4.109`) | #9 (`3.605`) | **#10 (`3.726`)** | 3.65 | 3.69 | 3.83 |
| `nemotron-3.5-lightning` | 9 | #10 (`4.146`) | #11 (`3.540`) | **#11 (`3.683`; NE `3.901`)** | 3.63 | 4.05 | 4.02 |

### Inter-judge agreement (pooled non-empty ratings, `n = 3,921–3,924`)

| Judge pair | Exact % | Within ±1 | QWK | Acc QWK | Cmp QWK | Clr QWK | Encounter $r$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `GLM 5.3` vs `DeepSeek V4.1 Flash` | 79.6% | 99.9% | **+0.787** | +0.784 | +0.759 | +0.734 | +0.849 |
| `GPT-6.2 Sol` vs `DeepSeek V4.1 Flash` | 59.6% | 99.5% | **+0.643** | +0.612 | +0.697 | +0.442 | +0.781 |
| `GLM 5.3` vs `GPT-6.2 Sol` | 58.6% | 99.3% | **+0.616** | +0.553 | +0.688 | +0.531 | +0.793 |
| *Old MedHELM proxy pairs (range)* | *58.5–67.2%* | *95.2–99.9%* | *+0.320–+0.351* | *+0.083–+0.206* | *+0.426–+0.542* | *+0.081–+0.624* | *+0.409–+0.591* |

**Series boundary:** Jury B scores are a new measurement series and are not directly comparable to the historical MedHELM-proxy scores above. The MedHELM-proxy override command remains supported and documented in `README.md`.
