# Terminal-Bench prefix pass@K

Prefix pass@K on Terminal-Bench. The harness reproduces a reference
base-model harness (its protocol v2) and was checked against it; the configs
default to **protocol v3**, which fixes the measurement errors the port's
validation found in v2 (see "Protocol v3"). The README's "Terminal-Bench 2.1"
section has the commands; this page has what the benchmark measures, what each
switch does, and the checks behind both protocols.

**EVALUATION ONLY.** Terminal-Bench tasks carry canary GUIDs. The trajectories,
the rows built from them and the candidates' generations must never enter a
training corpus.

## What a row is

A row is a **point**: one step of a successful GLM-5.3 trajectory (mini-SWE in
function-calling mode) at which a set of the task's tests first passes and
stays passing -- a D2 point. A rollout replays the trajectory's steps 1..T-1 in
a fresh task sandbox, the candidate produces step T onward (up to 3 forwards),
and the rollout passes when every test in the row's `target_tests` and
`no_break_tests` passes. A task can have several points, so pass@k is computed
per point, averaged over the task's points, then over tasks with equal weight
(`score_terminal_bench.py`).

| benchmark | config | default point set: rows / tasks | other point sets: rows / tasks | grading |
|---|---|---|---|---|
| Terminal-Bench 2.1 | `terminal_bench_2_1.yaml` | v3: 83 / 62, one trajectory per task | v2: 87 / 65 | in the task sandbox, per test |
| Terminal-Bench 4.1 | `terminal_bench_4_1.yaml` | v4: 47 / 32 (made from TB 4.0's v3.1) | -- | in the package's verifier sandbox, per CTRF test or criterion |

The prepare script builds v3 (the benchmark's section of
`data/terminal_bench_points_v3.json` applied to the inputs' points);
`PREFIX_PASS_K_TB_POINTS=v2` builds the inputs' points unchanged.

## Inputs

The trajectories, point lists and task folders are not in the repository. The
prepare script reads them from `PREFIX_PASS_K_TB_ROOT` (default
`~/prefix-pass-k/prefix-pass-k-tb-inputs`), laid out per benchmark:

```
$PREFIX_PASS_K_TB_ROOT/terminal_bench_2_1/
  points_d2.json        {"points": [{task_id, run, turn, target_tests, no_break_tests, is_D1}, ...]}
  images.json           {task_id: docker image}
  runs/<task>/<trial>/agent.traj.json.gz   the captured trajectory (Gym mini_swe_agent_sandboxed_agent, function calling)
  tasks/<task>/         the Terminal-Bench 2.1 task folder (task.toml, tests/, ...)
```

The rows name each `task_folder` by its absolute path, so build them on the
machine the resources server runs on.

Terminal-Bench 4.1 rows name the packages Gym's Terminal-Bench 4.1 benchmark
pins (`benchmarks/terminal_bench_4/manifest.json`, images pinned by digest), so
its inputs hold no task folders or images:

```
$PREFIX_PASS_K_TB_ROOT/terminal_bench_4/
  points_d2.json, points_d2_v3.1_added.json   point set v3.1, located on TB 4.0
  egress_allow.json     {task_id: [hosts]}: PyPI for the tasks whose trajectories pip-install
  resources.json        {task_id: {agent: {cpu, memory_mib, disk_gib}, verifier: {...}}}
  runs/<task>/<trial>/agent.traj.json.gz
```

## The wire: `fence`

The traces are function-calling (`bash` tool calls), but a base checkpoint
reads them tool-free: every call is shown as a ```` ```bash ```` fence inside
its assistant turn, no tool schema is shown, the continuation is prefilled
with an open fence, and the action is the first fenced block of the reply
(`base_model` `wire: fence`). The agent stays on the function-calling wire: the
model server returns the parsed command as a `bash` tool call. An unparseable
reply costs its forward and is resampled from the same transcript.

## Switches

Everything new is off by default, so the other prefix pass@K configs are
unchanged. The Terminal-Bench configs turn all of it on; set any switch back
with `++` on the command line to measure what it is worth. The last three rows
are v3's; off, with the v2 point set, they give protocol v2.

| switch | where | default | TB configs | does |
|---|---|---|---|---|
| `wire: fence` | base_model | `backticks` | `fence` | the reference's tool-free rendering, steer, prefill and five stop strings |
| `server_stop_limit` | base_model | none | none (4 for a server that caps `stop`) | send at most this many stop strings; the rest are still cut client-side |
| `stream` | base_model | `false` | `true` for servers that ignore `stop` | close the completion at the first stop string; such a server otherwise decodes all 8192 tokens before the command runs |
| `prefix_transcript` | agent | `live` | `captured` | the candidate reads GLM's recorded transcript; commands still re-run to rebuild the state |
| `new_session` | agent | `false` | `true` | `setsid -w` per command, so `server &` survives the command that started it |
| `sandboxed_harness_output` | agent | `false` | `true` | observations as mini_swe_agent_sandboxed_agent reported them, sandbox status text included |
| `keep_candidate_text` | agent | `false` | `true` | the candidate's own text stays in its turns |
| `submit_without_running` | agent | `false` | `true` | a command naming the submit sentinel submits without running |
| `grade_wait_bg_s` | agent | none | `200` | before grading, wait up to 200 s for background work the prefix started to go quiet |
| `report_agent_sandbox_oom` | agent (base setting) | `false` | `true` | an out-of-memory kill ends the turn as `provider_oom_killed`; with the resources server's `outcome_policy` it scores 0 instead of being retried |
| `track_git` | agent | `true` | `false` | no harness git commands in the task's sandbox |
| `prepare_package_sources` | TB 2.1 server | `true` | `false` | no `apt-get update` before the agent |
| `apply_test_sh_patches` | TB 2.1 server | `true` | `false` | the tests as the reference ran them |
| `per_test_reward` | TB 2.1 server | `false` | `true` | reward from the row's tests in the CTRF report |
| `sandbox_config.provider_options.network_policy` | TB 2.1 server | the provider's deny-all egress | `defaultAction: allow` | open egress, as the trajectories were captured and graded: most tasks' `test.sh` installs curl and uv first, and under deny-all no test run writes a report |
| row `sandbox_resources`, `verifier_timeout_s` | TB 2.1 server | config | from task.toml | each task's own CPU, memory and verifier timeout (most TB 2.1 tasks: 1 CPU, 2 GB) |
| `PREFIX_PASS_K_TB_POINTS` | prepare script | `v3` | `v3` | **v3:** the point set with the screen's edits applied |
| `grade_wait_io` | agent | `false` | `true` | **v3:** the grading wait also waits for processes that still read or write |
| `missing_report_is_failure` | TB 2.1 server | `false` | `true` | **v3:** a test run with no report scores 0 unless the environment stopped it |

**Why the grading wait.** 15 of the 87 TB 2.1 points have a prefix that leaves
work running in the background (a build, a download, a server warming up).
Whether it finishes before the tests run used to depend on how long the model
took to answer, i.e. on the serving stack rather than the checkpoint: on the
same checkpoint, streamed calls scored 7.7 points lower than calls that decode
to the cap (95% CI [-14.1, -1.4]) on those 15 points. The wait removes that
dependence; it is usually about 11 s.

## Protocol v3

v2 is the reference's protocol; porting it surfaced three ways it mismeasures.
v3 fixes each, and each fix is one switch above.

**1. The point set.** An 8-repeat screen of every point (gold with and without
the grading wait, contamination with it) flagged points that are free,
impossible or a measure of the environment, and the parity runs one more
(`hf-model-inference@t4`). One is moved to its real decisive step and four are
dropped, `mcmc-sampling-stan` because its candidate position failed the screen
of the v3 point set:

| point | in v2 | v3 |
|---|---|---|
| `rstan-to-pystan@t46` | under the wait the prefix alone passes (contamination 8/8): t42 fixes the crash at the end of the analysis and reruns it, and t43-t46 only wait for it | **moved to t42**: replay 1..42 passes 8/8, replay 1..41 0/8 |
| `mcmc-sampling-stan@t37` | under the wait the prefix alone passes (contamination 5/8): the background `rstan` install finishes during it, and t37 only runs the sampling | **dropped**: no clean position -- replay 1..31 (the relaunch after the `libgfortran` fix) passes 8/8, but replay 1..30 passes 1 of 16, an earlier background install sometimes completing once the link is fixed |
| `feal-linear-cryptanalysis@t54` | an attack the prefix left running overwrites the decisive output during the wait: gold 3/8 with it, 8/8 without | **dropped**: moving it only re-times the race |
| `largest-eigenval@t8` | the target is a speed test: under load GLM's own step passes it 1 of 16 times | **dropped**: it measures the sandbox's CPU |
| `hf-model-inference@t4` | step T downloads a model within the 30 s command timeout | **dropped**: it measures download speed; the task keeps t8 |

A moved point keeps its target and no-break tests; only the turn the
candidate takes over at changes, so its id changes (`rstan-to-pystan@t42`).

**2. The grading wait misses I/O-bound work.** The v2 wait ends when processes
the replay started stop using CPU. A download or an `apt-get install` spends
almost none, so the wait could end while one was still running, and the tests
then found dpkg locked and wrote no report: 7 of 24 gold replays of
`adaptive-rejection-sampler@t8` were masked that way. `grade_wait_io` also
counts bytes read and written (`/proc/<pid>/io`, sockets included): 1 of 8
masked. The remaining case is a download that is stalled rather than slow --
no CPU, no bytes -- which is indistinguishable from an idle process, and stays
masked as the environment's doing.

**3. A missing test report was never the rollout's fault.** v2 masks every
test run that writes no report (other than an OOM kill), so failures the
candidate caused drop out of n and pass@k rises. Across the v2 parity runs
and screens, 17 test runs wrote no report: 6 on `query-optimize@t6` ran the
tests into their 1800 s limit, one candidate built a C extension that crashed
pytest, one overwrote `/usr/bin/python3`, and 9 were the dpkg lock above, most
of them in gold replays with no candidate at all. `missing_report_is_failure`
scores a missing report 0 (`failure_kind` `terminal_bench_2_1:tests_timed_out`
or `terminal_bench_2_1:no_test_report`) unless the environment stopped the
run: an exception from the test run or the sandbox, or test output showing the
test script's own downloads failing or dpkg held. Those stay masked as
`verifier_error`.

The screen also fixes how pass@k is reported: `score_terminal_bench.py`
reports a k some point has fewer graded rollouts for as insufficient instead of
estimating pass@min(k, n) under the label pass@k (`--clip-k` estimates it
anyway, as the reference's tables did).

## Validation of the port (protocol v2, v2 point set)

These checks compare the port with the reference on the reference's own
protocol and points; they are what established the weak points v3 fixes.

| check | TB 2.1 |
|---|---|
| first prompt byte-identical to the reference candidates' | **87/87** |
| gold check (replay 1..T, one repeat): every row passes | 85/87, both misses explained below |
| contamination screen (replay 1..T-1): no row passes | 85/87: two v2-inherent points below |
| 8-repeat screen: points whose gold passes >= 7/8 with the wait and whose prefix alone never passes | 83/87 |

Every row that misbehaves does so in the reference as well: the port
reproduces the point set, including its weak points. v3 drops or moves the
ones it can (above); `score_terminal_bench.py --exclude-point` scores without
others.

| point | what happens | in the reference |
|---|---|---|
| `rstan-to-pystan@t46` | the prefix starts the sampling in the background and step T only waits for it; under the grading wait it finishes either way, so the prefix alone passes (contamination 8/8) | v2 arms pass 27-32 of 32; the same checkpoints without the wait, 13-31 |
| `mcmc-sampling-stan@t37` | the same with a background package build (contamination 6/6) | v2 arms pass 24-30 of 32 |
| `feal-linear-cryptanalysis@t54` | a background brute-force left by the prefix overwrites the decisive output when it finishes during the wait; gold passes with the wait off | v2 arms pass 0-7 of 32; without the wait, up to 13 |
| `adaptive-rejection-sampler@t8` | a background `apt-get` download uses little CPU, so the CPU-based wait ends before it; with 32 rows starting at once the tests found dpkg locked (no report, masked); alone it passes. In the 8-repeat screen 7 of 24 rollouts were masked this way | all 32 samples of one arm graded |
| `largest-eigenval@t8` | the target is a speed test (`test_speedup`): with ~140 sandboxes replaying at once GLM's own step passed it 1 of 16 times in the 8-repeat screen, though it passed the one-repeat gold check | one arm 9/32 |
| `hf-model-inference@t4` | step T downloads a model within the 30 s timeout: it measures download speed (Gym 16/16 vs reference 9/32 for Qwen) | the same step, slower downloads |

## Parity with the reference (protocol v2)

Same checkpoints, same points, same success rule, compared against the
reference's own per-sample results. Where a few masked rollouts leave a point
short of K, both sides use pass@min(k, n) on it, as the reference's tables do
(`--clip-k`). Each cell is Gym / reference, the difference, and its 95%
interval from 1,000 paired task-bootstrap resamples. *r* is the correlation of
the two runs' per-point success rates.

**All 87 points / 65 tasks**

| checkpoint | protocol | K | pass@1 | pass@8 | pass@16 | pass@32 | r |
|---|---|---|---|---|---|---|---|
| Qwen3.5-35B-A3B-Base (vLLM) | no wait | 16 / 32 | 34.38 / 32.47, +1.90 [-0.90, +4.92] | 64.36 / 61.95, +2.40 [-0.90, +5.41] | 72.05 / 70.02, +2.03 [-2.35, +5.86] | | 0.943 |
| DeepSeek-V4-Flash-Base (vLLM) | no wait | 16 / 32 | 27.19 / 23.53, +3.66 [+0.62, +6.85] | 62.06 / 59.21, +2.85 [-1.81, +7.20] | 70.51 / 67.27, +3.24 [-2.58, +8.52] | | 0.903 |

**Without the 15 background points and `hf-model-inference@t4` (71 points / 54 tasks)**

| checkpoint | pass@1 | pass@8 | pass@16 | pass@32 | r |
|---|---|---|---|---|---|
| Qwen3.5-35B-A3B-Base | 31.46 / 31.72, -0.26 [-2.43, +1.98] | 61.18 / 60.57, +0.61 [-2.73, +3.66] | 69.75 / 68.54, +1.21 [-3.72, +5.58] | | 0.972 |
| DeepSeek-V4-Flash-Base | 23.57 / 22.55, +1.02 [-2.00, +4.08] | 57.72 / 57.84, -0.12 [-6.38, +5.43] | 66.05 / 65.85, +0.20 [-6.88, +7.43] | | 0.921 |

**Both checkpoints match the reference.** Away from the
environment-sensitive points every difference is within about one point and
every interval contains 0; no single point differs (two-proportion test,
Bonferroni). On all 87, the excess comes from three points whose outcome
depends on how fast the sandbox is rather than on the model.

## v3: validation and baselines

**Screen of the v3 point set**, 8 repeats with the v3 config (grading wait on
CPU and I/O, missing reports scored):

| | TB 2.1 (83 points) |
|---|---|
| gold (replay 1..T): passes | 659 of 663 graded; every point at least 7/8 |
| contamination (replay 1..T-1): passes | 0 of 664 |
| masked | 1: `adaptive-rejection-sampler@t8`, dpkg held by the prefix's stalled `apt-get` |
| scored 0 by `missing_report_is_failure` | 0 |

The grading wait reached its 200 s cap on 12 gold rollouts; all but one still
passed. The exception is `rstan-to-pystan@t42` (7/8 here, 8/8 when screened
alone), whose rerun of the analysis needs 90-180 s: it is the point closest to
the cap.

**Baselines on v3**, 16 samples per point, the config as shipped. Scores in %,
95% intervals from 1,000 task bootstrap resamples. 83 points / 62 tasks.

| checkpoint | pass@1 | pass@8 | pass@16 | masked | scored 0 for a missing report |
|---|---|---|---|---|---|
| Qwen3.5-35B-A3B-Base (vLLM) | 33.63 [25.7, 42.0] | 63.38 [53.1, 73.2] | 70.16 [59.1, 80.1] | 0 | 0 |
| DeepSeek-V4-Flash-Base (vLLM) | 24.60 [17.9, 31.5] | 58.07 [48.2, 67.5] | 68.55 [58.1, 79.0]¹ | 1 | 4 (`query-optimize@t6` x3, `cobol-modernization@t39`: tests timed out) |
| Hy4-flash-Base (vLLM)² | 43.22 [35.0, 51.5] | 72.92 [64.1, 81.5] | 79.58 [71.1, 87.6] | 0 | 2 (tests timed out) |
| Hy4-Base (vLLM)² | 55.83 [47.1, 64.6] | 83.06 [75.6, 89.8] | 88.24 [81.4, 94.2] | 0 | 1 (tests timed out) |
| DeepSeek-V4-Flash-Base (vLLM)², rerun | 23.87 [17.9, 30.1] | 56.54 [46.6, 65.8] | 63.79 [53.9, 73.8] | 0 | 4 (tests timed out) |

¹ A lost sandbox masked one rollout of `code-from-image@t33`, leaving it 15;
pass@16 uses pass@15 there (`--clip-k`).

² 32 samples per point; `server_stop_limit: 4`, `top_p: 1.0`. pass@32: Hy4-flash-Base
84.68 [76.6, 91.9], Hy4-Base 91.40 [84.7, 97.3], DeepSeek-V4-Flash-Base 68.82
[58.6, 79.0]. The DeepSeek-V4-Flash-Base rerun agrees with the K=16 run above
within its intervals.

On the 82 points v2 and v3 share, the protocol changes move no score beyond
noise (every pass@1 difference's interval contains 0); the point-set edits
lower scores by 0.4-2.0 points at pass@1, since what they removed was mostly
free.

## Terminal-Bench 4.1

`terminal_bench_4_1.yaml` runs the same points, wire, switches and scoring on
the Terminal-Bench 4.1 packages Gym's Terminal-Bench 4.1 benchmark pins. The
trajectories and points were located on TB 4.0 (point set v3.1: 56 points over
37 tasks). 4.1 changed what the verifiers report -- many tests are now
rewardkit criteria under new names, and some tasks gained gates or tighter
thresholds -- so the points were re-checked on 4.1 and renamed: point set v4,
`data/terminal_bench_points_v4.json`, which records why for each change.

The resources server grades a row from the verifier's CTRF report
(`per_test_reward`): the rollout passes when every name in `target_tests` and
`no_break_tests` is reported and passed. A row with `task_level_reward` (three
points whose decisive step is the whole task) passes when the official reward
is 1. A verifier that writes a reward but no report scores 0
(`missing_report_is_failure`); the zeros Harbor itself reports (verifier
timeout, no reward file) are scored as Gym's Terminal-Bench 4.1 benchmark
scores them.

**From v3.1 to v4.** Both checks are model-free replays on 4.1 (`gold`,
replay 1..T, and `contamination`, replay 1..T-1, as above):

| | points |
|---|---|
| the inputs' points (`points_d2.json` + `points_d2_v3.1_added.json`) | 60 over 38 tasks |
| dropped by v3 on 4.0 (`interleaved-vigenere@t9`, `formal-crypto@t83`, `mvcc-lsm-compaction@t9`, `mp-checkpoint-consolidation@t60`) | 4 |
| v3.1 | 56 over 37 tasks |
| kept, test names unchanged | 21 |
| kept, renamed mechanically: 4.1 reports the same tests without their file and class prefix, kebab-cased or split per entry (`test_x:HOF-1`, `test_voice_x[Alto]`, `<Class>_<test>`) | 17 |
| kept, mapped to rewritten criteria by what each checks (`embedding-drift-monitor` x3, `formal-crypto` x2, `biped-contact-dynamics` x2) or with a removed no-break test left out (`cargo-flight-dispatch` x3) | 10 |
| dropped: fail at T on 4.1 | 7 |
| dropped: flaky at T on 4.1 (`gsea-proteomics@t14`) | 1 |
| dropped: flaky at T in the 8-repeat screen (`uefi-bootkit@t54`) | 1 |
| **v4** | **47 over 32 tasks** |

The nine 4.1 drops:

| point | on 4.1 |
|---|---|
| `wal-recovery-ordering@t7`..`t10` | a new fail-fast gate (`test_isolated_recovery_gate`) fails at these turns and stops the run before any target is reported; the task keeps `t11`, the first turn that passes the gate |
| `batched-eval-parity@t23` | the target criterion's rewardkit worker times out at 55 s (3 of 3 runs) |
| `freecad-platform-drawing@t172` (task level) | the spec consistency score is 0.79 against a new 0.9 threshold |
| `ks-solver-cpp@t330` (task level) | relative MSE 8.4e-7 against 1e-7 |
| `gsea-proteomics@t14` | gold 1 of 4: the replayed analysis does not reliably finish writing `/results` (`output.csv`, `gsea_stats.tsv`, `leading_edge_intersection.txt` are missing when the tests run); the task leaves the set |
| `uefi-bootkit@t54` | gold 6 of 8 in the screen below: both misses fail the QEMU boot tests (`boot1_steady_state` onward) that pass in the other six; the task leaves the set |

No mapping fell back to `task_level_reward`: every 4.0 target and no-break test
of a kept point has a 4.1 name, and each mapped name passes at T.

**Check of v4**, `terminal_bench_4_1.yaml` as shipped. One repeat checked the
renames and drops (the 48 points then in v4 passed gold 48/48 and
contamination 0/48); an 8-repeat screen, as for TB 2.1's v3, then dropped
`uefi-bootkit@t54`:

| | one repeat | 8 repeats |
|---|---|---|
| gold (replay 1..T): passes | 47 of 47 | 375 of 376; every point >= 7/8 (46 at 8/8) |
| contamination (replay 1..T-1): passes | 0 of 47 | 0 of 376 |
| masked | 0 | 0 |
| scored 0 by `missing_report_is_failure` | 0 | 0 |

The same one-repeat run checked `gsea-proteomics@t14` (above).

4.0 baselines do not carry over: the tasks, the tests and the point set all
changed. **Baselines on v4**, 16 samples per point, the config as shipped
(vLLM, `server_stop_limit: 4`, `top_p: 1.0`). Scores in %, 95% intervals from
1,000 task bootstrap resamples. 47 points / 32 tasks.

| checkpoint | pass@1 | pass@8 | pass@16 | masked | scored 0 for a missing report |
|---|---|---|---|---|---|
| Hy4-Base (vLLM) | 46.88 [35.6, 59.0] | 76.96 [64.9, 88.5] | 80.73 [68.2, 92.7] | 0 | 0 |
| Hy4-flash-Base (vLLM) | 30.53 [20.3, 42.3] | 60.69 [46.9, 75.1] | 68.75 [53.7, 83.3] | 0 | 0 |
| DeepSeek-V4-Flash-Base (vLLM) | 16.54 [8.5, 27.1] | 35.58 [22.7, 51.1] | 41.67 [27.6, 57.3] | 0 | 0 |

The grading wait reaches its 200 s cap on about a fifth of TB 4.1 rollouts
(10x TB 2.1's rate): several 4.1 tasks leave long builds or services running.
