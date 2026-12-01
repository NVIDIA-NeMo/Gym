# AGA ARM64 deployment: wrapper harness v2

This site handoff binds the public evaluation and GRPO integration to the assets restored on AGA. Wrapper harness v2 is used in both modes; the training policy is local Nemotron Super GA. This document records deployment paths, not portable defaults.

## Source and input bindings

| Input | AGA path or pin |
|---|---|
| User workspace | `/scratch/fsw/portfolios/nemotron/projects/nemotron_n4_omni/users/pritamb` |
| Gym development checkout | `/scratch/fsw/portfolios/nemotron/projects/nemotron_n4_omni/users/pritamb/Gym-pr6940-20261130` |
| Frozen evaluation / initial training Gym source | `/scratch/fsw/portfolios/nemotron/projects/nemotron_n4_omni/users/pritamb/saas_bench_development/aga_arm64/gym-pr6940-20261130/full106-v2-001/gym-source-sql-grader` at `7a4c277d4` |
| NeMo-RL source | `/scratch/fsw/portfolios/nemotron/projects/nemotron_n4_omni/users/pritamb/nemo-rl-nt4-20261130`, detached at `1c53d377725981b969e6fbd0da24eba4d92bd261` |
| Immutable prepared bundle | `/scratch/fsw/portfolios/nemotron/projects/nemotron_n4_omni/users/pritamb/saas_bench_development/aga_arm64/gym-pr6940-20261130/wrapper-v2-010/bundle` |
| Official 106 evaluation rows | `/scratch/fsw/portfolios/nemotron/projects/nemotron_n4_omni/users/pritamb/saas_bench_development/aga_arm64/gym-pr6940-20261130/wrapper-v2-010/all106-indexed.jsonl` |
| Native app image map and images | `/scratch/fsw/portfolios/nemotron/projects/nemotron_n4_omni/users/pritamb/saas_bench_development/aga_arm64/gym-pr6940-20261130/image-metadata-002/images` |
| Browser-Use 0.13.8 worker | `/scratch/fsw/portfolios/nemotron/projects/nemotron_n4_omni/users/pritamb/saas_bench_development/aga_arm64/gym-pr6940-20261130/wrapper-v2-worker/bin/python` |
| OpenCode 1.17.11 | `/scratch/fsw/portfolios/nemotron/projects/nemotron_n4_omni/users/pritamb/saas_bench_development/aga_arm64/gym-pr6940-20261130/opencode/opencode` |
| Local Super GA HF weights | `/scratch/fsw/portfolios/nemotron/projects/nemotron_n4_omni/users/pritamb/saas_bench_development/aga_arm64/native-v11-20261125/work/saas_bench_assets/models/nemotron_super_ga` |
| Verified restored pilot38 source | `/scratch/fsw/portfolios/nemotron/projects/nemotron_n4_omni/users/pritamb/saas_bench_development/aga_arm64/gym-pr6940-20261130/wrapper-v2-004/grpo-release/saas-v11-grpo-pilot38` |

The application payloads are from `s3://saas_bench_assets/assets/arm_v1_1/20261125T183607Z/`; pilot38 is from `s3://saas_bench_assets/assets/grpo/saas_v11_pilot38/20261130-v1/`. Image preparation verifies all 31 components. Existing image working-directory metadata corrections, Redis aliases and the recorded Pretix/PostgreSQL compatibility image are retained; no new app payload or benchmark goal is substituted by wrapper v2.

There are 22 native app stacks. The 23rd app, e-label, runs its ARM application against an episode-owned original x86 SQL Server VM sidecar with a fresh disk overlay and seed verification. It is not a fully native ARM database. `agriculture_003`, `agriculture_012` and `agriculture_042` require this adapter. The site supervisor starts and stops the SQL VM; Gym validates the private allocation-bound state, passes the original application/database credentials through a private SQL-only Unix relay, and routes only the owned SQL container's verifier exec/cp operations through its private Docker socket. Companion apps continue in Enroot. No task grading criteria are changed.

## Evaluation

Campaign directory: `/scratch/fsw/portfolios/nemotron/projects/nemotron_n4_omni/users/pritamb/saas_bench_development/aga_arm64/gym-pr6940-20261130/full106-v2-001`.

`settings.json`, `current-code-pin.json`, `site.yaml` and `smoke-selection.json` bind the source, prepared data and assets. `jobs.json` records 32 one-node primary jobs and one `afterany` successor per primary. Each job runs at most two unfinished assigned samples sequentially; saved valid zero/partial grades are preserved. All 106 tasks belong to the fresh campaign. Jobs use account `nemotron_n4_omni`, partition `batch`, QoS `normal`, four GPUs per node and a four-hour limit. The separate six-action SQL-sidecar protocol job gates the full wave. The current grading protocol gate is job2453132; the 32 primary and32 dependent jobs are2453139–2453203. They are dependency-gated, not successful full-benchmark samples. The continuation controller preserves saved valid grades even if aggregation exits unsuccessfully and retries only confirmed walltime/preemption/node-loss interruptions; software faults require diagnosis.

The prior ten-sample v2 wave completed with ten valid unmasked results covering all 22 native stacks. Rewards were 0.000–0.182; no task received full credit. A valid pipeline result is not a solved task or a full-106 benchmark result. Its evidence is `/scratch/fsw/portfolios/nemotron/projects/nemotron_n4_omni/users/pritamb/saas_bench_development/aga_arm64/gym-pr6940-20261130/wrapper-v2-007/validation.json`.

## Synchronous GRPO smoke

Run directory: `/scratch/fsw/portfolios/nemotron/projects/nemotron_n4_omni/users/pritamb/saas_bench_development/aga_arm64/grpo-sync-wrapper-v2-001`.

The run's `sync-aga.yaml`, `gym-site.yaml` and `operations/site-env.sh` override the portable sync recipe for 16 four-GPU AGA nodes: eight training nodes and eight rollout nodes, four prompts × two generations, two optimizer updates. The named four-prompt subset uses the unchanged Watcharr, OpnForm, SiYuan and Recipya pilot tasks and frozen rubrics; it is not a run of all 38 training tasks. The qualified teammate profile is 65536 context / 4096 output tokens with framework temperature/top-p 1/1. GRPO keeps history rewriting, parser refetch and SDK retries disabled. Native JSON-schema forcing is not enabled. Returned-history forest capture must admit original inner actor serving IDs, tokens and log probabilities; launcher calls must not become training examples.

Trainer candidate: `gitlab-master.nvidia.com:5005/dl/joc/nemo-ci/nt4-posttraining/rl:pipe.85373838-arm`, pinned to manifest `sha256:a8d396c9089084e3e096e5de85a48b5ee91fda24b9701e2f1fb90154268c44de`. Registry verification confirms linux/arm64; the candidate was built from a different NeMo-RL revision. The actual installed Bridge matches the supplied before hash. GPU job2453103 passed the corrected vision-boundary placement and CUDA attention forward/backward check on GB300; this is not a full model/RADIO qualification. Trainer schema validation runs in the base trainer interpreter, and Gym validation uses the prebuilt NemoGym actor interpreter. CPU ARM config job2453380 gates sync training job2453276. `image-import.json`, `admission-job.json` and `training-job.json` record jobs and dependencies. The supplied Bridge overlay is installed only when the actual dependency matches its recorded before/after SHA. The installed image was inspected at `/opt/nemo-rl/3rdparty/Megatron-Bridge-workspace/Megatron-Bridge/src/megatron/bridge/models/nemotron_omni/modeling_nemotron_omni.py`; its base interpreter is `/opt/nemo_rl_venv/bin/python` and the Gym actor interpreter is `/opt/ray_venvs/nemo_rl.environments.nemo_gym.NemoGym/bin/python`. Training invokes the pinned root `ray.sub` without editing NeMo-RL source.

This site uses the matching local GA HF weights and the framework's supported automatic HF-to-Megatron conversion into a fresh shared cache, rather than inventing a native checkpoint path. Caches and run outputs live under the project; node-specific cache paths are evaluated on each node. Container home directories remain read-only. This image reads `FLASHINFER_WORKSPACE_BASE` rather than `FLASHINFER_WORKSPACE_DIR`; the site environment directs it to the node-specific project cache. Every node must pass source, checkpoint, dependency and GPU admission. The genuine GPU idle guard remains 28 minutes.

A successful bounded v2 rollout has already returned an unmasked judged reward of 0.15 with five original actor-response witnesses and a matching terminal response ID. This establishes actor/capture/judge operation, not optimizer readiness. The final Gym observation collector records model calls but no structured turn entries; the NeMo-RL returned-history forest path still requires real learner-admission validation. Accept the training smoke only after two finite optimizer updates and policy refits, with per-rollout reward/mask/judge statistics and exact consumed inner capture IDs. Keep the full-batch admission guard.

Private credentials are external file inputs; do not add their contents to YAML, archives or logs. The portable training and dataset handoffs remain [grpo-agent-handoff.md](grpo-agent-handoff.md) and [grpo-dataset-handoff.md](grpo-dataset-handoff.md). Runtime job state is authoritative; queued jobs and successful preparation are not completed training.

## Three-task verifier recovery

The full evaluation exposed an image metadata mismatch in the pristine code-server verification path (`software_005`, `software_040`). Fresh bundles explicitly admit the code-server image for isolated ground-truth reads; inspection checks the prepared environment's image-map hash, image size and captured modification time. Admission failures are recorded independently of task exception handling.

`healthcare_045` ships a recursive exception formatter and raises infrastructure-style exceptions for missing task outputs. A compatibility repair applies only to its exact pinned SHA-256. It fixes the formatter and classifies confirmed missing forms/documents as failed criteria; SQL/HTTP faults remain verifier errors. The original verifier file stays unchanged, and each execution records the original and repaired source hashes. The software missing-table exception is gradeable only when its preceding existence check confirms absence. Goals, expected values, weights and score calculations are preserved.

The three affected tasks run in fresh allocations with the same local Super GA and wrapper profile. Historical results and error evidence remain separate from these reruns.
