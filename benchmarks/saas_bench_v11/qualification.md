# Wrapper harness v2: evaluation and async GRPO qualification

The working reference is Nano8877 job **2606231**: 16 ARM64 GB300 nodes, two finite full-parameter async GRPO updates and a verified final model/optimizer/data-plane checkpoint. Evaluation is qualified separately by ten official v1.1 samples in job **2594866**, using Super GA serving and a ten-step cap. These are harness smoke results, not benchmark scores. Machine-readable details are in [qualification-result.json](qualification-result.json).

## Sources and dependencies

The successful source pins are Gym `420e6daf3a42354659deb47355f29a069862b6ad` and NeMo-RL `66cde9a06a5e5f35312a1a6d147efc5a13620d9b`. Every tracked file was compared with the frozen run archives and matched. This integration builds on merged eval PR [#5969](https://github.com/NVIDIA-NeMo/Gym/pull/5969), Gym [#7257](https://github.com/NVIDIA-NeMo/Gym/pull/7257) and NeMo-RL [!924](https://gitlab-master.nvidia.com/dl/nemo/rl/-/merge_requests/924). The final companion changes are Gym [#7309](https://github.com/NVIDIA-NeMo/Gym/pull/7309), targeting `main`, and NeMo-RL [!942](https://gitlab-master.nvidia.com/dl/nemo/rl/-/merge_requests/942), targeting `nt4-posttraining`.

Install Browser-Use **0.13.8**, MCP 1.26.0, Playwright 1.65.2 and OpenCode 1.17.11, using the shipped worker requirements and matching browser binaries. Supply the admitted ARM trainer, Megatron Bridge/Core dependencies, checkpoint writer patches and matching HF/native Nano8877 weights separately. The paired NeMo-RL `tools/saasbench/README.md` describes the required runtime changes. A source checkout alone does not install them.

Set `NEMO_GYM_EXTRA_ROOTS` to the selected Gym checkout in every Gym process. Record actual imported paths; `PYTHONPATH` alone can leave stale editable installs active. Keep app images, task inputs, frozen rubrics, judge settings and credentials external to Git.

## Ten-sample evaluation

Prepare the official evaluation rows with `benchmarks.saas_bench_v11.prepare`, retaining task and verifier identities. Select ten distinct official task IDs and supply the policy endpoint and verifier judge access separately.

```bash
export NEMO_GYM_EXTRA_ROOTS="$NEMO_GYM_ROOT"
cd "$NEMO_GYM_ROOT"
gym eval run --benchmark saas_bench_v11 --config "$SAAS_EVAL_SITE" \
  --task-ids "$SAAS_EVAL_TASK_IDS" --split benchmark --num-repeats 1 \
  --concurrency 1 --output "$SAAS_EVAL_RUN/rollouts.jsonl" \
  +require_complete=true ++saas_bench_max_steps=10
```

Use a fresh output directory and exactly ten comma-separated task IDs. The default evaluation profile uses 65536 context and 4096 output tokens, with Browser-Use owning evaluation compaction. The final bundled action list can cross the cumulative action cap at its step boundary.

Job 2594866 produced ten distinct, identity-verified results with finite unmasked grades and actor-step counts from four to nine. Evaluation verifies live app state before cleanup. Zero and partial grades count as successful scoring, not task completion. Coverage was complete; some detailed native-profile agent/token health checks were unobserved.

## Successful 16-node async GRPO reference

Use the paired NeMo-RL `tools/saasbench/nano_async_16n4g.yaml` and site fragment `nano_async_16n4g_gym.yaml`. They reproduce the successful controls with deployment paths expressed as environment bindings. The four-node recipe remains an experimental option; it is not the working reference.

The reference uses eight learner nodes (16 language ranks and 16 image ranks) plus eight rollout nodes (eight TP4 vLLM replicas), four GPUs per node. Language TP/PP/CP are one, DP/EP are 16, and image DP is 16. Training is full-parameter BF16 Adam with FP32 master parameters, gradients and moments, no optimizer CPU offload, singleton sequence packing and fused loss. Keep BF16 head output (`model_overrides.logit_dtype: null`), logits storage reuse, 256-token logprob chunks, four-layer residual recomputation and matched `spcx` NCCL plugins.

Each update uses four prompts × four rollouts, global batch 16 and microbatch one. Eight browser slots serve the episodes. The action cap is ten; the framework's single rollout turn contains the entire browser episode. Scheduling is `ready_first`, staleness two, lookahead one and four inflight prompt groups. Use the exact buffer and streaming thresholds from the paired resolved recipe.

Browser-Use compaction, OpenCode auto-compaction/pruning, parser regeneration and actor SDK retries are disabled in this successful training profile. Launcher calls are excluded from learner samples. Training scores saved actor evidence using the frozen-rubric judge after app cleanup. Evaluation uses its own sampling and compaction profile. Later compaction and partial-group experiments are not part of this qualification.

Use supervised host episode workers with stdin isolation, sanitized PMI/PMIx state, heartbeat and cancellation cleanup. Stage Python environments and harness sources locally; keep disposable browser and compiler caches local. Preserve captured response identities, private judge separation and per-rollout reward/mask evidence.

For the reference's four-hour allocation, the actual Slurm job carried:

```bash
#SBATCH --comment='{"OccupiedIdleGPUsJobReaper":{"exemptIdleTimeMins":"240","reason":"other","description":"SaaSBench computer-use RL, slow browser and app boot"}}'
```

Verify the stored comment and match the exemption to any changed walltime. No idle cancellation occurred. This verifies configuration, not independent acknowledgment by the site reaper. Custom GPU-idle guards were off; the Lustre metadata guard remained enabled.

## Checkpoint evidence and limits

Job 2606231 completed with Slurm `COMPLETED/0:0` in 1h25m26s. Both optimizer updates had finite losses and gradient norms with `skipped_step=0`; the controller ended at trainer version two. The committed step-two checkpoint contained 32 distributed shard files totaling 1,162,016,507,313 bytes. Model, Adam and data-plane metadata plus referenced shard bounds were verified. The owner subsequently requested deletion of smoke checkpoints; the verification record is historical, and this PR distributes no saved weights.

The save used synchronous checkpointing, constant-structure planning and the paired bounded-memory Megatron/PyTorch writer patches in the private trainer environments. The two config flags alone are insufficient to reproduce the save. Resume and tensor-content exhaustiveness were not tested. Longer episodes, larger allocations, compaction, failed-group recovery and long training require their own qualification.
