# Wrapper harness v2: evaluation and async qualification

Use the SaaS Bench v1.1 evaluation and captured-GRPO entrypoints together with the NeMo-RL `nt4-posttraining` integration. This procedure retains the task descriptions, task verifiers and frozen training rubrics. A bounded smoke result is not a benchmark score.

## Sources and dependencies

This branch incorporates Gym PR #7257 at `25e48058628ac6fc2c55e7008f0fe890fe929635`. The paired NeMo-RL branch incorporates MR !924 at `cb2d73c12564a9394d4392dee94439133b5ebc7c` plus the four-node recipe changes. Freeze both final Git SHAs, the trainer image digest, dependency-overlay hashes and the resolved configurations in the run manifest before allocating GPUs. Existing handoffs describe earlier integration revisions and hardware layouts; their historical results do not qualify this pair of branches.

Install the worker requirements in `responses_api_agents/saas_bench_agent/runtime-image/requirements-worker-v11.txt`: Browser-Use **0.13.8**, MCP 1.26.0 and Playwright 1.65.2. Use OpenCode 1.17.11 and the matching browser binaries. Pin the supplied ARM trainer and Megatron Bridge/Core dependencies separately; an x86 image cannot run on ARM.

Set `NEMO_GYM_EXTRA_ROOTS` to the exact Gym checkout in the driver, component servers and episode workers. `PYTHONPATH` alone can leave an older editable component install ahead of the intended checkout. Record the imported `__file__` paths before rollout admission.

## Ten-sample evaluation smoke

Prepare the pinned evaluation rows with `benchmarks.saas_bench_v11.prepare` as described in the benchmark README. Select ten official task IDs, retain their original verifiers and record the selection. Supply the normal site paths, policy endpoint and verifier judge access outside Git.

```bash
export NEMO_GYM_EXTRA_ROOTS="$NEMO_GYM_ROOT"
cd "$NEMO_GYM_ROOT"
gym eval run --benchmark saas_bench_v11 --config "$SAAS_EVAL_SITE" \
  --task-ids "$SAAS_EVAL_TASK_IDS" --split benchmark --num-repeats 1 \
  --concurrency 1 --output "$SAAS_EVAL_RUN/rollouts.jsonl" \
  +require_complete=true ++saas_bench_max_steps=10
```

`SAAS_EVAL_TASK_IDS` is the CLI's comma-separated selection; the saved selection must contain exactly ten tasks. Use a fresh output directory. The default evaluation profile has 65536 context and 4096 output tokens. Browser-Use owns evaluation compaction. The cap applies to model steps and cumulative action accounting; a bundled final action list can cross the action count at the step boundary.

Acceptance requires ten distinct saved results, wrapper identity `opencode-browser-use-mcp-2.0.0` (worker result `wrapper-2.0.0`), traceable verification before app cleanup, finite rewards and no masked infrastructure/judge outcomes. A valid zero or partial grade passes harness qualification. Inspect the saved Gym coverage and health artifacts; do not infer success solely from the scheduler exit code.

## Four-node full-parameter async GRPO smoke

Use the paired NeMo-RL `tools/saasbench/prepare_nano_smoke.py --mode async --async-nodes 4 --save-checkpoint` with a resolved baseline and matching HF/native Nano checkpoints. The four-node candidate uses two learner hosts and two rollout hosts, four GPUs per host. Learner language and image modules each use four ranks; CP1 and EP4 keep one image rank per language data-parallel rank. Adam retains full-parameter training with 70% optimizer CPU offload. This smaller topology needs fresh GPU qualification; the teammate's successful eight-node job does not establish its feasibility.

For the requested smoke, resolve two prompts × four generations, global batch eight, two optimizer updates, ten actor steps, `ready_first` with staleness two, two inflight prompt groups, six buffer slots and two complete groups per learner batch. Four buffer slots fail the controller's capacity check for this sampler/staleness combination. Keep matching serving/learner context and output caps, returned-history token capture and importance correction. GRPO disables compaction, history rewriting, actor SDK retries and parser regeneration. Launcher calls are excluded from learner samples.

Retain stdin isolation and remove inherited PMI/PMIx state from episode workers. Keep browser/compilation caches node-local, use the same NCCL network plugin on learner and rollout roles, and start the host episode service with its heartbeat/cleanup supervision. Private app images, checkpoints, rubrics and judge credentials are deployment inputs.

Put the idle-reaper exemption on the actual Slurm allocation. For a four-hour allocation:

```bash
#SBATCH --comment='{"OccupiedIdleGPUsJobReaper":{"exemptIdleTimeMins":"240","reason":"other","description":"SaaSBench computer-use RL, slow browser and app boot"}}'
```

Local custom GPU-idle guards are disabled for this qualification. Confirm the stored Slurm comment before training. This requests the site exemption; it is not an acknowledgement from the reaper.

Acceptance requires two actual optimizer updates with finite loss/gradients, neither skipped, followed by two successful policy refits. Preserve actor capture identities, per-rollout rewards/masks, learner token counts, policy versions and cleanup evidence. The bounded smoke enables final checkpoint saving at step two, including optimizer and data-plane state. Use the paired memory-bounded synchronous Megatron/PyTorch checkpoint writers in job-private dependencies. Verify a committed final checkpoint, controller version two and complete policy/optimizer shards before claiming a successful save. A successful save alone does not qualify resume or continuous training.

## Validation record

GPU validation of these combined branches is pending. Record fresh Slurm IDs, source pins and acceptance receipts here after the requested evaluation and async runs finish. Earlier teammate evidence: async job 2586718 completed two updates on eight nodes using step 10478; it used different placement and checkpoint bindings from this four-node candidate.
