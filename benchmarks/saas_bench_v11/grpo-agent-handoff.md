# Agent handoff: sync and async SaaS GRPO on another cluster

OpenCode + browser-use MCP agent 2.0.0 update: use Browser-Use 0.13.8 and fresh prepared bundles/rows
with identity `opencode-browser-use-mcp-2.0.0`. Verified pilot38 releases bearing
1.0.1 can be migrated by `prepare_pilot` into a new destination; source task and
rubric bytes remain unchanged and the migration is recorded. The existing legacy
and experimental GRPO budgets remain explicit; first-response capture, framework
sampling and no history rewriting remain mandatory. Model-caused incomplete
rollouts can reach judging; judge/capture failures remain masked. See the
[OpenCode + browser-use MCP agent 2.0.0 contract](README.md#agent-version-2) before using historical recipes.


Set up the **OpenCode + browser-use MCP agent** for GRPO rollouts with the
frozen-rubric LLM judge, using flat Gym JSONL and Slurm/Enroot. Dataset transfer
and preparation are described separately in the
[pilot38 dataset handoff](grpo-dataset-handoff.md). This document is an execution
handoff for the receiving agent; site account, network, GPU and container
bindings must be established on that cluster before submitting a training job.

AGA deployment paths and current wrapper-v2 evaluation/training bindings: [AGA ARM64 site handoff](aga-arm64.md).

## Sources and evidence boundary

| Component | Source/pin |
|---|---|
| Gym integration |[NVIDIA-NeMo/Gym PR6940](https://github.com/NVIDIA-NeMo/Gym/pull/6940), branch `feat/saas-v11-opencode-browser-use-mcp` |
| Initial integration commit |`0e3d89b4eb63f98e5574103f9e3971d69c25dd05`; fetch the PR head for this handoff and `prepare_pilot.py` |
| Training implementation |`https://gitlab-master.nvidia.com/dl/nemo/rl.git`, branch `nt4-posttraining`, exact revision `1c53d377725981b969e6fbd0da24eba4d92bd261` |
| SaaS v1.1 task/app revision |`bc95ed489aa4fc5bc74b0a227568ccd2d1a39756` |
| Application image revision |`7dd94efc5325b8d11a49b5576eaa8abee1fa4aaf`;31 SQSH images /23 apps, hashes shipped by Gym |
| Small training dataset |`s3://saas_bench_assets/assets/grpo/saas_v11_pilot38/20261130-v1/` |

The source cluster qualified1202 agent/config/public-API tests,106 evaluation
row preparation,38 training task-source bindings, both official-branch training
schemas, and23 app startup/health/cleanup checks.15 of16 pilot apps completed
authentication bootstrap; Watcharr retains its existing skip. These CPU checks
are not exact-package policy or optimizer qualification.

Historical successful jobs were sync3007878 on8 nodes (2 updates /16 rollouts)
and async3007879 on16 nodes (3 updates /24 rollouts). They used an older app
environment and262144/2048 actor budget. Do not present them as successful runs
of the current v1.1 experimental profile. All updated smoke checkpoints were
deleted at the user's request; they are not model-transfer inputs.

No NeMo-RL tracked source change is required. A separate, previously qualified
Megatron Bridge vision-device correction was required by those earlier smokes;
its exact overlay and hashes are included under the dataset archive's
`deployment/bridge/`. Treat it as a dependency overlay, not a Gym reward change.

## 1. Inventory the destination before allocating GPUs

Create fresh shared directories for source, immutable input data, run artifacts
and caches. They must be visible at the same paths on all training and rollout
nodes. Keep caches and outputs outside user homes; do not write `/root` or
`/home/pritamb`. Retain read-only home guards inside containers.

Obtain the destination's real Slurm account, GPU partition/QoS/time limit,
GPU count/type/memory per node, network interface and container plugin support.
The source used account `nemotron_n4_omni`, partition `batch`, QoS `normal`,4h;
those are references, not portable defaults. Do not copy SVG-specific node
exclusions or assume a destination has the same `/raid/enroot` policy.

```bash
export WORK=/YOUR_SHARED_STORAGE/saas-grpo
export NEMO_GYM_ROOT="$WORK/source/Gym"
export NEMO_RL_ROOT="$WORK/source/nemo-rl"
mkdir -p "$WORK/source" "$WORK/data" "$WORK/runs" "$WORK/cache"
git clone https://github.com/NVIDIA-NeMo/Gym.git "$NEMO_GYM_ROOT"
git -C "$NEMO_GYM_ROOT" fetch origin pull/6940/head
git -C "$NEMO_GYM_ROOT" checkout --detach FETCH_HEAD
git -C "$NEMO_GYM_ROOT" rev-parse HEAD
# Configure GitLab authentication privately; never put tokens in clone URLs.
git clone --branch nt4-posttraining \
  https://gitlab-master.nvidia.com/dl/nemo/rl.git "$NEMO_RL_ROOT"
git -C "$NEMO_RL_ROOT" checkout --detach 1c53d377725981b969e6fbd0da24eba4d92bd261
```

Use that branch's pinned dependencies and the training image compatible with
its Core/Bridge source. The SVG reference image was
`nemo-rl-nt4-85373838-x86-78071842.sqsh`, SHA256
`221150d919528315c39326f28f7e6b2dd0bf0e4f3a28c39262b2741ccf194515`,
with Core `6bc87be8842a00045a057485fc26528fc4e173f3` and recorded Bridge base
`73fb878dddf9c70c6bec1e2d4fec8009edacc895`. This image is a separate deployment
input, not part of the500KB dataset transfer. A different image/GPU architecture
needs fresh dependency, kernel and inference qualification.

Install the current Gym checkout into the actual Gym/Ray environment used by
NeMo-RL. Do not rely on an older editable install or cached actor virtualenv.
Verify `__file__` for `nemo_gym`, `responses_api_agents.saas_bench_agent.v11_app`
and `responses_api_models.vllm_model.saas_v11` on every admitted node. Use
`NRL_FORCE_REBUILD_VENVS=true` / disable `skip_venv_if_present` during initial
qualification when required by that deployment; avoid blanket package upgrades
in the trainer environment to repair one missing Gym dependency.

## 2. Supply model, app/browser assets and judge access

Supply matching HF serving weights and native Megatron Bridge training weights:

```bash
export SAAS_GRPO_MODEL=/YOUR_SHARED_STORAGE/checkpoints/step291-hf
export SAAS_GRPO_NATIVE_CHECKPOINT=/YOUR_SHARED_STORAGE/checkpoints/corresponding-native
export SAAS_BENCH_WORKER_PYTHON=/YOUR_RUNTIME/browser-use-worker/bin/python
export SAAS_BENCH_OPENCODE=/YOUR_RUNTIME/opencode-1.17.11/opencode
export SAAS_BENCH_APP_IMAGES=/YOUR_SHARED_STORAGE/saas-v11/images
export SAAS_V11_RAW_IMAGES=/YOUR_SHARED_STORAGE/saas-v11/docker-images
export SAAS_V11_RELEASE_DATA=/YOUR_SHARED_STORAGE/saas-v11/release-data
export SAAS_BENCH_ENROOT_HELPERS=/YOUR_RUNTIME/enroot
export SAAS_BENCH_ENROOT_PLATFORM_ROOT=/YOUR_NODE_LOCAL/ENROOT_ROOT
export SAAS_BENCH_CHROMIUM=/YOUR_RUNTIME/chromium-launcher
export SAAS_BENCH_BROWSER_LIBS=/YOUR_RUNTIME/browser-libs
export PLAYWRIGHT_BROWSERS_PATH=/YOUR_RUNTIME/playwright-browsers
```

The requested historical HF input was SFT without Run E, final step291,
`saas_super_ga_browser_mixed_no_rune_gb16_step291_hf_20261121T214630Z`.
Do not select a similarly named updated GRPO smoke checkpoint. Verify all HF
index/shard files and the native checkpoint identity before GPU allocation.

Use a separate browser worker environment. Observed source worker versions:
Python3.13.14, Browser-Use0.13.7, MCP1.26.0, Playwright1.65.2,
Pydantic2.12.5 and OpenAI2.16.0; OpenCode CLI1.17.11. The older image-builder
requirements pin Playwright1.62.0 and are not an assertion of the observed
worker lock. Browser binaries and their libraries must match on the destination;
rebuild/requalify rather than copying absolute-shebang virtualenvs blindly.

Enroot needs working user/network/PID namespaces, socat, slirp4netns, static
BusyBox and the UID shim compiler. In a Pyxis driver container, bind the host
Enroot executable/support/config files read-only and retain the full host
`/proc` view; a container-only Enroot CLI was an earlier failure. The matching
31-image map and official v1.1 data must pass Gym preparation hashes. The old
`assets/enroot_images/` bucket prefix is not, by itself, proof of this version.

Download/prepare the pilot using the dataset handoff. Each run gets a fresh
runtime bundle and `data/pilot.env`. The parent judge needs network access to
its configured Gemini Argon endpoint and its own privately supplied credential.
Set `SAAS_GRPO_JUDGE_SECRET_FILE` to a read-only destination secret file when
needed. Do not place credential values in YAML, Slurm command strings, archives
or logs. Astra is the historical rubric designer; the trained rollout policy
is the supplied SFT model, and Gemini is the reward judge.

## 3. Admit the Bridge dependency and caches

Read `deployment/bridge/dependency.json` from the pilot archive. The target is
`src/megatron/bridge/models/nemotron_omni/modeling_nemotron_omni.py` in the actual
Bridge dependency used by the trainer. Its qualified source SHA values are:

- Before correction: `9166ca959e2745cc752c7d63f00b4494390c4179d4f035c91568ebe24b9fef08`.
- After correction: `fb879077230fad8318d1b1bde20f62f41eb4d619f9e38fcfff52d263e592b2fc`.

If already at the after hash, preserve it. If at the before hash, install the
supplied after file in a **fresh owned Bridge tree/container overlay** and
verify the resulting hash. Any other hash needs explicit dependency review;
do not overwrite an unknown version or a shared running installation. The fix
keeps image-size metadata on the host while allocating attention `cu_seqlens`
on the image device. A tiny real RADIO forward/backward device check should
precede a multi-node run; source GPU3003454 reproduced the original crash and
qualified the correction, without loading a model checkpoint.

Mount a project-backed cache at a short container alias such as `/gc`. Evaluate
node-specific paths **inside each node's entrypoint**, not once on the batch
head and then shared accidentally by every node. Keep Ray's Unix socket paths
short. The source startup failures included shared SQLite/cache contention,
stale HF dynamic-module paths, missing container executables and cold JIT work.

Before Python imports, relocate XDG cache/config/data/state, TMPDIR, HF cache and
modules, UV/Pip, Torch/Torch extensions/Inductor, Triton, CUDA, FlashInfer workspace
and cubins, VLLM cache/config/assets, DeepGEMM, TileLang, TVM-FFI, Numba,
Matplotlib, browser/MCP, npm/bun and Ray temporary/log state into the approved
cache/run roots. In particular set **XDG_CONFIG_HOME and MPLCONFIGDIR** before
driver imports. Retain source identity when reusing HF modules; seed them once
before parallel imports. Reuse compiled caches only when image/source/GPU hashes
match; do not share a mutable compilation database across worker processes.

## 4. Resolve and check both configurations on CPU

The supplied configs are:

| Setting | Sync | Async |
|---|---:|---:|
| File |`benchmarks/saas_bench_v11/grpo/sync.yaml`|`benchmarks/saas_bench_v11/grpo/async.yaml`|
| Allocated nodes × GPUs |8 ×8|16 ×8|
| Training / rollout nodes |4 /4|8 /8|
| Prompts × generations per step |4 ×2|4 ×2|
| Global / micro batch |8 /1|8 /1|
| Smoke optimizer steps |2|3|
| Sampler |`in_order`|`ready_first`|
| Lookahead / staleness |0 lookahead|maximum1 policy version stale|
| Inflight prompts / buffered units |4 /4|8 /8|

Both templates default to experimental actor context131072/output32768,
reasoning on, temperature1/top-p1, six actor steps, LR1e-6, no reference KL,
raw serving log probabilities and returned-history forest capture. The launcher
remains65536/16384 with reasoning off. **Compaction, pruning, history trimming,
context recovery and actor SDK retries stay off for GRPO.** No NeMo-RL source
patch or full-batch guard removal is part of this setup.

Set a fresh `SAAS_GRPO_RUN`, `SAAS_BENCH_RUN_ROOT`, `SAAS_BENCH_CACHE_ROOT` and
`SAAS_GRPO_CAPTURE_ROOT` for each mode. Source its generated `data/pilot.env`.
The dataset helper supplies routing and absolute local rubric/judge paths.
Set `SAAS_BENCH_V11_DATASET=$SAAS_GRPO_DATASET` for the base preset reference;
the GRPO dataset declaration replaces evaluation rows. If the framework owns
the inference endpoint, provide a temporary loopback value for
`SAAS_BENCH_POLICY_BASE_URL` only during offline config validation, then let the
framework populate its actual policy endpoint. Do not route policy calls around
Gym capture to a fixed external endpoint.

Run the official `load_config`, `MasterConfig` and
`validate_single_controller_config` against **both** configs in the actual
trainer image. Then resolve each `env.nemo_gym` block with Gym's actual config
loader and validate `SaasV11Config`. Check the resolved source paths, dataset
routes, checkpoint, image map, token budgets,8/16 node allocation and4/8 rollout
node split. Trainer-only Python previously lacked the Gym optional dependencies;
use the intended Gym environment/pinned site-packages, not a package upgrade as
a substitute for choosing the right interpreter. Freeze resolved YAML, source
SHAs, image/dependency receipts and dataset-manifest SHA before submission.

For legacy GRPO, choose `saas_v11_grpo.yaml` and change all corresponding budgets
together: policy total context65536, generation cap16384 and Gym
`policy_max_input_tokens=65536`. Do not change only the actor config. Keep the
current experimental defaults for reproducing this handoff's proposed runs.

## 5. Qualify the destination, then submit through Slurm

Before the full allocation: validate app startup/login/cleanup on CPU, run a
bounded actual agent episode, verify Gemini connectivity/retries and typed
masking, and exercise the vision device path. A blank model answer or an
unavailable judge is not successful qualification. Keep the expensive model
staging/cache warmup outside a stalled128-GPU allocation where possible.

Use the official branch's **root `ray.sub`** launcher. Prepare a destination-owned
operations directory with a node-admission script and driver; retain the site's
phase-aware GPU idle/progress guard. Do not edit the pinned NeMo-RL source.
Set `SAAS_GRPO_TRAINER_PYTHON` to the actual trainer interpreter (the source
image used `/opt/nemo_rl_venv/bin/python`). The driver runs inside that admitted
trainer container:

```bash
set -euo pipefail
set +x
cd "$NEMO_RL_ROOT"
"${SAAS_GRPO_TRAINER_PYTHON:?Set the actual trainer interpreter}" examples/run_grpo_single_controller.py \
  --config "$NEMO_GYM_ROOT/benchmarks/saas_bench_v11/grpo/sync.yaml"
# For async, choose grpo/async.yaml and allocate16 nodes.
```

The node-admission script configures per-node caches and proves actual code,
checkpoint, native dependencies, browser/OpenCode, app networking and model
endpoint readiness on **every** node before fanout. Inside the Slurm allocation
bind the same current Gym checkout at both its destination path and the
trainer image's expected `3rdparty/Gym-workspace/Gym` location when its editable
install requires it. Include project workspace, read-only dataset/model inputs,
node-local Enroot storage and short cache aliases. Bind both container homes
read-only and use `--no-container-mount-home` where the site supports it.

After setting the real destination bindings, the submission pattern is:

```bash
export CONTAINER=/YOUR_SHARED_STORAGE/images/qualified-nemo-rl.sqsh
export MOUNTS="YOUR_REVIEWED_CONTAINER_MOUNTS"
export CONTAINER_WORKDIR="$NEMO_RL_ROOT" SUBMIT_DIR="$NEMO_RL_ROOT"
export BASE_LOG_DIR="$SAAS_GRPO_RUN/logs"
export GPUS_PER_NODE=8 DEDICATED_RAY_HEAD=0 RAY_SUB_DEBUG_ENV=0
export SETUP_COMMAND="bash $SAAS_GRPO_RUN/operations/node-admission.sh"
export COMMAND="bash $SAAS_GRPO_RUN/operations/driver.sh"
# Set approved cache variables before invoking the launcher itself.
sbatch --account="$GPU_ACCOUNT" --partition="$GPU_PARTITION" --qos="$GPU_QOS" \
  --nodes=8 --ntasks-per-node=1 --gpus-per-node=8 --exclusive \
  --time=04:00:00 --no-requeue \
  --output="$SAAS_GRPO_RUN/slurm-%j.log" "$NEMO_RL_ROOT/ray.sub"
```

These commands show the binding contract, not a prequalified destination Slurm
file. Resolve actual mounts, interface names, permissions and source paths on
that cluster first. Use16 nodes for the async config and distinct artifact/cache
roots. Do not submit both modes to one run directory or reuse an old output as
if it were a fresh qualification.

## 6. Monitor, accept, and hand back evidence

Observe model loading, real inner Browser-Use policy calls and screenshots,
judge requests, admitted train groups, finite loss/gradients, optimizer updates
and policy refits. Sync requires2 completed updates; async requires3 with policy
age within its configured bound. Save per-rollout reward and batch means, judge
attempt/failure counts, mask counts/reasons and exact consumed capture IDs.

Require actor serving IDs/content/tool IDs to match the inner HTTP witnesses
and learner-admitted history. Launcher calls must not become policy training
samples. Keep prompt/image/reasoning/token/logprob records from the actual model
request; do not synthesize an uncompacted prompt or retokenize old text.

Legitimate zero/fractional judge scores remain unmasked. Missing evidence,
provider failure, malformed judgment and missing/cross-rollout capture remain
masked. Keep the full-batch admission guard: fix login, provider or capture
failures instead of training on an undersized accidental batch. On a setup or
progress failure, stop the allocation, retain artifacts, repair a fresh source/
config/run package, recheck CPU gates and resubmit once. Do not blind-requeue
failed jobs or leave half the allocation idle for a long stalled rollout phase.

Return the destination source/config/data/dependency pins, Slurm IDs/states,
node/GPU split, model identity, resolved token/sampling settings, capture
admission evidence, reward/masking/judge statistics, update/refit evidence and
cleanup receipts. A successful schema check, dataset upload or app login alone
must not be reported as a successful GRPO training run.
