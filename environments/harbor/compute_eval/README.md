# ComputeEval on the Harbor task shape

[ComputeEval](https://github.com/NVIDIA/compute-eval) CUDA problems run as Harbor task folders through the generic
`harbor` environment server, with no ComputeEval resources server. Any sandboxed harness can solve them.

| | Source | Pin | License |
|---|---|---|---|
| Problems | [nvidia/compute-eval](https://huggingface.co/datasets/nvidia/compute-eval) on Hugging Face, release 2026-2 | Dataset revision `aa0a36ec78820e7d1574b7ec8a21551f39ee5753` (`DATASET_REVISION` in `benchmarks/compute_eval/prepare.py`) | NVIDIA Evaluation Dataset License Agreement, for evaluation only |
| Exporter and grader | [nvidia-compute-eval](https://github.com/NVIDIA/compute-eval) | 2026.3 (`benchmarks/compute_eval/pyproject.toml` and `uv.lock`) | Apache-2.0 |
| Grader image | Built from the same repository (see "The grader image") | Tag `2026.3` | Apache-2.0 |

Release 2026-2 holds 591 problems. 522 of them run on an H100 pool, and 572 on a GPU with compute capability 12.1
that is not a datacenter GPU (see "Prepare"). The problems are downloaded when the tasks are exported and are not
part of this repository.

compute-eval owns the task shape. Its exporter (`compute_eval.harbor.export`) writes one single-step, self-grading
task per problem:

| File | What it holds |
|---|---|
| `task.toml` | Agent and verifier resources, `gpus = 1`, a separate verifier, `/workspace` collected as an artifact |
| `instruction.md` | The problem prompt and its build command |
| `environment/` | Context files; the server uploads them to `/workspace` |
| `tests/test.sh` | Runs `verify.py` (added by `prepare.py`) |
| `tests/verify.py` | Checks for a usable GPU, runs `grade.sh`, and exits 75 when it could not grade (see below) |
| `tests/grade.sh` | compute-eval's own `test.sh`: unpacks and runs its grader |
| `tests/grader.tar.gz` | The grader's code (the compute-eval package that wrote the task) |
| `tests/problem.json` | The whole problem, hidden tests and baseline included; the grader deletes it before it runs any submitted code |
| `solution/solve.sh` | Writes the baseline solution (the oracle of `gym dataset validate`) |

Grading runs in a separate GPU sandbox of the same image that receives only `/workspace`, so changes the agent
made elsewhere (toolchain, `PATH`, background processes) cannot reach the grade. The grader is compute-eval's own
evaluator: it drops edits to hidden test paths, adds the hidden tests, checks required source references, then runs
the problem's build and test commands with the problem's timeout, and writes `reward.json` and
`graded_solution.json` to `/logs/verifier`.

One limit: the submitted code runs as the grader's own user. `verify.py` drops any reward left behind when the grader
does not finish, so killing the grader scores 0. Code written to attack the whole verifier sandbox could still fake a
result, so read the solutions behind a surprising score.

### Reward and speedup

`reward` is 1.0 for a pass, else 0.0. `reward.json` also carries compute-eval's own `passed` and `skipped` and, for
a problem with a benchmark command, `solution_time`, `baseline_time` (milliseconds) and `speedup`: the grader times
the solution and then the baseline in the same sandbox with compute-eval's CUPTI profiler. Gym keeps these numbers
per task under `verifier_rewards` in `rollouts.jsonl` and does not aggregate them; average `speedup` over the passing
tasks yourself.

In release 2026-2, the default, timing never changes the reward, and `prepare.py --no-timing` exports pass-or-fail
tasks, which grade faster. Release 2026-3 is different: see "Release 2026-3" below.

### When grading is not possible

compute-eval's grader writes a reward for every outcome. Alone, it would score 0, like a wrong answer, when the
verifier sandbox has no usable GPU, and when it skips a problem the sandbox cannot run (GPU or CUDA Toolkit too
old). `tests/verify.py` turns both into exit code 75 with no reward file, which the `harbor` environment server
masks as `harbor:verifier_unavailable` instead of scoring:

- before grading, if `nvidia-smi -L` lists no GPU, or the CUDA driver finds no device or does not answer in 20 s;
- after grading, if the grader reports `skipped`. `graded_solution.json` stays in `/logs/verifier` with the reason.

A pass and a fail are unchanged. If the grader crashes, any reward file is removed and Gym scores the rollout 0.

## Prepare

Install Gym from the root of a checkout first (`uv` 0.13.4 or newer). The `sandbox` extra is for OpenSandbox; a local
Docker run does not need it:

```sh
uv venv --python 3.13.14 && source .venv/bin/activate
uv sync --extra dev --extra sandbox
```

The task folders are not committed. Export them into this folder with `benchmarks/compute_eval/prepare.py`, which
runs compute-eval's exporter at the version pinned in `benchmarks/compute_eval/pyproject.toml`:

```sh
uv run --project benchmarks/compute_eval python benchmarks/compute_eval/prepare.py \
  --image <grader image> [--task-id CUDA/0 ...] [--gpu-compute-capability 9.0 --datacenter-gpu]
```

`gym eval prepare` runs the same export, for a launcher that starts from a clean Gym checkout. It takes the same
settings as `prepare_script_args`, and writes `benchmarks/compute_eval/data/tasks.jsonl`, which lists the exported
task folders:

```sh
gym eval prepare --config benchmarks/compute_eval/prepare.yaml \
  ++prepare_script_args.image=<grader image> \
  ++prepare_script_args.gpu_compute_capability=9.0 ++prepare_script_args.datacenter_gpu=true
```

With `++use_cached_prepared_benchmarks=true` it exports again only when a listed task folder is missing. It does not
notice changed settings: leave the option out after you change the image, the release or the selection.

### The grader image

The image is the one the agent works in and the grader runs in. compute-eval publishes no such image, so build
it from the compute-eval release pinned in `benchmarks/compute_eval/pyproject.toml`, and push it to a registry your
sandboxes can pull from:

```sh
git clone --branch 2026.3 --depth 1 https://github.com/NVIDIA/compute-eval.git && cd compute-eval
docker build -f docker/Dockerfile.eval --target grader -t <registry>/compute-eval-grader:13.1.0-2026.3 .
docker push <registry>/compute-eval-grader:13.1.0-2026.3
```

Pass the pushed image to `--image` by digest (`<registry>/compute-eval-grader@sha256:...`), so every task names the
same bytes. Build it for the architecture of the sandbox hosts. A local Docker run needs no push: pass the local tag.

`--gpu-compute-capability` and `--datacenter-gpu` describe the GPUs of the target pool (9.0 and datacenter for
H100). Problems compute-eval would skip there are left out: 522 of the 591 problems remain for H100. Leave both out to export every problem.

`--release` picks the release, `2026-2` by default. `--release 2026-3` exports that release's default selection of
139 problems. `--all-groups` exports every problem of a release instead of its default selection.

### Release 2026-3

The runs and known failures in this README are for release 2026-2. Release 2026-3 has not been validated here, and it
differs in these ways:

- **Speed counts.** 114 of the 139 problems set a required speedup over the baseline, stated in the prompt. Reward is
  1.0 only if the solution passes the tests and reaches that speedup. `reward.json` then also has
  `performance_passed`; `passed` still means the tests alone.
- **Do not use `--no-timing`.** Without a time, those 114 problems always get reward 0.
- **The oracle does not pass.** `gym dataset validate` runs the baseline, which cannot beat itself by the required
  speedup, so those 114 problems get reward 0 there too. Check `passed` in `verifier_rewards` instead.
- **Newer GPUs.** 129 problems need compute capability 10.0, so only 10 remain for H100. `hpc/qsv-lattice-steps`
  also needs 72 GiB of GPU memory. `prepare.py` does not check memory, so on a smaller GPU that rollout is masked.
- **Longer runs.** The time limits of 9 problems add up to more than the `harbor` environment server's default episode
  limit of 21600 s (`default_episode_timeout_seconds`). Raise it, or a slow run of these is cut off.

## Run

On a workstation with an NVIDIA GPU, `docker_gpu.yaml` routes every task to a Docker block with GPU access:

```sh
gym dataset validate compute_eval --sandbox docker --config environments/harbor/compute_eval/docker_gpu.yaml
gym eval run compute_eval --agent mini_swe_agent/mini_swe_agent_sandboxed --sandbox docker \
  --config environments/harbor/compute_eval/docker_gpu.yaml \
  --model-type inference_provider ++default_host=172.17.0.1 \
  ++mini_swe_agent.responses_api_agents.mini_swe_agent.step_timeout=300
```

`gym dataset validate` runs every baseline solution through the separate verifier. A harness that calls the model
server from inside the sandbox needs `default_host` set to an address the container can reach, such as the
`docker0` bridge address.

`--benchmark compute_eval` runs the same tasks with `mini_swe_agent` and `step_timeout=300` already set
(`benchmarks/compute_eval/config.yaml`). It still needs the sandbox options. Export the tasks first (see "Prepare"),
then try one:

```sh
gym eval run --benchmark compute_eval --sandbox docker \
  --config environments/harbor/compute_eval/docker_gpu.yaml \
  --model-type inference_provider --model <model> ++default_host=172.17.0.1 \
  --only-tasks CUDA-0 --output results/<name>/rollouts.jsonl
```

Drop `--only-tasks` to run them all.

On an OpenSandbox GPU pool, `harbor_sandbox.yaml` routes every task to the `sandbox_gpu` block through the server's
`gpu_sandbox_provider`, the same mechanism Terminal Bench 4 uses for its GPU tasks:

```sh
gym eval run compute_eval --agent mini_swe_agent/mini_swe_agent_sandboxed --sandbox opensandbox \
  --config environments/harbor/compute_eval/harbor_sandbox.yaml --model-type openai_model \
  ++default_host=<address of this host that the pool can reach> \
  ++mini_swe_agent.responses_api_agents.mini_swe_agent.step_timeout=300 ...
```

`step_timeout` is the harness's limit on one command, in seconds. Its default of 30 follows Terminal Bench 4 and is
too short here: a cuDNN or CUTLASS build with `nvcc` runs longer, and the harness then stops it. Always raise it for
ComputeEval; 300 leaves room for the slowest builds. The task's own agent timeout (1800 s) still bounds the whole run.

The image must be in a registry the pool can pull from, pinned by digest, and built for the pool's architecture.

### Pool settings

`harbor_sandbox.yaml` holds only what any GPU pool needs. Two things depend on the pool; set them in `env.yaml`
under `sandbox`, and the `sandbox_gpu` block picks them up:

- **Resources.** Each sandbox must really get the 4 CPUs, 8 GiB memory and 20 GiB storage its `task.toml` asks
  for. A pool that gives every sandbox a small default request unless a label says otherwise needs that label: an
  `nvcc` build on a fraction of a CPU runs into the timeouts.
- **Shared mounts.** A pool that mounts shared storage into every sandbox should leave it out, for the agent and
  the grader. It would be a way for data to reach a sandbox that the egress policy does not control.

```yaml
sandbox:
  default_metadata:
    <your pool's resources label>: <value>
    <your pool's shared-mount label>: <value>
```

On a Slurm cluster, run Gym in a CPU job, not on a login node, and pass that node's address as `default_host`
(`hostname -I`). The repo needs `uv` 0.13.4 or newer.

### A full run on an H100 pool

The whole recipe for the 522 problems an H100 pool can grade, from a checkout of this repo:

```sh
# 1. Export the tasks (needs Hugging Face access).
uv run --project benchmarks/compute_eval python benchmarks/compute_eval/prepare.py \
  --image <registry>/compute-eval-grader@sha256:<digest> \
  --gpu-compute-capability 9.0 --datacenter-gpu

# 2. Check the pool with one baseline solution first.
gym dataset validate compute_eval --only-tasks CUDA-20 --sandbox opensandbox \
  --config environments/harbor/compute_eval/harbor_sandbox.yaml ++default_host=$(hostname -I | cut -d" " -f1)

# 3. Run all of it, in a Slurm CPU job.
gym eval run compute_eval --agent mini_swe_agent/mini_swe_agent_sandboxed --sandbox opensandbox \
  --config environments/harbor/compute_eval/harbor_sandbox.yaml --model-type inference_provider \
  ++default_host=$(hostname -I | cut -d" " -f1) ++policy_model_name=<model> \
  ++mini_swe_agent.responses_api_agents.mini_swe_agent.step_timeout=300 \
  --concurrency 8 --output results/<name>/rollouts.jsonl
```

The image is the grader image you built from compute-eval 2026.3, the version pinned in
`benchmarks/compute_eval/pyproject.toml` (see "The grader image"). The pool's endpoint and key come from
`OPENSANDBOX_DOMAIN` and `OPENSANDBOX_API_KEY`, the model's from `env.yaml`.

The score is the mean `reward` over the rows of `rollouts.jsonl` that are not masked (`mask_sample`). A masked row
could not be graded; it is not a 0. Check the `Rollout coverage` line at the end of the log: it should count all
522 tasks as measured.

### A full GPU pool

A shared pool often has no free GPU. `harbor_sandbox.yaml` therefore lets a sandbox wait up to an hour to become
ready (`sandbox_ready_timeout_s: 3600`) and retries a refused create up to 200 times (`create.retries`), so a task
queues for a GPU rather than being dropped. Keep `--concurrency` low on a busy pool: every task
holds two GPU sandboxes in turn, and more parallel tasks only wait on each other. A run on a full pool is slow, not
wrong. If tasks are still dropped, rerun just those with `gym dataset validate --only-tasks` or
`gym eval run --resume`.

### A run that resumes in a later job

`gym eval submit` installs Gym into a new folder for every job, and a follow-up job may land on another node. Gym
refuses to resume a run whose task folder path or sandbox network rule changed, so give it both in a form that
stays the same:

- Export the tasks into a fixed shared folder named `compute_eval` that is used for nothing else
  (`++prepare_script_args.dataset_dir=<shared>/compute_eval`, or `--dataset-dir`), and run that path instead of
  the entry name: `gym eval run <shared>/compute_eval ...`.
- Use `use_absolute_ip: true`, not `default_host`, and pass `harbor_sandbox_resumable.yaml` after
  `harbor_sandbox.yaml`. It names the `vllm_model` model server; see the file for another type.

### Network

The hidden tests and baseline solutions of `nvidia/compute-eval` are public on Hugging Face, so an agent with
open internet can look them up. `harbor_sandbox.yaml` therefore gives every sandbox a deny-by-default OpenSandbox
egress policy. Only the model server's host stays reachable: `default_host` when set, else the address
`use_absolute_ip` finds. `mini_swe_agent` needs nothing else, because
the agent server uploads its runtime to the sandbox. A harness that installs itself inside the sandbox needs its
hosts added to the policy; every added host is a way out, so keep the list short. Shared storage the pool mounts
into a sandbox is outside this policy; leave it out (see "Pool settings").
The rule allows every port on that host, so run nothing else there that a sandbox must not reach.
Always run with the policy: a score from a run with open internet is not comparable.

The rule lives in the deployment config, not in `task.toml`, because the task loader refuses a network restriction
on the agent's phase. compute-eval's exporter writes `network_mode = "no-network"` by default; `prepare.py` leaves
it out for that reason. `docker_gpu.yaml` has no such policy: local Docker sandboxes keep the host's network.

## Known failures

`gym dataset validate compute_eval` ran every baseline solution of release 2026-2 with the compute-eval 2026.3
grader image, on a workstation GPU with compute capability 12.1 (arm64, not a datacenter GPU). Of the 572 exported
tasks, 569 passed in one full run and 570 in a second; none was masked. `cudnn-25` and `cudnn-109` failed both times,
`cutile-5` only once. Each is an upstream problem or a hardware limit, not a fault of the export:

| Task | What happens | Where |
|---|---|---|
| `cudnn-25` | The baseline's test program ends with a segmentation fault, every time. | Seen on arm64. |
| `cudnn-109` | cuDNN refuses the baseline: its attention path needs a datacenter GPU. `--gpu-compute-capability` does not leave the problem out for a GPU that is not one. | A GPU that is not a datacenter GPU. |
| `cutile-5` | One value of the numerical stability test lands just outside the tolerance. With four tasks grading at a time it failed in one full run and passed in the other; alone it passed three times. | Seen once, under load. Needs compute capability 10.0, so it is not in the H100 set. |

Leave them out of an oracle run on such a machine:

```sh
gym dataset validate compute_eval --sandbox docker --config environments/harbor/compute_eval/docker_gpu.yaml \
  --exclude-tasks cudnn-25,cudnn-109,cutile-5
```

On an H100 pool `cudnn-109` has the datacenter GPU it needs and `cutile-5` is not exported.

## Coverage and limits

- The exported tasks need `gpus = 1` for the agent and the verifier. They name no GPU type; `[metadata]` records
  the compute capability a problem needs.
- compute-eval reports a problem the host cannot run (CUDA Toolkit too old, GPU too old) as skipped. Such a
  rollout is masked, not scored (see above). Still leave those problems out with `--gpu-compute-capability`, so a
  pool does not spend GPU time on problems it can never grade.
- The grader runs no Compute Sanitizer pass.
