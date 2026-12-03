# Description

Competitive coding resources server. It grades C++ submissions (and text answers for SIMULATION problems) against
each problem's tests. Every submission compiles and runs in a sandbox with no network, from a Gym
[sandbox provider](https://docs.nvidia.com/nemo/gym/main/infrastructure/sandbox): in the shipped pairing, the
verifier sandbox that the Environment Server starts for the episode and lends to `/verify`; when nothing is lent,
such as during `gym eval reverify`, a fresh sandbox of the server's own. Nothing the model wrote runs on the server's
host, and there is no fallback that would.

## Training config

Define server-specific runtime knobs on the resources server config, then read
them from `self.config` in `app.py`. For this server the relevant config path is:

`env.nemo_gym.competitive_coding_challenges_resources_server.resources_servers.competitive_coding_challenges`

Example override from NeMo RL:

```bash
uv run python examples/nemo_gym/run_grpo_nemo_gym.py --config path/to/grpo.yaml \
  env.nemo_gym.config_paths='[responses_api_models/vllm_model/configs/vllm_model_for_training.yaml,resources_servers/competitive_coding_challenges/configs/competitive_coding_challenges.yaml,responses_api_agents/simple_agent/configs/simple_agent.yaml,nemo_gym/sandbox/providers/opensandbox/configs/opensandbox.yaml]' \
  ++env.nemo_gym.sandbox.opensandbox.networking.enforces_network_policy=true
```

The OpenSandbox router must enforce egress rules; without `enforces_network_policy: true` the server refuses to start
(see [Sandbox](#sandbox)).

Training through this server's pairing, `competitive_coding_challenges_environment_server`, admits at most
`max_concurrent_episodes` (16) episodes at once per Environment Server worker, model generation included, so that cap
also bounds the rollouts generated at once. Raise it with `num_parallel_requests` for larger batches (see
[Sandbox](#sandbox), "Concurrency").

Please see the resources server YAML for settings that can be modified, such as:
```yaml
competitive_coding_challenges:
    test_file: ${oc.env:CCC_TEST_FILE,data/test_metadata.jsonl}
    test_batch_size: 4
    num_parallel_requests: 16
    time_scale: 2.0
    sandbox_provider: sandbox
    sandbox_config:
      image: ${oc.env:CCC_SANDBOX_IMAGE,null}
```

You must set the following at runtime:
- `export CCC_TEST_FILE=` path to metadata.jsonl file which contains data test cases and necessary execution artifacts
- `export CCC_SANDBOX_IMAGE=` an image built from `sandbox/Dockerfile`
- a sandbox provider config that binds `sandbox`, and each problem's data at `sandbox_config.problem_data_dir`
  (see [Sandbox](#sandbox))

and optionally can set to following:
- `export CCC_LOG_JSONL_PATH=` set path to view generations and runtime/compilation information (ex: stderr, stdout)
- `test_batch_size` tests of one submission that run in parallel in its sandbox; it may not exceed
  `sandbox_config.resources.cpu`
- `num_parallel_requests` number of submissions graded in parallel, in lent verifier sandboxes and in the server's
  own (see [Sandbox](#sandbox) for how it pairs with the Environment Server's `max_concurrent_episodes`)
- `time_scale` timeout limit factor, multiply's each problem's inherent time limit
- `num_workers` uvicorn worker processes; each one loads the full metadata (about 27 GB for the full test set) at startup, so size memory for all of them
- `grade_all_subtasks` (default `false`) grade every subtask of the row's problem, not only the row's own,
  as NeMo Skills does. Rewards use only the row's own subtask either way, so for training this only
  adds test runs.
- `partial_credit` (default `false`) score a `min` subtask as its lowest test score times its points, as
  IOI does, instead of all-or-nothing. A near-full subtask can then round up to full marks at its
  `score_precision`. Grading of a subtask stops at the first test below full marks without partial
  credit, and at the first zero with it.

  The IOI benchmarks turn both on so their totals match Skills' numbers.

One can also override via the config, ex: `++env.nemo_gym.competitive_coding_challenges_resources_server.resources_servers.competitive_coding_challenges.test_file=`.

## Sandbox

Each verification runs in a sandbox with no network, started from the image built from `sandbox/Dockerfile`:

- **In the shipped pairing**, `competitive_coding_challenges_environment_server` (and the IOI benchmarks' pairings,
  which inherit it), the Environment Server starts one verifier sandbox per episode just before grading, from the
  image and working directory this server declares, and lends it to `/verify`. Its CPUs and memory are the pairing's
  `verifier_sandbox.resources`, which the shipped config aliases to `sandbox_config.resources`. The server uploads the
  files into a new
  directory in it and leaves it running; the Environment Server stops it. Runners in one verifier sandbox take a lock
  file first, so a `/verify` that is sent again never runs its tests beside the first one's.
- **When nothing is lent**, for example during `gym eval reverify` or a direct `/verify`, the server starts a fresh
  sandbox of its own per verification from `sandbox_provider` and `sandbox_config`, and stops it when the
  verification ends.

Either way the server uploads `ccc_eval.py` and `sandbox/sandbox_runner.py`; inside the sandbox the evaluator runs
each shell command the way the NeMo Skills sandbox does (`/bin/bash` in a new session, 50 GiB
`RLIMIT_AS`/`RLIMIT_DATA`, output cut at 1000 characters), so scores stay comparable with baselines scored there.
The per-test time and memory limits still come from each problem's `run.sh`. The server does not start without a
known provider and an image.

Where each part runs:

| Files | Where they run |
|---|---|
| `sandbox/sandbox_runner.py` | Only in the sandbox; uploaded with every verification. |
| `ccc_eval.py` | The evaluator: uploaded next to the runner and run only in the sandbox. The server imports it only to load problem metadata for scoring. |
| `sandbox/Dockerfile` | Builds the sandbox image; not uploaded. |
| `split_problem_metadata.py` | Run once by hand to write the per-problem data the sandbox reads (step 2 below). |
| Everything else, including `app.py` and `sandbox_evaluator.py` (which does the upload) | Only in the Gym server. |

1. Build and push the image. It pins the toolchain of the NeMo Skills sandbox the baselines were
   scored with (Debian 13, g++ 14.2.0-19), including `python`, which some problems' `run.sh` call:

   ```bash
   docker build --platform linux/amd64 -t <registry>/ccc-verifier:<tag> resources_servers/competitive_coding_challenges/sandbox
   docker push <registry>/ccc-verifier:<tag>
   ```

2. Split the metadata into one file per problem. Full-problem test sets reach hundreds of
   megabytes, so they are not uploaded per verification:

   ```bash
   python -m resources_servers.competitive_coding_challenges.split_problem_metadata "$CCC_TEST_FILE" <problem_dir>
   ```

   The script reads `$CCC_TEST_FILE` one line at a time, so memory is bounded by its largest line,
   not its total size (full RL problem sets exceed 100 GB).

   Make `<problem_dir>` available read-only at `sandbox_config.problem_data_dir` (default
   `/data/ccc`): a volume mount or a layer of the image. A mount goes in two places, as in the
   examples below: `sandbox_config.provider_options.volumes` for the server's own sandboxes, and
   the pairing's `verifier_sandbox.provider_options.volumes` for the verifier sandbox it lends
   (for Docker, `["<problem_dir>:/data/ccc:ro"]` in both). A verifier sandbox without the data
   masks every row as `verifier_error`, with `Metadata file ... does not exist` in
   `failure_reason`. For large sets, put `<problem_dir>` in
   object storage the provider can mount, as in the example below. If the provider mounts shared
   storage into every sandbox by default, turn that off, so submissions cannot browse other data
   for answers. The server still loads `test_file` itself to compute rewards and metrics, so re-run
   this split whenever `test_file` changes: a stale copy grades with the old points and tests, and
   nothing reports the mismatch.

3. Pass a provider config that binds `sandbox`, after the server config. On a machine with Docker:

   ```yaml
   # ccc_docker.yaml
   # export CCC_SANDBOX_IMAGE=<registry>/ccc-verifier:<tag>
   # gym env start --model-type openai_model --config resources_servers/competitive_coding_challenges/configs/competitive_coding_challenges.yaml --config ccc_docker.yaml
   config_paths:
     - nemo_gym/sandbox/providers/docker/configs/docker.yaml

   competitive_coding_challenges_resources_server:
     resources_servers:
       competitive_coding_challenges:
         # Every grade on this host shares its CPUs, and one grade can keep all of its sandbox's busy: keep
         # num_parallel_requests x resources.cpu (8) within the host's CPUs, here 4 x 8 = 32. The pairing still admits
         # 16 episodes: an episode waiting for a grade only keeps a sleeping container.
         num_parallel_requests: 4
         sandbox_config:
           provider_options:
             volumes: &problem_data
               - <problem_dir>:/data/ccc:ro

   competitive_coding_challenges_environment_server:
     environment_servers:
       single_agent_turn_legacy:
         verifier_sandbox:
           provider_options:
             volumes: *problem_data
   ```

   Both sandboxes run with `--network none`; the default Docker provider config allows that. Docker refuses a
   container with more CPUs than the host has, so on a host with fewer than 8 CPUs lower `resources.cpu` in both
   `sandbox_config` and the pairing's `verifier_sandbox`, keeping it at least `test_batch_size`. The shipped config's
   alias does not carry an override of one into the other, so set both, or use an anchor in your file as above.

   This example is for NVIDIA's OpenSandbox cells on AWS, with the problem data in their shared S3
   bucket:

   ```yaml
   # ccc_sandbox.yaml
   # gym env start --model-type openai_model --config resources_servers/competitive_coding_challenges/configs/competitive_coding_challenges.yaml --config ccc_sandbox.yaml
   config_paths:
     - nemo_gym/sandbox/providers/opensandbox/configs/opensandbox.yaml

   sandbox:
     opensandbox:
       networking:
         enforces_network_policy: true  # Select a router that enforces sandbox egress rules.

   competitive_coding_challenges_resources_server:
     resources_servers:
       competitive_coding_challenges:
         sandbox_config:
           image: <registry>/ccc-verifier@sha256:<digest>
           metadata: &sandbox_metadata
             # Grants CAP_SYS_RESOURCE so run.sh can lift the stack limit (see below).
             nemo.nvidia.com/sys-resource: "true"
             # Don't mount the whole shared bucket; mount only the problem data.
             nemo.nvidia.com/s3-hostpath: "false"
           provider_options:
             volumes: &problem_data
               - name: ccc-data
                 host:
                   path: /mnt/s3/data/<prefix holding problem_dir>
                 mountPath: /data/ccc
                 readOnly: true

   competitive_coding_challenges_environment_server:
     environment_servers:
       single_agent_turn_legacy:
         verifier_sandbox:
           metadata: *sandbox_metadata
           provider_options:
             volumes: *problem_data
   ```

   Keys left out keep the server's defaults, such as `resources` (8 CPUs, 16 GiB),
   `test_batch_size` (4) and the deny-all `network_policy`. The verifier sandbox takes its image
   from `sandbox_config.image`, and its `resources` and `metadata` from the pairing, which the
   shipped config aliases to the server's.

   Time limits are wall-clock, so `test_batch_size` may not exceed `sandbox_config.resources.cpu`
   (8 by default); Communication tasks run a manager and the submission per test, so about half the
   CPUs keeps them from competing. Before grading, the runner checks the CPUs it may use: its CPU
   affinity, capped by the smallest CPU quota on its cgroup or any parent up to the cgroup mount
   (`cpu.max`, or `cpu.cfs_quota_us` on cgroup v1). In a lent verifier sandbox they come from the
   pairing's `verifier_sandbox.resources`. With fewer than `test_batch_size`, it does not grade, and
   the row is masked as `verifier_error`. In a lent sandbox the runner also sets the thread-count
   variables a fresh sandbox gets, such as `OMP_NUM_THREADS`, from those CPUs. E2B fixes a sandbox's
   CPUs when its template is built and ignores `resources`, so build the template with at least
   `test_batch_size` CPUs. The runner also compares its own cgroup's OOM-kill and refused-fork
   counts before and after grading. The grade is scored as graded either way, as the official judge
   scores it, so this check never masks a row: a submission that forks until the sandbox refuses, or
   runs it out of memory, scores 0. When a count rose, the Resources Server logs a warning that names
   the counters, because a sandbox too small in memory or process slots scores correct code 0 the
   same way. Such warnings across many rows mean the sandbox needs more memory or a higher process
   limit, or a lower `test_batch_size`. A test that goes over its own memory limit fails without a
   kill and logs nothing. On Linux 6.11 or later, a fork refused by a parent cgroup's limit, such as
   a Kubernetes pod limit, is not counted in the sandbox's own cgroup, so it logs nothing; Docker's
   `--pids-limit` is the sandbox's own.

   **Concurrency.** `num_parallel_requests` (16) caps the grades each server worker runs at once,
   in lent verifier sandboxes and in its own. The shipped pairing admits at most
   `max_concurrent_episodes` (16) episodes at once per Environment Server worker, and the rest wait
   at admission. The cap covers the whole episode, model generation included, for evaluation and
   for training through this pairing alike, so long generations, such as IOI's, run 16 at a time
   per worker; send episodes at that rate (`gym eval run --concurrency 16`). An admitted episode
   holds its verifier sandbox from the end of its generation until `/verify` replies, waiting for a
   grade slot when they are all busy. So on a provider that reserves CPUs and memory for every
   sandbox, such as OpenSandbox on Kubernetes, `max_concurrent_episodes` is the knob that bounds
   what waiting sandboxes reserve: keep it, times the Environment Server's workers, within
   `num_parallel_requests` times this server's workers, raise both together, and make sure the
   provider can run that many sandboxes of `sandbox_config.resources`. On Docker a waiting sandbox
   only sleeps, so keep `max_concurrent_episodes` at or above `num_parallel_requests` and lower only
   `num_parallel_requests` to fit the host. Docker's CPU limit is a cap, not a reservation, so every
   grade on one Docker host shares its CPUs, and a grade can keep all of its sandbox's CPUs busy
   (Communication tasks run several processes per test): keep `num_parallel_requests` times
   `sandbox_config.resources.cpu` within the host's CPUs, as in the Docker example above.

   **Network.** Both the server's own sandboxes and the lent verifier sandbox start with no network.
   Docker (with its default network settings or `network: none`), E2B, and OpenSandbox with a router
   that enforces egress (`sandbox.opensandbox.networking.enforces_network_policy: true`) can do this.
   Every other provider cannot, including Enroot, Apptainer, bwrap, `local`, Daytona, OpenShell and
   ECS Fargate: the server refuses them at startup, and the Environment Server refuses the verifier
   sandbox when an episode starts.

   The sandbox must let `run.sh` raise the stack limit (`ulimit -s unlimited`): its hard
   `RLIMIT_STACK` must be unlimited, or the process needs `CAP_SYS_RESOURCE`. Otherwise
   deep-recursion solutions crash and score lower than in the NeMo Skills sandbox. On NVIDIA's
   OpenSandbox cells, the `nemo.nvidia.com/sys-resource` metadata above grants the capability.

A failure of the sandbox itself, not of the submission, returns `mask_sample: true` with
`failure_kind` set to `provider_unavailable` (this server's own sandbox could not start, or the lent
one could not be borrowed or take the files) or `verifier_error` (the runner failed or produced no
valid result), and `failure_reason` holding the details. Gym's aggregate metrics leave masked samples
out of every score, and count them as `masked/<failure_kind>_count` next to `coverage/masked_rollouts`;
whether training skips them is up to the trainer. These counts cover only rows this server returned:
in the shipped pairing, a verifier sandbox that the Environment Server cannot start, or an episode
that times out at admission, fails the episode instead, and shows in the run's failures file and
coverage.

What the sandbox protects: the host, the network and other rollouts. It does not protect the grade
from the submission. The runner and the submission run as the same user, and each test's expected
output sits in the directory the submission runs in. A submission that kills the runner fails the
verification, which is masked as `verifier_error`, so watch that rate.

## Migrating from the NeMo Skills sandbox

Earlier versions sent every compile and test run to a NeMo Skills sandbox over HTTP by default, and
used a provider sandbox only when `sandbox_provider` was set. That path is removed. The NeMo Skills
sandbox is one long-lived service shared by every rollout of a job: a container started with host
networking and the shared work directory mounted, or a plain host process under Skills' `none`
executor. It cannot keep one submission away from another's files or from the network.

- A config that does not name a provider and an image fails at startup instead of grading elsewhere.
- A provider that cannot start a sandbox with no network is refused: every provider but Docker, E2B and OpenSandbox
  with an enforcing router, including Enroot, Apptainer, bwrap, `local`, Daytona, OpenShell and ECS Fargate. So
  clusters that ran CCC through Enroot need Docker, E2B or an enforcing OpenSandbox router.
- An Environment Server that pairs this server must start the verifier sandbox with `verifier_sandbox`, as the
  shipped pairing does. Otherwise every episode is refused when it starts.
- `shared_dir`, `local_compile_dir`, `CCC_SHARED_TEMP_DIR`, `CCC_LOCAL_COMPILE_DIR`, `SHARED_TEMP_DIR`,
  `LOCAL_COMPILE_DIR`, `NEMO_SKILLS_SANDBOX_HOST` and `NEMO_SKILLS_SANDBOX_PORT` are no longer read.
- The default `test_batch_size` is 4 (it was 32), so it fits the default 8 sandbox CPUs.

## Generating Rollouts

The following allows users to launch the environment followed by the request for generating and collecting rollouts.
`$config_paths` includes a sandbox provider config (see [Sandbox](#sandbox)), and `CCC_SANDBOX_IMAGE` is set.
```bash
gym env start --config "$config_paths"

gym eval run --no-serve \
  --agent competitive_coding_challenges_simple_agent \
  --input $input_jsonl_fpath \
  --output $output_jsonl_fpath \
  --limit null \
  --num-repeats 1 \
  --concurrency 16
```

Rows go to the Environment Server in front of the agent, which lends `/verify` the verifier group; `--concurrency 16`
matches its episode cap (see "Concurrency" above).

## Additional Information

- The data necessary for this environment is currently not available and a future release of it is TBD.
- Example reward profiling done with Qwen3-32B can be found at ![Reward Profile](data/pass_rate_histogram.png)
- The default settings for `test_batch_size`, `num_parallel_requests` and `time_scale` should work well but if you notice many `"run_stderr": "Time limit exceeded` in your `ccc_verify.jsonl` file then its worth increasing this to remove false negatives. Conversely, lowering `time_scale` will speed up training.
