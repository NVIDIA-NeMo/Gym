# Description

Competitive coding resource server.

## Training config

Define server-specific runtime knobs on the resource server config, then read
them from `self.config` in `app.py`. For this server the relevant config path is:

`env.nemo_gym.competitive_coding_challenges_resources_server.resources_servers.competitive_coding_challenges`

Example override from NeMo RL:

```bash
uv run python examples/nemo_gym/run_grpo_nemo_gym.py --config path/to/grpo.yaml \
  env.nemo_gym.config_paths='[responses_api_models/vllm_model/configs/vllm_model_for_training.yaml,resources_servers/competitive_coding_challenges/configs/competitive_coding_challenges.yaml,nemo_gym/sandbox/providers/opensandbox/configs/opensandbox.yaml,responses_api_agents/simple_agent/configs/simple_agent.yaml]'
```

Please see the resource server yaml for settings that can be modified such as:
```yaml
competitive_coding_challenges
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
- `export CCC_SANDBOX_IMAGE=` the verification sandbox image, and a sandbox provider config (see "Sandbox setup" below)

and optionally can set to following:
- `export CCC_LOG_JSONL_PATH=` set path to view generations and runtime/compilation information (ex: stderr, stdout)
- `test_batch_size` per problem test case parallelism inside one sandbox; at most `sandbox_config.resources.cpu`
- `num_parallel_requests` number of problems to evaluate in parallel, which is also the number of concurrent sandboxes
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

## Sandbox setup

Each verification runs in a fresh sandbox from a
[sandbox provider](https://docs.nvidia.com/nemo/gym/main/infrastructure/sandbox). The server
uploads `ccc_eval.py` and `sandbox/sandbox_runner.py`; inside the sandbox the evaluator runs each
shell command the way the NeMo Skills sandbox that scored the baselines did (`/bin/bash` in a new session,
50 GiB `RLIMIT_AS`/`RLIMIT_DATA`, output cut at 1000 characters). The per-test time and memory
limits still come from each problem's `run.sh`.

Where each part runs:

| Files | Where they run |
|---|---|
| `sandbox/sandbox_runner.py` | Only in the sandbox; uploaded with every verification. |
| `ccc_eval.py` | The evaluator: uploaded next to the runner and run in the sandbox. The Gym server loads only its problem metadata, to score. |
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
   `/data/ccc`): a volume mount (`sandbox_config.provider_options.volumes`; for Docker,
   `["<problem_dir>:/data/ccc:ro"]`) or a layer of the image. For large sets, put `<problem_dir>` in
   object storage the provider can mount, as in the example below. If the provider mounts shared
   storage into every sandbox by default, turn that off, so submissions cannot browse other data
   for answers. The server still loads `test_file` itself to compute rewards and metrics, so re-run
   this split whenever `test_file` changes: a stale copy grades with the old points and tests, and
   nothing reports the mismatch.

3. Start the server with a provider config, which defines the `sandbox` block the server config
   names:

   ```bash
   export CCC_SANDBOX_IMAGE=<registry>/ccc-verifier:<tag>
   gym env start \
       --model-type openai_model \
       --config resources_servers/competitive_coding_challenges/configs/competitive_coding_challenges.yaml \
       --config nemo_gym/sandbox/providers/opensandbox/configs/opensandbox.yaml
   ```

   or with a config file passed after the server config. This example is for NVIDIA's OpenSandbox
   cells on AWS, with the problem data in their shared S3 bucket:

   ```yaml
   # ccc_sandbox.yaml
   # gym env start --model-type openai_model --config resources_servers/competitive_coding_challenges/configs/competitive_coding_challenges.yaml --config ccc_sandbox.yaml
   config_paths:
     - nemo_gym/sandbox/providers/opensandbox/configs/opensandbox.yaml

   competitive_coding_challenges_resources_server:
     resources_servers:
       competitive_coding_challenges:
         sandbox_config:
           image: <registry>/ccc-verifier@sha256:<digest>
           metadata:
             # Grants CAP_SYS_RESOURCE so run.sh can lift the stack limit (see below).
             nemo.nvidia.com/sys-resource: "true"
             # Don't mount the whole shared bucket; mount only the problem data.
             nemo.nvidia.com/s3-hostpath: "false"
           provider_options:
             volumes:
               - name: ccc-data
                 host:
                   path: /mnt/s3/data/<prefix holding problem_dir>
                 mountPath: /data/ccc
                 readOnly: true
   ```

   Keys left out keep the server's defaults, such as `resources` (8 CPUs, 16 GiB) and the
   deny-all `network_policy`.

   `num_parallel_requests` caps concurrent sandboxes, so size it to what the provider can run at
   once. Time limits are wall-clock, so `test_batch_size` may not exceed
   `sandbox_config.resources.cpu` (8 by default); Communication tasks run a manager and the
   submission per test, so about half the CPUs keeps them from competing. The default
   `sandbox_config.provider_options.network_policy` is an OpenSandbox option that denies all
   egress. Other providers need their own setting (Docker's `network: none`), and Daytona, E2B and
   OpenShell reject the key, so remove it for them.

   The sandbox must let `run.sh` raise the stack limit (`ulimit -s unlimited`): its hard
   `RLIMIT_STACK` must be unlimited, or the process needs `CAP_SYS_RESOURCE`. Otherwise
   deep-recursion solutions crash and score lower than the baselines. On NVIDIA's
   OpenSandbox cells, the `nemo.nvidia.com/sys-resource` metadata above grants the capability.

A failure of the sandbox itself, not of the submission, returns `mask_sample: true` with
`failure_kind` set to `provider_unavailable` (the sandbox could not start) or `verifier_error` (the
runner failed or produced no valid result), and `failure_reason` holding the details. Gym's
aggregate metrics leave masked samples out; whether training skips them is up to the trainer.

## Generating Rollouts

The following allows users to launch the environment followed by the request for generating and collecting rollouts.
```bash
gym env start \
  --config "$config_paths" \
  +simple_agent.responses_api_agents.simple_agent.resources_server.name=competitive_coding_challenges_resources_server

gym eval run --no-serve \
  --agent simple_agent \
  --input $input_jsonl_fpath \
  --output $output_jsonl_fpath \
  --limit null \
  --num-repeats 1 \
  --concurrency null
```

## Additional Information

- The data necessary for this environment is currently not available and a future release of it is TBD.
- Example reward profiling done with Qwen3-32B can be found at ![Reward Profile](data/pass_rate_histogram.png)
- The default settings for `test_batch_size`, `num_parallel_requests` and `time_scale` should work well but if you notice many `"run_stderr": "Time limit exceeded` in your `ccc_verify.jsonl` file then its worth increasing this to remove false negatives. Conversely, lowering `time_scale` will speed up training.
