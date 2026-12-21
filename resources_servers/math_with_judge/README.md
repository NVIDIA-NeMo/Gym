# Description
This is a resources server for verifying the correctness of answers to mathematical problems.  It uses a combination of the Hugging Face Math-Verify library and an LLM as a judge.

The problems in the OpenMathReasoning dataset are taken from the
[OpenMathReasoning dataset](https://huggingface.co/datasets/nvidia/Nemotron-RL-math-OpenMathReasoning)
on Hugging Face.


## What the judge sees

For boxed answers, `boxed_judge_input` controls what the LLM judge sees if Math-Verify does not confirm a match.

- `box` (default) sends only the contents of the last box.
- `final_answer` sends the full assistant answer, including all boxes and surrounding text. Separate reasoning items are excluded.

This setting leaves Math-Verify, judge eligibility and the optional extraction of unboxed answers unchanged.

# Example usage

## Running servers
The following are example commands for running this resources server, along with the simple agent and an OpenAI model:
```bash
gym env start \
    --model-type openai_model \
    --resources-server math_with_judge \
    --config nemo_gym/sandbox/providers/docker/configs/docker.yaml \
    +math_with_judge.resources_servers.math_with_judge.judge_model_server.name=policy_model
```

The tool-free Simple Agent and LangGraph math pairings call the model directly. Their Environment Server
lends the Resources Server a network-disabled verifier sandbox for each episode. Training and evaluation
receive each reward as soon as its answer is graded. By default an idle sandbox can serve up to 16
requests sequentially. Concurrent requests use separate sandboxes. With the LLM judge off
(`should_use_judge: false`), each Environment Server process keeps at most `library_verifier_max_concurrency` of
them (16 by default), the same number of checks this server runs at once, and further requests wait for one to be
returned or stopped. With the judge on, the Environment Server holds a sandbox through the judge calls too, so the cap
is `library_verifier_max_concurrency` plus `judge_endpoint_max_concurrency`, the judge calls this server sends at once
(16 + 64 = 80 by default). Setting `judge_endpoint_max_concurrency: null` removes both limits. The owner stops a
sandbox after its last use (`verifier_sandbox_max_uses`), after a failed or masked verification, or at server
shutdown. Under the default one-second `server_shutdown_timeout_seconds`, idle ones can outlive the server until their
`ttl_s`; raise it, for example to 30, to stop them at shutdown. Each library check runs in a new process
and removes its request files. The installed runtime and the rest of the container filesystem persist between uses.
Set `verifier_sandbox_max_uses: 1` on the Resources Server when answers need a fresh container each time.

Select a provider named `sandbox` that enforces `no_network`, such as Docker or OpenSandbox.
For saved answers, run `gym eval reverify` with the same Environment Server configuration. It lends the
verifier sandbox for the saved response and skips agent execution. A direct `/verify` call must supply a loan.

The first check on a host builds the check's Python runtime on the Resources Server host, which takes a few seconds.
It downloads the pinned CPython from GitHub, or from the HTTP(S) mirror in `UV_PYTHON_INSTALL_MIRROR`, and installs
Math-Verify with `uv` from the package index, or from the mirror in `UV_DEFAULT_INDEX`, which must also serve
`setuptools`: the host builds `antlr4-python3-runtime` from its source with it. Both archives stay under
`cache_dir/sandbox_python/` and are uploaded into each new verifier sandbox. A host without network needs one of:

- both mirrors;
- a copy of `cache_dir/sandbox_python/` from a host with network that ran the same Gym version and verifier image;
- a `verifier_sandbox_image` with the runtime already installed at `LIBRARY_CHECK_RUNTIME.directory` (see `app.py`),
  so nothing is built or uploaded.

Otherwise every check fails as a retryable infrastructure failure.

The OpenMathReasoning download below and `--download` under "Prepare for trajectory collection" fetch from the
GitLab model registry. They need the `mlflow` extra (`uv sync --extra mlflow`) and `mlflow_tracking_uri` and
`mlflow_tracking_token` in `env.yaml`.

To download the OpenMathReasoning dataset, the following command can be run:
```bash
gym dataset download --storage gitlab \
    --name math_open_math_reasoning \
    --revision 0.0.1 \
    --artifact open_math_reasoning_problems.jsonl \
    --output data/open_math_reasoning_problems.jsonl
```

Then, rollouts can be collected using a command such as the following:
```bash
gym eval run --no-serve \
    --agent math_with_judge_simple_agent \
    --input data/open_math_reasoning_problems.jsonl \
    --output results/example_open_math_reasoning_verify_responses.jsonl \
    --limit 5
```

## Training runs

Math-Verify always runs in a verifier sandbox; no setting grades on the Resources Server host. Compared with grading on
the host, a training run with this server needs:

1. An Environment Server that lends the verifier sandbox: `verifier_sandbox` for the shipped model-only Simple Agent
   and LangGraph pairings and for OpenCode or Pi agents that own their sandbox (`require_agent_owned_sandbox`), or
   `sandbox_provider` and `sandbox_config` for another agent with tools, as the `*_math` harness environments do. A
   `legacy_agent` relay cannot lend one, so this server refuses it at startup.
2. A provider named `sandbox` that enforces `no_network`: Docker, E2B, or OpenSandbox with
   `networking.enforces_network_policy: true`. The other providers, such as Apptainer and Enroot, cannot.
3. A `verifier_sandbox_image` the provider can pull, `python:3.13-slim` by default.
4. The check's runtime on the Resources Server host: `uv` on its `PATH` and network access for the first build, or
   one of the offline options above.
5. Room for the verifier sandboxes: each gets its pairing's `resources`, 6 GiB in the Simple Agent, LangGraph and Simple
   Strands pairings and 8 GiB in the harness environments that load `configs/profiles/agent_sandbox.yaml`. Each
   Environment Server process keeps up to 16 of them with the judge off, or 80 with it on.
6. CPU for the checks. On 410 saved responses, with the Gym servers on 8 CPUs and the verifier containers unpinned, the
   sandboxed check graded about 7 answers per second and used about 2 CPU-seconds per answer, most of them in the
   containers. The earlier check on the host graded 33-42 answers per second at about 0.2 CPU-seconds each. A
   `verifier_sandbox_image` with the runtime installed skips its upload into each new sandbox.

## Prepare for trajectory collection
This writes `validation.jsonl` with each DAPO17k train problem repeated 16 times. NeMo RL reads only the
validation split when `is_trajectory_collection: true`. `--download` fetches `dapo17k` 0.0.1 from the GitLab
model registry.
```bash
gym dataset collate \
    --config resources_servers/math_with_judge/configs/dapo17k_trajectory_collection.yaml \
    --config responses_api_models/openai_model/configs/openai_model.yaml \
    --output-dir data/dapo17k_trajectory_collection \
    --mode train_preparation \
    --download
```

# Verifier limits

In the sandbox, each check runs in a forked child that is killed after `library_verifier_timeout_seconds`, which
bounds the time an answer can take, such as `9^9^9`. The child may also map at most `library_verifier_memory_limit_mb`
(default 4096) beyond what it inherits, so an answer that asks for a huge object, such as
`\operatorname{eye}(1000000000)`, fails in its child and scores 0; `null` removes the cap.

# Licensing information
Code: Apache 2.0<br>
Data:
- OpenMathReasoning: Creative Commons Attribution 4.0 International
- Math Stack Overflow: Creative Commons Attribution-ShareAlike 4.0 International

Dependencies
- nemo_gym: Apache 2.0
- math-verify: [Apache 2.0](https://github.com/huggingface/Math-Verify/blob/5d148cfaaf99214c2e4ffb4bc497ab042c592a7a/LICENCE)
