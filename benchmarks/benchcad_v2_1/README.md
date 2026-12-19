# BenchCAD 2.1 with OpenCode

This benchmark implements the customized track with OpenCode.

**TODO** — The BenchCAD 2.1 Standard harness is not implemented yet.

BenchCAD has six CAD and circuit reconstruction tasks. The leaderboard uses 100 Core cases. The 100 Public cases are disjoint and use the same scorers. The nine examples in the source release exercise all six tasks. Treat the datasets as evaluation-only and obtain access under the publisher's terms.

## Release and datasets

- https://benchcad.com/blog/benchcad-2-1.html
- https://github.com/BenchCAD-org/benchcad-2-main/tree/e23766bdd033c802a5bb15eb972064d663ef726e
- https://huggingface.co/datasets/BenchCAD/benchcad-2.0-core
- https://huggingface.co/datasets/BenchCAD/benchcad-2.0-public

## Prepare the release

Set `BENCHCAD_CHECKOUT` to a path on the driver. Preparation and scoring require the pinned checkout below. It includes the publisher's fix for customized score records larger than 64 KiB.

https://github.com/BenchCAD-org/benchcad-2-main/pull/26

```bash
git clone https://github.com/BenchCAD-org/benchcad-2-main "$BENCHCAD_CHECKOUT"
git -C "$BENCHCAD_CHECKOUT" checkout --detach e23766bdd033c802a5bb15eb972064d663ef726e
uv sync --project "$BENCHCAD_CHECKOUT" --python 3.12 --frozen --group harness
python -m benchmarks.benchcad_v2_1.prepare --split core
```

Set `BENCHCAD_DATA` to the selected snapshot or authenticate to Hugging Face for the download. Preparation verifies the case manifest and writes case IDs and split metadata. The harness stages only the permitted task files. Use `--split public` for Public or `--split examples` for the shipped examples. Unset `BENCHCAD_DATA` for examples. Keep the checkout, datasets, workspaces, model traces, and run outputs private.

## CPU runtimes

Set `BENCHCAD_SANDBOX_CONFIG` to a Gym sandbox provider YAML for the same deployment used by the agent server. Build the CAD base image and the two runtime images on an amd64 builder. Choose image names your sandbox deployment can pull.

```bash
export BENCHCAD_CAD_IMAGE=benchcad-cad:local
export BENCHCAD_OPENCODE_IMAGE=benchcad-opencode:local
export BENCHCAD_VERIFIER_IMAGE=benchcad-verifier:local
docker build --platform linux/amd64 -t "$BENCHCAD_CAD_IMAGE" "$BENCHCAD_CHECKOUT/sandbox"
for role in opencode verifier; do
    if [ "$role" = opencode ]; then image="$BENCHCAD_OPENCODE_IMAGE"; else image="$BENCHCAD_VERIFIER_IMAGE"; fi
    docker buildx build --platform linux/amd64 --load --target "$role" \
        --build-arg CAD_IMAGE="$BENCHCAD_CAD_IMAGE" \
        --build-context pluginsource=benchmarks/agentic_if/opencode \
        -f benchmarks/benchcad_v2_1/images/Dockerfile -t "$image" "$BENCHCAD_CHECKOUT"
done
```

For local OpenSandbox testing, set `sandbox_roles.agent.snapshot_id` and `sandbox_roles.verifier.snapshot_id` in the provider YAML. The snapshots must exist on the selected deployment. Keep snapshot IDs in deployment-local configuration.

## OpenCode

The publisher's task builder generates the instruction and files. Gym starts OpenCode 1.17.11 in `/work` with its default system prompt and the task in the user message. The agent has two CPUs, 8 GiB, a read-only input copy in `/task` and access to the model route. The OpenCode `task` tool is disabled. A separate offline verifier runs `/work/answer.py` with the publisher's 600-second, one-CPU limit.

The agent server uses a 512,000-token context, 32,768 output tokens per call and an eight-hour activation timeout. Configure the model server to accommodate that window. There is no round cap. Context size and per-call output limits are independent of the optional cumulative meter.

The publisher describes Claude Code and Codex leaderboard runs without a token or time limit. Its downloadable customized runner specifies an eight-hour backstop and a 500,000-token meter. The OpenCode preset is a local comparison. Neither mode reproduces a vendor's private settings or certifies leaderboard eligibility.

- https://benchcad.com/blog/benchcad-2-1.html#what-changed
- https://github.com/BenchCAD-org/benchcad-2-main/blob/e23766bdd033c802a5bb15eb972064d663ef726e/own_agent/README.md#rules

### Optional API meter

Choose the same setting when starting the agent server and running the evaluation. The setting applies to both Core and Public.

- With `benchcad.use_api_meter=false` (default), the agent connects directly to the Gym model server. Its user prompt keeps the deadline and omits the cumulative budget and status instructions.
- With `benchcad.use_api_meter=true`, the agent receives the publisher's full instruction. Each trial starts a separate sandbox running the publisher's API meter. The agent can reach only the meter, which forwards model requests to the Gym model server. The provider must support private connections between sandboxes. Set `BENCHCAD_METER_IMAGE` to override the default `python:3.12-slim-trixie` image.

Set `BENCHCAD_USE_API_METER=true` in the environment to enable the same option. Standalone runs with `python -m benchmarks.benchcad_v2_1.opencode` take `--use-api-meter` and require an agent server started with metering enabled.

The meter counts 500,000 output tokens per case across calls, including reasoning. It checks the remaining budget before each request and reserves capacity for concurrent calls. Admitted calls can finish. When the meter refuses further calls, the verifier scores the current submission. The trial directory contains `usage.json` and `requests.jsonl`. The rollout records totals under `benchcad_meter`. A missing or unreadable count leaves the trial pending. Use a separate output directory when switching modes. A Gym model server differs from the publisher's audited upstreams, so these evaluations remain for local use.

## Run

The Gym model server must be reachable from the sandbox. Use Gym's `default_host` override if hostname discovery gives an unusable address. For a metered run, export `BENCHCAD_USE_API_METER=true` before starting Gym.

```bash
gym eval run --config benchmarks/benchcad_v2_1/config.yaml --agent opencode_agent \
    --model-type vllm_model --model "$MODEL" --model-url "$MODEL_URL" \
    --input benchmarks/benchcad_v2_1/data/core.jsonl --output results/benchcad-core.jsonl
```

The default is one pass. Use `--num-repeats 5` for five independent attempts per case. To run Public, prepare that split and use `public.jsonl` as input. Use a fresh output path for a different split, case selection, release, model, sampling configuration or meter setting. The driver locks the output and checks the run identity before reusing results.

If a run stops or reports unsettled trials, resolve the reported error and rerun the same `gym eval run` command with `--resume`. Keep the same `--output` path and its sibling `.benchcad` directory. Gym starts a fresh trial for each missing or masked repeat. See [Scores and recovery](#scores-and-recovery) for the scoring rules.

### Check one case

Run a shipped PCB example without Core access.

```bash
unset BENCHCAD_DATA
python -m benchmarks.benchcad_v2_1.prepare --split examples
gym eval run --config benchmarks/benchcad_v2_1/config.yaml --agent opencode_agent \
    --model-type vllm_model --model "$MODEL" --model-url "$MODEL_URL" \
    --input benchmarks/benchcad_v2_1/data/examples.jsonl --task-ids task6/case1 --num-repeats 1 \
    --output results/benchcad-opencode.jsonl
```

To inspect model calls, add `++observability_enabled=true ++model_call_capture_dir="$PWD/results/benchcad-calls"`
to the OpenCode run. Use a fresh directory and keep captures private. For the one-case run, inspect the
grade first. A masked row may have no artifacts.

```bash
out=results/benchcad-opencode.jsonl
jq -c '{task_id, repeat: ._ng_rollout_index, benchcad_status, reward, mask_sample, failure_kind}' "$out"
```

For a settled case, inspect the session, count tool events if the trace is available and compare each request's output limit with its actual usage.
The expected limit is 32,768 per call. The optional meter records cumulative usage separately.

```bash
trial=$(jq -er 'select(.mask_sample == false) | .artifacts' "$out")
jq '{response_status, agent_timed_out, trace_error}' "$trial/opencode/session.json"
if [ -f "$trial/opencode/opencode.jsonl" ]; then
    jq -nc 'reduce (inputs | select(.type == "tool_use")) as $event (0; . + 1)' "$trial/opencode/opencode.jsonl"
fi
capture=$(jq -r '"\(._ng_task_index)-\(._ng_rollout_index).capture.jsonl"' "$out")
jq -c '{limit: (.request.max_completion_tokens // .request.max_tokens), generated: .response.usage.completion_tokens}' \
    "results/benchcad-calls/$capture"
```

## Scores and recovery

The agent server applies the publisher's eight-hour deadline, capped by the configured OpenCode timeout. On a confirmed agent timeout, Gym closes the session, collects the workspace and grades the saved `/work/answer.py`. A collected workspace without an answer scores zero. A transport timeout alone does not establish that the agent reached its deadline.

Gym saves the workspace before attempting to download OpenCode events. A missing, ambiguous or failed trace leaves a warning in `session.json` under `trace_error`. A partial download never becomes `opencode.jsonl`. Grading still requires successful session cleanup, workspace transfer, verifier evidence and, when enabled, valid meter records.

The driver averages repeats within each case, then takes the unweighted mean over cases. A missing submission counts as zero. Gym checks the offline verifier's case, release and scorer metadata against the prepared task. A mismatch or an infrastructure failure leaves a masked record. The provisional mean excludes cases with any outstanding repeats. The complete selection gets `mean/reward`. Only all 100 settled Core cases get `benchcad/core_mean`. Compare scores within a split and budget policy.

Gym disables automatic trial retries. An explicit `--resume` reuses settled grades, including genuine zeros, and starts each unresolved trial with a fresh budget. The [publisher's customized collector](https://github.com/BenchCAD-org/benchcad-2-main/blob/e23766bdd033c802a5bb15eb972064d663ef726e/own_agent/collect.py#L221-L240) takes the first N valid scores for a case with N requested passes. After 2N recorded attempts it fills any missing scores with zeros. Gym keeps infrastructure failures masked across resumes and withholds the complete mean until all trials settle.

The shipped PCB examples use an earlier correspondence format. Their numeric scorer output is labeled `scored_diagnostic` when the Core resolver marks that format pending. Both released 100-case splits keep the publisher's verdict.
