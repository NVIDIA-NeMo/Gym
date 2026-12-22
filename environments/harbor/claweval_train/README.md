# ClawEval training tasks on the Harbor task shape

ClawEval multimodal agentic training tasks (document extraction, webpage recreation, video QA, video OCR, video search,
and video edit) prepared as Harbor task folders for the generic
[`harbor` environment server](../../../environment_servers/harbor/README.md) with Gym's `opencode_agent`. The entry is
`type = "train"`. Task packages, the `claw_eval` package, and judge credentials are external and carry their own
licenses; nothing of them is committed to this repository.

```sh
python -m benchmarks.claweval.prepare_harbor_env \
  --tasks-root <root> \
  --claw-eval-source <claw-eval-checkout> \
  --image-map <family_image_map.json>

gym eval run claweval_train --agent opencode_agent --sandbox opensandbox \
  --config environments/harbor/claweval_train/harbor_train.yaml \
  --model-type vllm_model --model <model> --model-url <url> --model-api-key <key>
```

## Preparing tasks

`benchmarks.claweval.prepare_harbor_env` accepts either:

- **A task root** (`--tasks-root DIR` containing `<task_id>/task.yaml` or `<variant>/<task_id>/task.yaml`, and/or
  repeatable `--variant-root VARIANT=DIR`), with optional `--task-ids FILE`, or
- **One or more JSONL row manifests** (`--rows-jsonl FILE`, repeatable) in the `verifier_metadata` JSONL shape
  (`task_id`, `task_variant`, `family`, `prompt_sha256`, optional `task_package_sha256` and `judge_mode: "zero" | "none"`),
  which selects the exact tasks, verifies variant/family/prompt/package integrity, stamps per-row `judge_mode` into
  each task's verifier environment, and records the exact row ordering in `task_order.json`.

Pass `--docker-image <ref>` for a single prebuilt image, or `--image-map <json>` (mapping `family -> image`, or a
`{"images": {...}}` object) when families use distinct prebuilt images (for example, one image for video/document tasks
and a separate Playwright/Chromium image for `multimodal_webpage`). Supply `--claw-eval-source` pointing at a checkout
of `claw-eval` containing `src/claw_eval` (public MIT upstream or your pinned internal checkout).

Each prepared task writes a single `solve` step with:

- `steps/solve/instruction.md` and `steps/solve/workdir/` (fixtures copied as independent files, `AGENTS.md`,
  `setup.sh` exporting `CLAW_MEDIA_MAX_OUTPUT_BYTES=1073741824`, and `.claw_tools/{mcp_server.py,mcp_http.py,start_media_http.py}`
  exposing the task-local `claweval-media` MCP server at `http://127.0.0.1:17654/mcp`).
- `[environment].workdir = "/workspace"` and `artifacts = [{ source = "/workspace", destination = "workspace", exclude = ["./.claw_tools", "./fixtures"] }]`
  so `separate_verifier_for_artifacts: true` grades every task in a fresh verifier sandbox of the task image.
- `steps/solve/tests/` holding `test.sh`, `judge_claweval.py`, `judge_transport.py`, `task.yaml`, `grader.py`,
  `sandbox_grader_files`, `local_grader_files`, and a copy of `src/claw_eval`. For judged tasks
  (`--verifier-fixtures judged`, the default), trusted copies of `sandbox_files` are also staged under
  `tests/_trusted_fixtures/` so verifiers that inspect original fixtures read untampered copies in the separate
  verifier sandbox without transferring video fixtures across sandboxes.
- Per-task `[steps.verifier]`: judged tasks declare `environment_mode = "separate"` directly in `task.toml` and pass
  `${CLAW_EVAL_JUDGE_API_KEY}`, `${CLAW_EVAL_JUDGE_BASE_URL}`, `${CLAW_EVAL_JUDGE_MODEL}`, and
  `${CLAW_EVAL_JUDGE_MODE:-}` from the server's `secrets`; judge-free tasks (`judge_mode` of `"zero"` or `"none"`)
  write `CLAW_EVAL_JUDGE_MODE` literally and never receive judge credentials.
- `task_data.json` typed by [`task_data.py`](task_data.py). If any task's `task.yaml` sets `environment.max_turns`
  different from 30, pass `--turn-limits-overlay <path>` to emit an `opencode_agent.task_max_policy_turns` override
  (the preparer fails closed otherwise so custom turn budgets are never silently dropped).

## Training

[`harbor_train.yaml`](harbor_train.yaml) enables:

- **Separate verification (`separate_verifier_for_artifacts: true`):** judge credentials stay out of the agent sandbox,
  and verifier exit 75 (`EX_TEMPFAIL`, emitted on `[mask:<code>]` / `GradingUnavailable`, infrastructure disk-full, or
  unexpected verifier errors) masks the rollout cleanly as `harbor:verifier_unavailable`. Note that a verifier timeout
  remains a measured 0.0 under Harbor's scoring contract.
- **Grading evidence (`export_tool_outcomes_for_grading: true`, `describe_tool_media_in_atif: true`):** populates
  `extra.nemo_gym.tool_outcomes` in `/logs/agent/trajectory.json` and ensures ATIF export handles structured
  multimodal `function_call_output` parts by fingerprinting media sources while preserving text output.
- **OpenCode 1.19.6 turn, timeout, image-cap, and permission parity:** `max_policy_turns: 30` (hard refusal via
  `turn_limit.mjs`), `exclude_unfinished_call_on_timeout: true` (drops streaming-interrupted final calls on wall-time
  timeout so token capture stays aligned), `compaction: { auto: false, prune: false }`, multimodal image attachment
  caps (`max_width: 1280`, `max_height: 1280`, `max_base64_bytes: 300000`, overridable via
  `claweval_image_max_width` / `claweval_image_max_height` / `claweval_image_max_base64_bytes`), explicit permission
  overrides replacing the default bash/skill restriction profile, and shared `claweval_concurrency` scaling both Harbor
  and OpenCode together.

Materialize the Harbor rows and run config once, restore manifest order (or apply an upsampling order spec such as
`upsample_spec.json` via `--order-json`) if training with `data.shuffle: false`, and list the configs in NeMo RL:

```sh
# 1. Materialize Harbor rows and run config (one episode runs; Harbor writes tasks sorted by folder name).
gym eval run claweval_train --agent opencode_agent --sandbox opensandbox \
  --config environments/harbor/claweval_train/harbor_train.yaml --limit 1 \
  --model-type vllm_model --model <model> --model-url <url> --model-api-key <key>

# 2. Restore exact input manifest row ordering (or pass --order-json upsample_spec.json for upsampled repeats).
python -m benchmarks.claweval.prepare_harbor_env \
  --entry environments/harbor/claweval_train \
  --reorder-rows results/harbor/claweval_train/tasks_opencode_agent.jsonl \
                 results/harbor/claweval_train/tasks_opencode_agent_ordered.jsonl
```

```yaml
data:
  train:
    - data_path: results/harbor/claweval_train/tasks_opencode_agent_ordered.jsonl
env:
  should_use_nemo_gym: true
  nemo_gym:
    config_paths:
      - responses_api_models/vllm_model/configs/vllm_model_for_training.yaml
      - responses_api_agents/opencode_agent/configs/opencode_agent.yaml
      - environment_servers/harbor/configs/harbor.yaml
      - results/harbor/claweval_train/run_config_opencode_agent.yaml
      - environments/harbor/claweval_train/harbor_train.yaml
      # optional: sandbox provider overlay (e.g. OpenSandbox connection, egress policy, claweval_concurrency=128)
      # optional: generated task_max_policy_turns overlay when tasks vary max_turns
```

### Deployment notes

- **Separate verification storage & sandbox budget:** Separate verification starts a fresh verifier sandbox per episode
  (2 sandboxes per episode sequentially) and keeps collected `/workspace` artifacts under `harbor.artifacts_dir`. Point
  `harbor.artifacts_dir` at node-local scratch storage or prune between runs on long training jobs.
- **Preinstalled OpenCode for restricted egress:** When running under a deny-by-default OpenSandbox egress policy,
  bake OpenCode 1.19.6 into the task image and configure `opencode_agent.sandbox_executable_path` +
  `sandbox_executable_sha256`, and allow-list the judge host when tasks are judged.
- **NeMo RL single-step `turns` rows:** Prepared Harbor tasks use a single `solve` step (`task_input.turns`), matching
  [`agentic_vbench_train`](../agentic_vbench_train/README.md). Verify your NeMo RL revision reads single-step `turns`
  inputs before launching training.
