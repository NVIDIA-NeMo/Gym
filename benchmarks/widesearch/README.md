# WideSearch

[WideSearch](https://github.com/ByteDance-Seed/WideSearch) evaluates broad web
research: collecting many facts and returning them in a structured Markdown
table. The public dataset contains 200 tasks in English and Chinese.

This integration runs a Gym harness in a sandbox with Exa MCP search. The
[`widesearch`](../../resources_servers/widesearch/README.md) resources server
parses and grades the resulting table.

## Prepare the data

Preparation downloads the task metadata and per-task gold CSV files from
[Hugging Face](https://huggingface.co/datasets/ByteDance-Seed/WideSearch), then
writes `data/widesearch_benchmark.jsonl`.

```bash
gym eval prepare --benchmark widesearch
```

Five prepared tasks and their diagnostic rollouts are checked in under the
[`widesearch` resources server](../../resources_servers/widesearch/data/).

## Run

The Claude Code config defaults to `nvidia/qwen/qwen3.8-27b`. Use `--limit 1` for
an end-to-end check before running all 200 tasks.

Complete long-run config copies for all supported harnesses are in
[`configs`](configs). Each file includes the WideSearch verifier, agent
settings, sandbox settings, prompt, and dataset. The files do not inherit from
a shared agent config. The `agent` field selects a name from Gym’s shared
`harness_agent` registry, and `agent_kwargs` contains that agent’s settings.
Switching agents also requires the matching settings and dependency setup;
use the corresponding config copy as the starting point.

The Claude Code configs install Gym and the Claude CLI in a fresh sandbox
using `setup_command`. No cluster runtime archive is required.

For example, select the OpenCode copy directly:

```bash
gym eval run \
  --benchmark widesearch/configs/widesearch_opencode \
  --split benchmark \
  --output results/widesearch_opencode.jsonl \
  --config nemo_gym/sandbox/providers/opensandbox/configs/opensandbox.yaml \
  --model-type <model-type> \
  --model <model> \
  --limit 1
```

The configs name the sandbox provider `sandbox` but do not load one, so the
command loads OpenSandbox's config (set `OPENSANDBOX_DOMAIN` and
`OPENSANDBOX_API_KEY`). The other provider configs under
`nemo_gym/sandbox/providers/<provider>/configs/` bind the same name, so another
provider is a different `--config` path.

Set `exa_api_key` in the selected config before running it. The available
copies are Claude Code, Codex, OpenCode, Pi, Hermes, OpenClaw, Kilocode, Cline,
Prime Agent, Simple Strands, and NeMo Fabric DeepAgents.

## Verification

The verifier follows the upstream evaluation specification for required and
unique columns, preprocessing, entity alignment, exact, URL, numeric, date,
and LLM-judged comparisons. It reports row-level and item-level
precision/recall/F1. Reward is the official strict score: `1` only when both
the complete table and every item match.
