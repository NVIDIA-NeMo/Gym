# ShellBench

The 20 public [ShellBench](https://arxiv.org/abs/2611.32946) tasks — everyday agentic workflows
such as file management, inbox triage, billing calculations, and form-filling — each in its own
prebuilt container.

| Preset | Harness |
| --- | --- |
| `shellbench/codex` | Codex (`codex_agent`) |
| `shellbench/claude_code` | Claude Code (`claude_code_agent`) |

## Run

```bash
python -m benchmarks.shellbench.prepare
gym eval run --benchmark shellbench/codex --sandbox opensandbox --model-type vllm_model \
  --model "$POLICY_MODEL" --model-url "$POLICY_BASE_URL" --model-api-key "$POLICY_API_KEY"
```

Replace `shellbench/codex` with `shellbench/claude_code` to use the Claude Code harness.

`--agent-type <harness>` runs a different session-capable harness (for example `openclaw_agent`,
`opencode_agent`, `terminus_2_agent`) on the same tasks.

`python -m benchmarks.shellbench.prepare` downloads the public release from the Hugging Face Hub
([`OpenClaw/ShellBench`](https://huggingface.co/datasets/OpenClaw/ShellBench)) at the revision it
pins, checks every file against the release manifest's SHA-256, restores the executable bits
recorded in `task-modes.json`, and writes the 20 task folders into `environments/harbor/shellbench/`
unchanged. The download is cached under `benchmarks/shellbench/data/` (gitignored). To use a
different release, update `SOURCE_REVISION` and `RELEASE_MANIFEST_SHA256` in `prepare.py`, or point
`SHELLBENCH_TASKS_DIR` at a local `tasks/` folder.

## Scoring

Each harness runs for up to 1,800 seconds (the task's `[verifier].timeout_sec`). When the agent
finishes or the budget runs out, the task's `tests/test.sh` grades the sandbox state. Some tasks
invoke an LLM judge; set these before running when they apply:

- `AGENT_JUDGE_API_URL`
- `AGENT_JUDGE_MODEL`
- `AGENT_JUDGE_API_KEY`

## Configuration

Each preset runs three rollouts per task (`num_repeats: 3`). Override with `--num-repeats`.

Tasks that require internet access (`allow_internet: true` in `task.toml`) need an
internet-capable sandbox. All 20 public tasks set this flag.
