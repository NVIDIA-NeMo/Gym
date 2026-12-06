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
recorded in `task-modes.json`, and writes the 20 task folders into `environments/harbor/shellbench/`.
Only task folders that differ from the release are replaced, and nothing else in that folder is
removed. The task files are written as released, except for one Compose file: in
`e9e3a3-denver-reimbursement-correction`, `prepare.py` (`COMPOSE_PATCHES`) removes `internal: true`
from `browser-net` and `host_ip` from `computer-mcp`'s published ports. Gym runs a task's services on
one shared network and refuses both settings on every sandbox provider. Neither isolates anything
here: every service also joins the non-internal `agent-net`, and the browser's egress block is
`computer-mcp`'s own firewall rules, which still apply. The download is cached under
`benchmarks/shellbench/data/` (gitignored). To use a
different release, update `SOURCE_REVISION` and `RELEASE_MANIFEST_SHA256` in `prepare.py`, or point
`SHELLBENCH_TASKS_DIR` at a local `tasks/` folder. A `SHELLBENCH_TASKS_DIR` folder is copied as it is:
its files are not checked against the release manifest and its executable bits are not restored.

## Scoring

When the agent finishes, the task's `tests/test.sh` grades the sandbox state. Time limits vary by task.

19 of the 20 tasks grade with an LLM judge. Their `[verifier].env` reads the judge from the
environment of the process that runs `gym eval run` (or `gym dataset validate`), so export these in
that shell:

- `AGENT_JUDGE_API_KEY` (required: without it those tasks' verifiers fail)
- `AGENT_JUDGE_API_URL` and `AGENT_JUDGE_MODEL` (set both or neither; with neither, the judge calls
  OpenAI's `gpt-6.1-sol` directly, the model that made the judge's reference labels; any other
  endpoint is called through Chat Completions)

## Configuration

Each preset runs three rollouts per task (`num_repeats: 3`). Override with `--num-repeats`.

Tasks that require internet access (`allow_internet: true` in `task.toml`) need an
internet-capable sandbox. All 20 public tasks set this flag.
