# Dataset

## What it shows

- A dataset: a folder of task folders that run together, where each immediate subfolder is one complete task.
- Tasks in one dataset need not share instructions, environments, assets, or scoring logic.

## When to use it

- Use it when you hand-write several tasks that differ in their files, setup, tools, or checks, and want to select and run them together.
- For one task, start from [Hello World](../hello_world/README.md) instead.
- When the tasks share one environment, instruction pattern, and verifier and differ only in their inputs, use [Parameterized Tasks](../parameterized_tasks/README.md) instead: one template plus a JSONL row per task.
- When the tasks differ but should score the same way, add [Shared Verifier](../shared_verifier/README.md) to keep one copy of the checks.

## How it works

- NeMo Gym treats every immediate subfolder that holds a `task.toml` as a task, and runs them as one dataset.
- For task, software environment, sandbox, verifier, and reward, see [Terms used in these examples](../hello_world/README.md#terms-used-in-these-examples).

## Files

- `hello/` asks for one greeting file and checks it.
- `goodbye/` asks for a different file and checks different contents.
- Each folder has its own `instruction.md`, `task.toml`, `environment/Dockerfile`, `tests/test.sh`, and `solution/solve.sh`.

## Run

- Check the tasks with their reference solutions. The oracle plays each `solution/` through the verifier and needs no model:

```bash
gym dataset validate cookbook/create-tasks/dataset --sandbox docker
```

- Run an agent on them:

```bash
gym eval run cookbook/create-tasks/dataset --agent opencode_agent --sandbox docker \
  --model-type openai_model --model gpt-6.1-sol --model-url https://api.openai.com/v1 \
  --model-api-key "$OPENAI_API_KEY"
```

- OpenCode works with files and tools in the task sandbox and leaves the model choice to you. Any compatible agent works.
- The command calls OpenAI's `gpt-6.1-sol` with the API key in `OPENAI_API_KEY`. For any other OpenAI-compatible endpoint, set `--model`, `--model-url` (its base URL) and `--model-api-key`.
- OpenCode asks for up to 131,072 output tokens per model call. If your model allows fewer (gpt-4.1 allows 32,768 and GPT-5 128,000), add `--max-output-tokens <n>` within its cap, such as `--max-output-tokens 16384`, or the endpoint refuses every request.
- Docker is a simple local sandbox. On a cluster, pass `--sandbox opensandbox` instead.

## Check the result

- `gym dataset validate` ends with one line per task:

```text
task_id	status	reward	verify_s	network
goodbye [repeat 0]	oracle solved	1.0	0.4	public
hello [repeat 0]	oracle solved	1.0	0.5	public
```

- Each task passed when its line reads `oracle solved` and reward `1.0`; the command then exits 0.
- Results land in `results/harbor/validation/dataset/` for validate and `results/harbor/dataset/` for the agent run.
- In either folder, `rollouts_run_summary.json` lists each task's `status` and `reward`, and the paths of its verifier logs, where `reward.txt` and `test-stdout.txt` show what each task's `tests/test.sh` wrote.

## Adapt it

- Copy the folder, then add, remove, or replace task folders at its root. Give each task a unique `name` in its `task.toml`.
- Keep a `solution/` in every task, so `gym dataset validate` can check it.
- Rerun `gym dataset validate` on your copy after each change; every task should still read `oracle solved` and `1.0`.
