# Python Verifier

## What it shows

- Scoring an agent's work with a Python `verify()` function instead of a shell script.
- NeMo Gym calls `verify()` in `tests/verifier.py` and uses the number it returns as the reward.

## When to use it

- Use it when the check relies on existing validation code, structured data, or Python libraries that would be awkward to call from shell.
- When the check is a few shell commands, `tests/test.sh` is simpler: start from [Hello World](../hello_world/README.md) instead.
- When several tasks need the same checks, start from [Shared Verifier](../shared_verifier/README.md) instead.

## How it works

- A task has one scoring entry point: `tests/test.sh` or `tests/verifier.py`.
- For `tests/verifier.py`, NeMo Gym supplies the shell launcher and reward files: a `tests/test.sh` shim runs `verify()` inside the sandbox with the working directory as `workspace`.
- For task, software environment, sandbox, verifier, and reward, see [Terms used in these examples](../hello_world/README.md#terms-used-in-these-examples).

## Files

- `tests/verifier.py` returns `1.0` when the agent created `hello-gym.txt` with the expected contents, and `0.0` when it is missing or wrong.
- `instruction.md`, `task.toml`, `environment/Dockerfile`, and `solution/solve.sh` are as in [Hello World](../hello_world/README.md).

## Run

- Check the tasks with their reference solutions. The oracle plays each `solution/` through the verifier and needs no model:

```bash
gym dataset validate cookbook/create-tasks/python_verifier --sandbox docker
```

- Run an agent on them:

```bash
gym eval run cookbook/create-tasks/python_verifier --agent opencode_agent --sandbox docker \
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
python_verifier [repeat 0]	oracle solved	1.0	0.9	public
```

- Each task passed when its line reads `oracle solved` and reward `1.0`; the command then exits 0.
- Results land in `results/harbor/validation/python_verifier/` for validate and `results/harbor/python_verifier/` for the agent run.
- In either folder, `rollouts_run_summary.json` lists each task's `status` and `reward`, and the paths of its verifier logs, where `reward.txt` and `test-stdout.txt` show the reward `verify()` returned and the verifier's output.

## Adapt it

- Copy the folder and rename the task in `task.toml`.
- Keep the signature `verify(workspace: Path) -> float`, and return the reward as a float, `1.0` for full credit.
- Read the agent's files under `workspace`; anything the verifier needs beyond the standard library must be installed in `environment/Dockerfile`.
- Change `instruction.md`, `tests/verifier.py` and `solution/solve.sh` together, and rerun `gym dataset validate` on your copy; it should still read `oracle solved` and `1.0`.
