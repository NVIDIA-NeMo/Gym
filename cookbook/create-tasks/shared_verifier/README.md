# Shared Verifier

## What it shows

- Two tasks that score with NeMo Gym's shared verifier code instead of copying the same Python logic.
- One task reuses a complete verifier with its own settings; the other writes its own verifier on a shared helper.

## When to use it

- Use it when several tasks check similar things and you want one tested copy of the checks.
- For a single task with its own Python check, [Python Verifier](../python_verifier/README.md) is simpler.
- When the tasks also share one instruction pattern and differ only in their inputs, use [Parameterized Tasks](../parameterized_tasks/README.md) instead.

## How it works

- A Python verifier can reuse a complete verifier or build task-specific checks from shared helpers. The shared code can come from NeMo Gym's collection of verifiers and helpers, another Python package, or code kept with the dataset.
- The helpers here come from `nemo_gym.verifiers.files`, which NeMo Gym vendors into the verifier sandbox beside the task's `verifier.py`, so nothing needs installing in the task image.
- NeMo Gym packages the referenced code with each materialized task, so the task stays reproducible.
- For task, software environment, sandbox, verifier, and reward, see [Terms used in these examples](../hello_world/README.md#terms-used-in-these-examples).

## Files

```text
shared_verifier/
├── exact-greeting/
│   ├── instruction.md
│   ├── task.toml
│   ├── environment/Dockerfile
│   ├── solution/solve.sh
│   └── tests/verifier.py
└── uppercase-greeting/
    ├── instruction.md
    ├── task.toml
    ├── environment/Dockerfile
    ├── solution/solve.sh
    └── tests/verifier.py
```

- `exact-greeting/tests/verifier.py` reuses NeMo Gym's complete `text_file_equals` verifier with task-specific settings.
- `uppercase-greeting/tests/verifier.py` defines its own `verify()` and uses NeMo Gym's `read_text` helper inside it.

## Run

- Check the tasks with their reference solutions. The oracle plays each `solution/` through the verifier and needs no model:

```bash
gym dataset validate cookbook/create-tasks/shared_verifier --sandbox docker
```

- Run an agent on them:

```bash
gym eval run cookbook/create-tasks/shared_verifier --agent opencode_agent --sandbox docker \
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
exact-greeting [repeat 0]	oracle solved	1.0	0.9	public
uppercase-greeting [repeat 0]	oracle solved	1.0	0.9	public
```

- Each task passed when its line reads `oracle solved` and reward `1.0`; the command then exits 0.
- Results land in `results/harbor/validation/shared_verifier/` for validate and `results/harbor/shared_verifier/` for the agent run.
- In either folder, `rollouts_run_summary.json` lists each task's `status` and `reward`, and the paths of its verifier logs, where `reward.txt` and `test-stdout.txt` show the reward each task's `verify()` returned and the verifier's output.

## Adapt it

- Copy the folder and replace the two tasks with yours. Give each task a unique `name` in its `task.toml`.
- Where a complete verifier in `nemo_gym.verifiers` fits, call it with your settings, as `exact-greeting` does.
- Where it does not, write your own `verify()` and call the shared helpers inside it, as `uppercase-greeting` does.
- Rerun `gym dataset validate` on your copy after each change; every task should still read `oracle solved` and `1.0`.
