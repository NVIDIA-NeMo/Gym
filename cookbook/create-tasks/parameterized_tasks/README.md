# Parameterized Tasks

## What it shows

- Many tasks from one shared task definition plus one JSONL row per task.
- NeMo Gym validates each row and renders a self-contained task folder for it before the run.
- Values used only for scoring, such as the expected answer, stay out of the agent's instruction.

## When to use it

- Use it when every task shares one environment, instruction pattern, and verifier, and only the values differ: math problems with answers, Q&A with reference answers, instruction-following prompts with criteria.
- It also suits tasks imported or generated in bulk that you need to filter, split, or shard.
- When tasks need their own files, dependencies, setup, tools, or scoring logic, use separate task folders in a [Dataset](../dataset/README.md) instead.

## How it works

- `tasks.jsonl` holds one row per task: a `task_id` and the `task_data` the templates use.
- NeMo Gym checks each row against the `TaskData` model in `task_data.py`, renders the templates with it, and writes one task folder per row. The rendered folders form a dataset that can be inspected, exported, and run like any other.
- The verifier receives the expected answer without exposing it to the agent.
- For task, software environment, sandbox, verifier, and reward, see [Terms used in these examples](../hello_world/README.md#terms-used-in-these-examples).

## Files

- `tasks.jsonl` contains one question and expected answer per line.
- `task_data.py` is the `TaskData` model every row must satisfy (`question` and `expected_answer`, both strings, nothing else); a row that does not is refused at prepare with its task named, and again at seed and collate.
- `dataset.toml` names the dataset and its version, and holds NeMo Gym settings in its `[gym]` table.
- `instruction.template.md` inserts each question into the request shown to the agent.
- `task.toml`, `environment/`, and `tests/` are shared by every row.
- `tests/verifier.py` reads the agent's `/workspace/answer.md` and compares it with the row's expected answer.
- `solution/answer.template.md` is the reference answer, rendered per row into `solution/answer.md`. The oracle writes it to `answer.md` in the working directory, the file the verifier reads.

## Run

- Check the tasks with their reference solutions. The oracle plays each `solution/` through the verifier and needs no model:

```bash
gym dataset validate cookbook/create-tasks/parameterized_tasks --sandbox docker
```

- Run an agent on them:

```bash
gym eval run cookbook/create-tasks/parameterized_tasks --agent opencode_agent --sandbox docker \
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
addition [repeat 0]	oracle solved	1.0	0.8	public
multiplication [repeat 0]	oracle solved	1.0	0.8	public
```

- Each task passed when its line reads `oracle solved` and reward `1.0`; the command then exits 0.
- Results land in `results/harbor/validation/parameterized_tasks/` for validate and `results/harbor/parameterized_tasks/` for the agent run.
- In either folder, `rollouts_run_summary.json` lists each task's `status` and `reward`, and the paths of its verifier logs, where `reward.txt` and `test-stdout.txt` show the reward `verify()` returned for each row and the verifier's output.

## Adapt it

- Copy the folder, rename the dataset in `dataset.toml`, and replace `tasks.jsonl` with your rows. Each `task_id` must be unique.
- Change the fields in `task_data.py` to the values your rows carry, and use the same names in `instruction.template.md`, `solution/answer.template.md`, and `tests/verifier.py`.
- Put anything every task needs in `environment/` and `task.toml`; put anything that varies in the row.
- Rerun `gym dataset validate` on your copy after each change; every row should still read `oracle solved` and `1.0`.
