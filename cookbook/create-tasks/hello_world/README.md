# Hello World

## What it shows

- The smallest complete task folder: an instruction, a software environment, a verifier, and a reference solution.
- How to check a task with its reference solution, run an agent on it, and read its score.
- Install NeMo Gym first: see [Installation](https://docs.nvidia.com/nemo/gym/main/get-started/installation).

## When to use it

- Use it for your first task, or as the starting point for any single task whose check fits in a shell script.
- To score an agent on tasks that already exist, find the benchmark with `gym search` instead of writing tasks.
- For several different tasks that run together, start from [Dataset](../dataset/README.md) instead.
- For many tasks that differ only in their inputs, start from [Parameterized Tasks](../parameterized_tasks/README.md) instead.
- When the check is easier to write in Python than in shell, start from [Python Verifier](../python_verifier/README.md) instead.

## How it works

- A task folder keeps the instruction, software environment, scoring logic, and resource requirements together, so the whole task is easy to inspect, share, and run.
- Task folders written for Harbor also run in NeMo Gym as they are.
- You define the task and pick a compatible agent, model, and sandbox; the CLI starts the services for you:
  - The Environment Server coordinates setup, agent execution, verification, and cleanup for each rollout.
  - The Agent Server runs the agent harness.
  - The Model Server provides inference.
  - The task's own `tests/test.sh` does the scoring, inside the sandbox. No Resources Server takes part.

### Terms used in these examples

- Task: one complete unit of work, including its instruction, software environment, resource requirements, and verification.
- Instruction: what the agent is asked to do.
- Software environment: the tools and dependencies available to the agent. Here `environment/Dockerfile` defines it.
- Sandbox: an isolated running instance of the software environment, created by a provider such as Docker.
- Verifier: the code that scores the agent's work.
- Reward: the number the verifier returns.

## Files

- `instruction.md` asks the agent to create one text file.
- `environment/Dockerfile` defines the software environment where the agent works.
- `tests/test.sh` checks the file and writes reward `1` when its contents are correct.
- `solution/solve.sh` is the reference solution.
- `task.toml` names the task and declares its resource requirements.

## Run

- Check the task with its reference solution. The oracle plays `solution/` through the verifier and needs no model:

```bash
gym dataset validate cookbook/create-tasks/hello_world --sandbox docker
```

- Run an agent on it:

```bash
gym eval run cookbook/create-tasks/hello_world --agent opencode_agent --sandbox docker \
  --model-type openai_model --model gpt-6.1-sol --model-url https://api.openai.com/v1 \
  --model-api-key "$OPENAI_API_KEY"
```

- The command uses OpenCode (`opencode_agent`; the short name `opencode` matches two harnesses and is refused) because it works with files and tools in the task sandbox and leaves the model choice to you.
- OpenCode runs inside the sandbox and calls Gym's model server on the host, which calls the endpoint `--model-url` names. So the sandbox must reach the Gym host, and the host must reach that endpoint.
- The command calls OpenAI's `gpt-6.1-sol` with the API key in `OPENAI_API_KEY`. For any other OpenAI-compatible endpoint, set `--model`, `--model-url` (its base URL) and `--model-api-key`.
- OpenCode asks for up to 131,072 output tokens per model call. If your model allows fewer (gpt-4.1 allows 32,768 and GPT-5 128,000), add `--max-output-tokens <n>` within its cap, such as `--max-output-tokens 16384`, or the endpoint refuses every request.
- Docker is a simple local sandbox. On a cluster, pass `--sandbox opensandbox` instead.

## Check the result

- `gym dataset validate` ends with one line per task. The task passed when its line reads `hello_world [repeat 0]`, `oracle solved` and reward `1.0`; the command then exits 0.
- Results land in `results/harbor/validation/hello_world/` for validate and `results/harbor/hello_world/` for the agent run.
- In either folder, `rollouts_run_summary.json` lists each task's `status` and `reward`, and the paths of its verifier logs, where `reward.txt` and `test-stdout.txt` show what `tests/test.sh` wrote.

## Adapt it

- Copy the folder and rename the task in `task.toml`.
- Change `instruction.md`, `tests/test.sh` and `solution/solve.sh` together, so the reference solution still scores 1.
- Add the tools your task needs to `environment/Dockerfile`.
- Rerun `gym dataset validate` on your copy after each change; every task should still read `oracle solved` and `1.0`.
- Next, pick the goal that fits. Each links to its section of the [cookbook index](../../README.md):
  - Create more tasks and verifiers: [Dataset](../dataset/README.md), [MCP Tool](../mcp_tool/README.md), [Python Verifier](../python_verifier/README.md), [Shared Verifier](../shared_verifier/README.md), [Parameterized Tasks](../parameterized_tasks/README.md).
  - [Run an evaluation](../../README.md#run-an-evaluation) of an agent or model on existing tasks.
  - [Analyze failures and compare results](../../README.md#analyze-failures-and-compare-results), such as why an agent failed a task or how two versions of your agent differ.
  - [Optimize an agent](../../README.md#optimize-an-agent) without training.
  - [Train a model](../../README.md#train-a-model).
