# MCP Tool

## What it shows

- A task that ships its own tool: an MCP server the task declares, which the agent must call to solve it.
- A verifier that checks the tool was called, not only that its answer was saved.

## When to use it

- Use it when the agent needs a tool it does not have built in, such as an API stand-in or a domain lookup, and you do not want to change the agent.
- When shell commands and files in the sandbox are enough, skip the MCP server and start from [Hello World](../hello_world/README.md) instead.

## How it works

- A task can declare the tools it requires through the Model Context Protocol (MCP), a standard way to describe and connect them.
- NeMo Gym refuses each episode to an agent that cannot provide those tools, rather than run it without them.
- The server here runs over `stdio` inside the sandbox, so the agent harness must start it there.
- For task, software environment, sandbox, verifier, and reward, see [Terms used in these examples](../hello_world/README.md#terms-used-in-these-examples).

## Files

- `task.toml` declares the `hello-tools` MCP server as a task requirement.
- `environment/tools/server.py` implements a `get_greeting` tool and logs each call to `/logs/agent/hello-tools-calls.jsonl`.
- `environment/Dockerfile` installs the server and its dependencies in the task environment.
- `instruction.md` asks the agent to use the tool and save its result.
- `tests/test.sh` checks that the server logged a `get_greeting` call for `NeMo Gym` and that its greeting was saved, so an agent that only writes the greeting scores 0. The log shows that the tool ran; it does not stop an agent that writes the log itself.
- `solution/solve.sh` calls the tool over MCP, as an agent would, and saves the greeting.

## Run

- Check the task with its reference solution. The oracle plays `solution/` through the verifier and needs no model:

```bash
gym dataset validate cookbook/create-tasks/mcp_tool --sandbox docker
```

- Run an agent on it:

```bash
gym eval run cookbook/create-tasks/mcp_tool --agent miniswe_sandboxed_agent --sandbox docker \
  --model-type openai_model --model gpt-6.1-sol --model-url https://api.openai.com/v1 \
  --model-api-key "$OPENAI_API_KEY"
```

- The command uses mini-SWE because it starts the task's `stdio` MCP server inside the sandbox. A harness that does not, such as OpenCode, is refused this task.
- The command calls OpenAI's `gpt-6.1-sol` with the API key in `OPENAI_API_KEY`. For any other OpenAI-compatible endpoint, set `--model`, `--model-url` (its base URL) and `--model-api-key`.
- Docker is a simple local sandbox. On a cluster, pass `--sandbox opensandbox` instead, and set `builds.repository` to a registry the sandboxes can pull from, because this task's Dockerfile needs a build (see "Harbor image builds" in `fern/versions/latest/pages/reference/configuration.mdx`).

## Check the result

- `gym dataset validate` ends with one line per task:

```text
task_id	status	reward	verify_s	network
mcp_tool [repeat 0]	oracle solved	1.0	1.2	public
```

- Each task passed when its line reads `oracle solved` and reward `1.0`; the command then exits 0.
- Results land in `results/harbor/validation/mcp_tool/` for validate and `results/harbor/mcp_tool/` for the agent run.
- In either folder, `rollouts_run_summary.json` lists each task's `status` and `reward`, and the paths of its verifier logs, where `reward.txt` and `test-stdout.txt` show what `tests/test.sh` wrote. `test-stdout.txt` also lists the `get_greeting` calls the server logged.

## Adapt it

- Copy the folder and rename the task in `task.toml`.
- Replace `get_greeting` in `environment/tools/server.py` with your tools, and keep the server's entry in `task.toml` in step with how `environment/Dockerfile` installs it.
- Keep logging each call, and have `tests/test.sh` check the log, if the score should depend on the agent using the tool.
- Update `solution/solve.sh` to call your tools over MCP, and rerun `gym dataset validate` on your copy; it should still read `oracle solved` and `1.0`.
