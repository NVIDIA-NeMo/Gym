# SWE tool-swap resources server

Trains and tests a policy on a change of agent harness in the middle of a software-engineering task. Each row holds a
history made with harness A's tools (A's calls and their outputs), then offers harness B's system message and B's
tools. The policy continues under B in the same task sandbox. A policy that keeps calling A's tools, or tools neither
harness offers, gets B's own error back, as the real harness would answer.

The server mixes into an existing SWE resources server, so the task, its sandbox, anti-cheating and the grade are that
server's own. One entry file per dataset:

| entry | dataset | config |
| --- | --- | --- |
| `r2e_gym.py` | [`r2e_gym`](../r2e_gym/README.md) | `configs/swe_toolswap_r2e_gym.yaml` |
| `swemer_v1.py` | [`swemer_v1`](../swemer_v1/README.md) | `configs/swe_toolswap_swemer_v1.yaml` |

## How an episode runs

The unchanged `simple_agent` runs the episode through its `/run` route, relayed by the `legacy_agent` environment
server. With no `tools` of its own, `simple_agent` posts every tool call to this server.

1. Seed: the SWE server starts the task sandbox. When the row sets `replay`, A's history ends after edits: A's recorded
   calls run again in the fresh sandbox with A's executors (`replay.py`), so the files match the history. Calls that
   only read, plan or run tests are skipped.
2. Tools: `POST /{tool_name}` runs the call with B's executor (`harness_tools.py`) in the session's sandbox. A name B
   does not offer gets B's unknown-tool reply and runs nothing.
3. Verify: the SWE server's grade is the reward. If the replay did not reproduce A's recorded results (a call that
   succeeded for A failed here, or the other way round), the rollout is masked with `failure_kind`
   `swe_toolswap:replay_mismatch`; the grade is kept.

The policy sees A's recorded outputs, never the replay's.

## Rows

A row is a row of the underlying dataset (for `r2e_gym`, an R2E-Gym-Subset task) whose `responses_create_params` holds:

- `input`: B's system message, the task's user message, then A's history as `function_call` and
  `function_call_output` items;
- `tools`: B's tools;
- `metadata.toolswap`: a JSON string with `profile_a`, `profile_b` and `replay` (true when A's history ends after
  edits). `profile_a` is required only with `replay`.

| profile | tools |
| --- | --- |
| `claude_code` | `Bash`, `Read`, `Edit`, `Write`, `Glob`, `Grep` |
| `codex` | `exec_command` (a whole-command `apply_patch` heredoc edits files), `update_plan`, `write_stdin` |
| `kilocode`, `opencode` | `bash`, `read`, `edit`, `write`, `glob`, `grep`, `todowrite` |
| `pi` | `read`, `bash`, `edit` (`edits` list), `write` |
| `mini_swe` | `bash` |
| `hermes` | `terminal` |

An offered tool that a profile cannot run answers that it is not available in this environment. Every command runs to
completion, so Codex's `write_stdin` finds no session.

`data/example.jsonl` holds five R2E-Gym-Subset tasks (the five rows of `../r2e_gym/data/example.jsonl`) with
hand-written A histories of one or two calls, two of them with `replay`. The file text in the histories is the
pre-fix text of each task's golden-patch hunk, so the recorded outputs match the task image.

## Unoffered tool calls

The reward does not depend on which tools the policy called. The verify response reports the calls a trainer may want to
shape, from the reply's `response.output` and the row's `tools`:

| field | meaning |
| --- | --- |
| `tool_call_count` | `function_call` items in `response.output` |
| `tool_not_offered_count` | calls whose name matches no offered function tool (exact, case-sensitive match) |
| `argument_not_offered_count` | calls to an offered tool that pass argument names its `parameters.properties` do not declare |
| `unoffered_tool_calls` | one entry per such call: `output_index` (position in `response.output`), `call_id`, `name`, `reason` (`tool_not_offered` or `argument_not_offered`) and, for `argument_not_offered`, the undeclared `arguments` |

A tool without `parameters.properties` accepts any argument, and a call whose arguments are not a JSON object is not
reported (its tool answers with an error). `simple_agent`'s `/run` reply keeps these fields, so they reach a trainer
in the rollout row. A trainer can map each `output_index` to the model call that produced it and adjust that turn's
advantage; the counts also appear in the aggregate metrics.

## Running

```bash
CONFIGS="nemo_gym/sandbox/providers/docker/configs/docker.yaml,\
responses_api_models/vllm_model/configs/vllm_model.yaml,\
resources_servers/swe_toolswap/configs/swe_toolswap_r2e_gym.yaml"
gym env start "+config_paths=[$CONFIGS]"
# in a second terminal
gym eval run --no-serve "+config_paths=[$CONFIGS]" \
    --input resources_servers/swe_toolswap/data/example.jsonl --output results/swe_toolswap_example.jsonl
```

Any sandbox provider config works (each binds the name `sandbox` the server config uses); the checks for this server
ran on OpenSandbox.

Limits:

- Only the agent `/run` path is supported: the seed reads the row's `responses_create_params`.
- Replay decides from the command which shell calls change files; a replay that does not match is masked, not failed.
- The profiles follow each harness's tool names and output text (sources and revisions in the header of
  `harness_tools.py`), but do not reproduce every detail. For example, OpenCode's `read` always ends with the total line
  count where OpenCode shows a continuation hint for a partial read, and `kilocode` shares OpenCode's unknown-tool text.

## Tests

```bash
gym env test --resources-server swe_toolswap
```

## Licensing

Code: Apache-2.0. Example tasks: R2E-Gym-Subset (the R2E-Gym project is MIT; the dataset card names no license of its
own). The A histories, B system message and B tool descriptions in `data/example.jsonl` were written for this server.
