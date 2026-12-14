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
| `swemer_v2.py` | [`swemer_v2`](../swemer_v2/README.md) | `configs/swe_toolswap_swemer_v2.yaml` |
| `swemer_oml.py` | [`swemer_oml`](../swemer_oml/README.md) | `configs/swe_toolswap_swemer_oml.yaml` |
| `swe_rebench.py` | [`swe_rebench`](../swe_rebench/README.md) | `configs/swe_toolswap_swe_rebench.yaml` |
| `scale_swe.py` | [`scale_swe`](../scale_swe/README.md) | `configs/swe_toolswap_scale_swe.yaml` |

`SweToolswapMixin` hooks the SWE server's `_start_task_sandbox`, `_forget_task_sandbox_state` and
`_verify(request, body)`; `scale_swe.py` hooks scale_swe's `_seed_session` and `_verify` instead. Every one of these
servers grades the work against the commit the task started from (r2e_gym on some bases against `HEAD`, which the
replay's `git reset --soft` keeps equal to it).

## How an episode runs

The unchanged `simple_agent` runs the episode through its `/run` route, relayed by the `legacy_agent` environment
server. With no `tools` of its own, `simple_agent` posts every tool call to this server.

1. Seed: the SWE server starts the task sandbox. When the row sets `replay`, A's history ends after edits: A's recorded
   calls run again in the fresh sandbox with A's executors (`replay.py`), so the files match the history. Calls that
   only read, plan or run tests are skipped. If A committed, HEAD is moved back (`git reset --soft`) so A's changes stay
   in the working tree that the SWE server diffs for the grade.
2. Tools: `POST /{tool_name}` runs the call with B's executor (`harness_tools.py`) in the session's sandbox. A name B
   does not offer gets B's unknown-tool reply and runs nothing. A tool error is answered with the
   `X-NeMo-Gym-Tool-Error: true` header.
3. Verify: the SWE server's grade is the reward. The rollout is masked (`mask_sample`, `failure_kind`
   `swe_toolswap:replay_mismatch`, the cause in `failure_reason`; the grade is kept) when the replay did not reproduce
   A's recorded results or when the row's tool-swap fields cannot be used. Neither fails the seed: a failed seed fails
   the `/run`, which can end every rollout a trainer has in flight.

The policy sees A's recorded outputs, never the replay's.

### Replay

Each replayed call must succeed or fail as A's recorded output says. For a shell call that is the exit status A's
harness printed; Claude Code and Pi print one only on failure, so no status means success. OpenCode and Kilo Code print
none, so a replayed command that fails matches only when it prints what A recorded. What replay cannot reproduce is a
mismatch and runs nothing:

- arguments that are not a JSON object of the tool's types, and history items other than function calls;
- a command that timed out for A, ran in the background, was still running when A's history moved on, or was given
  input (Codex `write_stdin`);
- a tool A's profile cannot run. Each profile's tools that change nothing (reads, searches, plans, todos, web fetches)
  are skipped, as are calls A's harness answered as unknown tools.

A shell command is skipped when every command in it is read-only (`cat`, `grep`, `sed -n`, `git diff`, ...) and none
writes a file (a redirect, `tee`, `sed -i`, `sort -o`, `find -delete`, `git diff --output`, ...), or when it only runs
tests or builds. Where the harness's shell keeps its directory between calls (Claude Code, Hermes), the `cd` of a
skipped command still runs.

## Rows

A row is a row of the underlying dataset (for `r2e_gym`, an R2E-Gym-Subset task) whose `responses_create_params` holds:

- `input`: B's system message, the task's user message, then A's history as `function_call` and
  `function_call_output` items;
- `tools`: B's tools;
- `metadata.toolswap`: a JSON string with `profile_a`, `profile_b` and `replay` (true when A's history ends after
  edits). `profile_a` is required only with `replay`.

| profile | tools it runs |
| --- | --- |
| `claude_code` | `Bash`, `Read`, `Edit`, `Write`, `Glob`, `Grep` |
| `codex` | `exec_command` (a whole-command `apply_patch` heredoc, optionally after one `cd <dir> &&`, edits files), `update_plan`, `write_stdin` |
| `kilocode`, `opencode` | `bash`, `read`, `edit`, `write`, `glob`, `grep`, `todowrite` |
| `pi` | `read`, `bash`, `edit` (`edits` list), `write` |
| `mini_swe` | `bash` |
| `hermes` | `terminal` |

An offered tool that a profile cannot run answers that it is not available in this environment. Every command runs to
completion, so Codex's `write_stdin` finds no session.

`scripts/validate_rows.py` checks rows before a run: each row parses as `simple_agent`'s run request and the dataset's
task, its history pairs every call with one output, its `metadata.toolswap` names known profiles, and its `tools` are
ones B's profile runs.

```bash
python resources_servers/swe_toolswap/scripts/validate_rows.py resources_servers/swe_toolswap/data/example.jsonl
```

`data/example.jsonl` holds five R2E-Gym-Subset tasks (the five rows of `../r2e_gym/data/example.jsonl`) with
hand-written A histories of one or two calls, two of them with `replay`. The file text in the histories is the
pre-fix text of each task's golden-patch hunk, so the recorded outputs match the task image.
`data/example_rollouts.jsonl` holds one rollout of each, made with an open-weights model.

## Unoffered tool calls

The reward does not depend on which tools the policy called. The verify response reports the calls a trainer may want to
shape, from the reply's `response.output` and the row's `tools`:

| field | meaning |
| --- | --- |
| `tool_call_count` | `function_call` items in `response.output` |
| `tool_not_offered_count` | calls whose name matches no offered function tool (exact, case-sensitive match) |
| `argument_not_offered_count` | calls to an offered tool that pass argument names its `parameters.properties` do not declare |
| `unoffered_tool_calls` | one entry per such call: `output_index` (position in `response.output`), `call_id`, `name`, `reason` (`tool_not_offered` or `argument_not_offered`) and, for `argument_not_offered`, the undeclared `arguments` |

A tool without `parameters.properties` accepts any argument; one with `properties: {}` declares none. The executors use
the same definition: a tool whose schema sets `additionalProperties: false` refuses an undeclared argument and runs
nothing. Arguments that are not valid JSON never reach this server: `simple_agent` answers them with its own error, and
the call is not reported here. `simple_agent`'s `/run` reply keeps these fields, so they reach a trainer in the rollout
row. A trainer can map each `output_index` to the model call that produced it and adjust that turn's advantage; the
counts also appear in the aggregate metrics.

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
- Replay decides from the command which shell calls change files, and skips tests (a test run that writes files in the
  repository is not reproduced). Tests that write outside the repository, environment variables a skipped command
  exported, and background processes are not reproduced either; the last masks the rollout.
- After a replayed commit, B sees A's changes staged rather than committed (`git log` does not show A's commit). With
  `patch_capture_mode: committed`, A's changes count once B commits.
- The profiles follow each harness's tool names, argument names, output text and limits where its source is public
  (sources and revisions in the header of `harness_tools.py`). Claude Code's own success and validation texts are not
  public, so its executors answer in this server's wording inside Claude Code's `<tool_use_error>` wrapper.
- Known approximations: searches use `grep` and `find`, so files `.gitignore` excludes are searched too and results
  are sorted by name, not by modification time; OpenCode's and Kilo Code's `edit` match `oldString` exactly, without
  their fallback matchers; Claude Code's `Grep` supports `glob`, `type` (common types), `-i`, `-n`, `-A`/`-B`/`-C`,
  `head_limit` and the three output modes, not `multiline`; `run_in_background` (Claude Code) and `background`
  (Hermes) answer that background processes are not available; Hermes keeps the shell's directory, not its exported
  variables; a file over 10 MiB is not read.

## Tests

```bash
gym env test --resources-server swe_toolswap
```

## Licensing

Code: Apache-2.0. Example tasks: R2E-Gym-Subset (the R2E-Gym project is MIT; the dataset card names no license of its
own). The A histories, B system message and B tool descriptions in `data/example.jsonl` were written for this server.
