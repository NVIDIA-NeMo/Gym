# SWE tool-swap resources server

Trains and tests a policy on a change of agent harness in the middle of a software-engineering task. Each row holds a
history made with harness A's tools (A's calls and their outputs), then offers harness B's system message and B's
tools. The policy continues under B in the same task sandbox. A call to a tool B does not offer gets B's own error.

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

## How an episode runs

The unchanged `simple_agent` runs the episode under `single_agent_turn_legacy` and posts every tool call to this
server. The seed lends it no sandbox, so its loop runs in its own process.

1. Seed: the SWE server starts the task sandbox. When the row sets `replay` (A's history ends after edits), A's calls
   that change files run again with A's executors (`replay.py`), so the sandbox matches the history. A commit A made is
   undone with `git reset --soft`, so A's changes stay in the working tree the grade diffs.
2. Tools: `POST /{tool_name}` runs the call with B's executor (`harness_tools.py`). A name B does not offer gets B's
   unknown-tool reply and runs nothing. A tool error carries the `X-NeMo-Gym-Tool-Error: true` header.
3. Verify: the reward is the SWE server's grade. The rollout is masked (the cause in `failure_reason`, the grade
   kept) with `failure_kind` `swe_toolswap:replay_mismatch` when a replayed call did not succeed or fail as A's
   recorded output says, and `swe_toolswap:bad_row` when the row's tool-swap fields cannot be used. Neither fails the
   seed.

The verify response also counts the reply's tool calls. They are metrics; the reward does not use them, and any
per-turn shaping of these calls is left to the trainer.

| field | counts calls |
| --- | --- |
| `tool_calls_total` | all `function_call` items in `response.output` |
| `unknown_tool_calls_total` | whose name matches no function tool of the row (exact match) |
| `unknown_argument_calls_total` | to an offered tool, with an argument name its schema does not declare; a schema without properties, or that sets `additionalProperties` to a value other than false, takes any name (no `additionalProperties` takes only the declared names) |

## Rows

A row is a row of the underlying dataset whose `responses_create_params` holds:

- `input`: B's system message, the task's user message, then A's history as `function_call` and
  `function_call_output` items;
- `tools`: B's tools;
- `metadata.toolswap`: a JSON string with `profile_a`, `profile_b` and `replay`; `profile_a` is required only with
  `replay`.

| profile | tools it runs |
| --- | --- |
| `claude_code` | `Bash`, `Read`, `Edit`, `Write`, `Glob`, `Grep` |
| `codex` | `exec_command` (including `apply_patch` heredocs), `update_plan`, `write_stdin` |
| `kilocode`, `opencode` | `bash`, `read`, `edit`, `write`, `glob`, `grep`, `todowrite` |
| `pi` | `read`, `bash`, `edit`, `write` |
| `mini_swe` | `bash` |
| `hermes` | `terminal` |

`scripts/validate_rows.py` checks rows before a run (rows without `agent_ref`, such as collated ones, need
`--dataset <dataset>`):

```bash
python resources_servers/swe_toolswap/scripts/validate_rows.py resources_servers/swe_toolswap/data/example.jsonl
```

`data/example.jsonl` holds five R2E-Gym-Subset tasks with hand-written A histories, two of them with `replay`;
`data/example_rollouts.jsonl` holds one rollout of each, made with an open-weights model.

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

## Limits

- The seed needs the row's `responses_create_params`, which the Environment Server sends with the task.
- Replay decides from the command which shell calls change files and skips tests; what it cannot reproduce (a command
  that timed out, ran in the background or was fed input, a tool A's profile cannot run) masks the rollout.
- After a replayed commit, B sees A's changes staged, not committed.
- The profiles follow each harness's public source (revisions in the header of `harness_tools.py`). Claude Code's
  success and validation texts are not public, so they are this server's own wording.
- Approximations: Claude Code's `Grep` and OpenCode's `grep` run ripgrep when the sandbox has it; otherwise `grep -P`
  (`grep -E` where `-P` is missing, without `\d`-style classes), which does not honor `.gitignore` and accepts
  lookarounds and backreferences that ripgrep refuses. `Grep`'s `glob` and `type` together select files matching
  either. Glob tools list files with GNU `find -regex` (`.gitignore` is not honored, results sorted by name).
  OpenCode's and Kilo Code's `edit` match exactly; Claude Code's `Grep` has no `multiline`; background processes are
  not available; a file over 10 MiB is not read.

## Tests

```bash
gym env test --resources-server swe_toolswap
```

## Licensing

Code: Apache-2.0. Example tasks: R2E-Gym-Subset (the R2E-Gym project is MIT; the dataset card names no license of its
own). The A histories, B system message and B tool descriptions in `data/example.jsonl` were written for this server.
