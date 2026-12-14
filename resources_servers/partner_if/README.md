# Partner IF

Scores instruction following (IF) against per-task rubrics. Each rubric item names a
verifier: the shared LLM judge (`llm_judge_v1`) or a code check. The judge cites line
ranges from the evidence it is shown; the server checks them and records the quoted text.

## Data format

Each row has `responses_create_params` and `verifier_metadata.partner_if`, a
`GradingContract` (see `task_data.py`):

- `task_id`, `origin`, `source`, `rubric_version`, `data_kind`, `audit_signoff`.
- `evidence_mode`: `text_response` (default), `frozen_tool_history` (recorded tool calls
  and results in `input`; the new reply is text), `tool_call_response` (grades the new
  response, including tool calls, without running them) or `live_agent` (needs an
  adapter, below).
- `rubrics`: items with `id`, `constraint`, `verifier` (`{"id": ..., "params": {...}}`),
  `dimension` (`if`, the default, or `completion`) and optional `depends_on`. Optional
  `category`, `guidance` and `provenance` are shown to the judge; `taxonomy` and
  `analogues` are not.
- `prerequisites`: optional unscored items that `depends_on` can reference.

`verifier_metadata.curation`, any JSON object, is optional; it is kept but never read.

Built-in verifiers: `llm_judge_v1` (optional `artifacts`: the captured artifacts an item
needs; omit it to require all), `text_contains_v1` (`source`: `answer` or
`artifact:<name>`; `literal`) and `text_no_uuid_v1` (fails if the answer or any assistant
message contains a UUID; tool calls, tool results and context are not checked).

`single_advertised_tool_call_v1` takes no parameters and requires exactly one new
function call to a name in the request's advertised function registry, with JSON-object
arguments satisfying that function's parameter schema. Use `tool_call_response` to
grade an unexecuted next call. Supplied history stays context; prose and reasoning
mentions do not count as calls. No call, multiple calls, an unlisted name, or malformed
arguments fail. Python syntax, `await` usage and execution are not assessed. An invalid
or missing registry, unresolved schema reference, or incomplete trajectory is
unscorable. Schema references are resolved locally without network retrieval. This
checker measures the one-call reproduction contract, not every IF-TOOLGROUND scenario.
Every advertised schema is checked before scoring, including uncalled functions
and unused schema branches. Reference-shaped values inside instance data such as
`const`, `default`, or `examples` are not treated as schema references.

The fixed output checks in `fixed_checks.py` take no parameters. They parse the answer as
CommonMark with `markdown-it-py`, so code blocks, code spans and quotes don't count as the
answer's own structure:

- `scratchpad_comments_v1`: at least one scratchpad wrapped exactly as
  `<!-- [scratchpad_start] … [scratchpad_end] -->`, paired, not nested and not in code.
- `review_sections_v1`: the top-level H2 sections "Automated change summary", "Changes to
  exported or public declarations" and "Dependency manifest review", in that order.
- `max_100_words_v1`: at most 100 words; citation markers such as `[web:1]` don't count.
- `short_headings_v1`: every heading has at most 5 words, counted the same way.
- `headed_section_v1`: at least one H2 or H3 heading with content under it.
- `max_five_sections_v1`: at most 5 top-level sections, counting an introduction.
- `no_plan_tool_v1`: no call to the `plan--draft` tool.
- `made_project_edits_v1`: the environment's `project_edits` artifact lists at least one
  successful edit.

## Scoring

- `reward` is 1 when every IF item passes; `if_result` reports `passed` and `total`.
- Completion items are reported in `grading_result.dimensions` and never change the reward.
- A missing or truncated answer fails every item without a judge call: reward 0, unmasked,
  with `failure_kind` `partner_if:no_answer` or `partner_if:truncated`. This covers a
  blank reply, a reply with only reasoning or no output (including Simple Agent's
  `empty_output` and `incomplete_reasoning` replies), a tool call in `text_response` or
  `frozen_tool_history` mode, a reply cut off by the output-token cap, and a mock-tool
  episode that ends without the final answer its backend requires.
- A failed judge call raises out of `/verify` into Gym's judge failsafe: the row is masked
  with `failure_kind: judge_failed`, written to the failures file
  (`<output>_failures.jsonl`) and retried on resume. `gym eval reverify
  --judge-failed-only` can recover it, except a `live_agent` row, whose evidence is not
  in the row. For the same reason, the servers that grade `live_agent` rows (the mock-tool
  and SWE servers, and this server with `accept_verification_input: true`) report reverify
  mode `unsupported`, so a full `gym eval reverify` refuses them without `--force`.
- These rollouts are masked (`mask_sample: true`), and `failure_reason` gives the reason
  of the first item that could not be scored or, for a row masked as a whole (such as an
  unsigned contract, unsupported input or output, a missing `verification_input` or a
  provider error), the row's own reason:
  - `judge_unparseable` (Gym's kind): the judge replied twice, and both replies are incomplete or
    fail the verdict protocol or validation for an item that gates reward. A reply that fails is
    asked for again once, and the row keeps it, with its reason, in `judge_rejected_responses`.
    Unknown keys inside a reference are dropped rather than rejected;
  - `partner_if:unscorable`: an IF item, or a prerequisite an IF item depends on, is
    unscorable: a capture the item needs is
    missing or failed, a live agent's trajectory is incomplete or does not match its tool
    receipts, or an item it depends on is unscorable. On this server's `/verify`, also a
    provider error or another incomplete reply, and input or output its mode does not
    support, including hidden context (`previous_response_id`, `conversation`, `prompt`),
    and a `live_agent` row whose `verification_input` is missing or was captured from
    other input;
  - `partner_if:evidence_too_large`: an artifact over 1,000,000 characters, for the items
    that need it, or a judge input over `judge_max_input_chars` characters: the serialized
    rubrics and evidence of the items the judge grades, with only the artifacts they need;
  - `partner_if:tool_backend_failed`: a mock-tool backend failed to run a call (a backend error, or a sandbox
    or runner that stopped answering), so the environment failed rather than the model;
  - `partner_if:unsigned_contract`: a contract with `audit_signoff: false` on a server
    without `allow_provisional_rubrics: true`. With it, the contract is scored and marked
    `provisional`.
- A mock-tool backend that requires no final answer grades a reply cut off by the
  output-token cap on the tool exchanges completed before it.
- Metrics: `all_if_pass` and `if_partial` (the passed fraction of IF items), overall and
  per `origin`. Masked rollouts are left out of them and counted under `coverage/*`;
  rows in the failures file are left out entirely.

Key config fields: `judge_model_server`, `judge_responses_create_params` (8192 output
tokens, temperature 0), `judge_max_concurrency` (8), `judge_max_input_chars` (1,000,000;
size it to the judge's context window), `allow_provisional_rubrics` (false) and
`task_check_modules` ([]). The SWE server defaults to 32768 output tokens and a
concurrency of 2.

The sandboxed mock-tool server's `sandbox_config` takes Gym's `SandboxConfig` settings (`ttl_s`, 3600 here and
never unset, `ready_timeout_s`, `resources`, `env`, `metadata`, `provider_options`) plus `image` (any Python 3 image;
`python:3.13-slim`), `network`, `package_index_url` (`https://pypi.org/simple`), `package_index_egress`
(`https://pypi.org`, `https://files.pythonhosted.org`), `install_timeout_s` (300), `runner_timeout_s` (60, until
the backend has loaded) and `call_timeout_s` (60, each request to the runner). `network` is one of:

- `package_index` (default): egress only to the hosts of `package_index_egress`; the pins are installed with
  `pip --only-binary=:all:` from `package_index_url`;
- `none`: no egress; nothing is installed, so the image must already have the pinned versions, which the runner
  checks;
- `provider_default`: no policy from this server, for a provider without network policies, such as local Docker.

`package_index` and `none` need OpenSandbox's network policies and fail at startup on any other provider.
The server reaches each runner through the provider's endpoint with the provider's own TLS setting (OpenSandbox's
`connection.tls_verify`), so a deployment with a self-signed certificate works as it does for the provider.
Running the sandboxed mode outside `gym` needs Gym's `sandbox` extra (`uv sync --extra dev --extra sandbox`).

## Task-specific checks and live agents

- `task_check_modules`: importable modules whose `CHECKERS` dict maps verifier IDs to
  `checks.Checker` objects, usually `checks.fixed(fn)`. They are registered at startup
  and cannot redefine a registered ID.
- `mock_tools_app.py` serves each task's tools from a `ToolBackend` (`tool_backend.py`), in one of two modes:
  - In-process: `backend: module:Class` serves every task in `tasks_path` over `fixture_path`. The server fails
    at startup when a task advertises a tool the backend does not serve or names a verifier that does not
    resolve. `configs/mock_tools.yaml` runs the example `example_tools.NotesBackend` on
    `data/mock_tools_example.jsonl`.
  - Sandboxed: with `sandbox_provider` (a Gym sandbox provider config, such as OpenSandbox's), each row brings
    its own backend, which runs in a fresh sandbox for every rollout, so tasks with different backends share one
    server. The row's `tool_backend` holds `entrypoint` (`module:Class`), `files` (UTF-8 text by relative path),
    `fixture` (one of `files`, passed to the class) and `requirements` (exact `name==version` pins). It sits
    outside `responses_create_params`, so the actor never sees it. The sandbox gets only the bundle, a
    standard-library runner (`tool_runner.py`) and the row's `responses_create_params`, never its rubrics or
    contract. Each seed starts a sandbox, installs the pins, starts the runner and checks that the backend serves
    every tool the task advertises (HTTP 422 if not). Close, retire and shutdown stop the sandbox, and
    `sandbox_config.ttl_s` is the backstop. `configs/mock_tools_sandboxed.yaml` runs the example backend this
    way on `data/mock_tools_sandboxed_example.jsonl`.

  In both modes a backend raises `tool_backend.ToolCallError` for the model's mistakes: the model sees
  `{"error": ...}` and the call is graded. Any other failure is the environment's: the model sees only
  `Internal Server Error`, the call leaves no receipt, and the rollout is masked as
  `partner_if:tool_backend_failed`. The verify response adds `tool_calls`, `environment_receipts` (the
  backend's records) and, in sandboxed mode, `tool_sandbox_id`. Episodes live in the server's memory, so it
  requires `num_workers: 1`.
- `swe_app.py` runs a `live_agent` episode with OpenCode (`opencode_agent`) in the row's Scale-SWE sandbox:
  - An Environment Server seeds each rollout. The server starts the row's image and runs the row's
    `pre_commands`, which also set up the agent's harness, such as OpenCode's system prompt. It then runs
    Scale-SWE's own setup (git, anti-cheat, committer identity) and hands the sandbox to the agent as
    `sandbox_access`. A failed setup step stops the sandbox and fails the seed, since that sandbox does not hold
    the task its contract grades.
  - The contract carries the judge's copies of what the harness gives the actor: `actor_system_prompt`, which is
    required, and `tool_description_additions`, by tool ID. A contract without the prompt, or one that is not
    `live_agent`, is refused with HTTP 422 at seed and at verify.
  - The judge sees every public message and tool call in order, with the arguments in full, and the tool outputs,
    never reasoning. A tool output longer than `TOOL_OUTPUT_LIMIT` (500 characters) keeps its first and last 250,
    with a `[… N characters omitted …]` marker between them, so that a long agent run fits the judge's input. The
    answer is the agent's final message.
  - Verify extracts the actor's patch, stops its sandbox and runs Scale-SWE's native tests as a diagnostic, kept
    in `task_outcome`. That takes up to two more sandboxes of up to `evaluation_timeout` (1200 s) each, since an
    inconclusive result is retried once on a fresh sandbox. The native verdict never changes the reward.
  - A run `opencode_agent` reports as `completed` is graded. One whose last reply was cut off at the output-token
    limit (`incomplete` with `incomplete_details.reason: max_output_tokens`) fails every item as
    `partner_if:truncated`, without a judge call. With `benchmarks/partner_if/config.yaml`, whose policy model server
    sets no output cap, that is a reply that ran out of a vLLM endpoint's context window. Another `incomplete` run,
    such as one its deadline stopped, or one that broke (`failed`) is masked as `partner_if:unscorable`.
  - Close, retire and shutdown stop any sandbox that verify did not, and `sandbox_config.ttl_s` is the backstop.
    Sandboxes live in the server's memory, so it requires `num_workers: 1`.
  - `VERIFIER_FIXTURE` grades `tests/swe_verifier_cases.jsonl` through `grade_if`, without the native tests.
    `configs/swe.yaml` validates, but it runs only with a sandbox provider and Scale-SWE rows that carry such a
    contract, which Gym does not ship. OpenCode calls the model from inside the sandbox, so run it with
    `++use_absolute_ip=true`.
- An agent that runs a `live_agent` episode itself sends what it captured to this server's
  `/verify` as `verification_input` (`native_evidence.LiveAgentCapture`: the input the
  actor was given, its documents and artifact capture receipts). With
  `accept_verification_input: true`, the server grades it with the response's visible
  trajectory; rows never carry it.
- `recorded_context_app.py` implements the Gymnasium Resources API for frozen
  recorded-context tasks. Gym's stock `gymnasium_agent` uses `/reset` and `/step`;
  optional `/close` handles cancellation. This implementation owns simulator state,
  Explore, shared semantic judging, six parent turns and an eight-call policy budget.
  It stops at the first decisive ordering result and masks technical exclusions.
  The dispatcher retains its canonical terminal report, including terminal tool outputs,
  full fresh usage and verifier history. There is no private review endpoint or disk
  receipt protocol. Sessions are in memory and interrupted process-level runs restart.
  See `benchmarks/partner_if/recorded-context.md` for inputs, scoring and release status.
- `responses_api_agents/partner_if_dispatcher` routes each task of a mixed benchmark to
  its environment; its config runs both examples below under one score.

Relative paths in these configs resolve under `--search-dir` / `NEMO_GYM_EXTRA_ROOTS`
first, then the working directory, then the Gym root.

## Usage

```bash
gym env start --resources-server partner_if \
    +policy_base_url=... +policy_api_key=... +policy_model_name=... \
    +judge_base_url=... +judge_api_key=... +judge_model_name=...

gym eval run --no-serve --agent partner_if_simple_agent \
    --input resources_servers/partner_if/data/example.jsonl \
    --output partner_if_rollouts.jsonl
```

`configs/partner_if.yaml` includes the `openai_model` policy server. `data/example.jsonl`
holds five synthetic examples. `configs/verifier.yaml` starts only the server and its
judge, for `gym eval reverify` of rows that are not `live_agent`. For the mock-tool
example, use `--resources-server partner_if/mock_tools`, `--agent
partner_if_mock_tools_simple_agent` and `data/mock_tools_example.jsonl`.
`data/example_rollouts.jsonl` and `data/mock_tools_example_rollouts.jsonl` are rollouts of
the two examples, with GLM 5.3 (`nvidia/zai-org/glm-5.3`) as the policy and the judge.

## Testing

```bash
gym env test --resources-server partner_if
```

# Licensing information
Code: Apache 2.0
Data: Apache 2.0

Dependencies
- nemo_gym: Apache 2.0

## Prime child repository episodes

`prime_app.py` owns a sandbox containing a pinned repository and supplies it to
Prime's SDK child entrypoint. The agent closes and the supervisor confirms termination
before verification reads its capture. A successful native IPython tool result must
contain a parent-send receipt whose ID also appears in the receiving controller's
delivery log. Only those delivered messages become `artifact:parent_reports`; the
unscored delivery prerequisite reads `artifact:parent_send`. Drafts and final chat
text do not count as delivery. The shared verifier registry, rubric judge, receipt
format, and IF aggregation then apply unchanged.

A complete run or exhausted turn budget without delivery is a scored failure.
Missing captures, provider errors without delivery evidence, and judge errors are
unscorable. This server reports reverify unsupported because its sandbox capture
is not in the registry row. Its resource sessions are process-local and restart on
checkpoint recovery; they cannot resume a partially executed child.
