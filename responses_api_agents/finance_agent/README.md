# Description

Multi-turn tool-calling loop shared by finance research benchmarks. Server instances configure it;
the loop itself has no benchmark-specific branches.

| Instance | Config | Resource server |
|----------|--------|-----------------|
| `finance_agent` | `resources_servers/finance_sec_search/configs/finance_sec_search.yaml` | SEC filing search (also the training path) |
| `finance_agent_v2` | `resources_servers/finance_agent_v2/configs/finance_agent_v2.yaml` | Vals finance-agent-v2 tools |
| `big_finance` | `resources_servers/big_finance/configs/big_finance.yaml` | BigFinanceBench example fixture |
| `big_finance_benchmark_agent` | `benchmarks/big_finance/config.yaml` | BigFinanceBench tools and verifier |

Three fields have no default, so each instance states its own policy:

| Field | `finance_agent` | `finance_agent_v2` |
|-------|-----------------|--------------------|
| `no_tool_call_nudge` | `Continue.` | names `submit_final_result` |
| `max_time_seconds` | `null` (turn-bounded) | `7200` |
| `abort_on_tool_error_types` | `[]` (every tool error is fed back) | `[RetryExhaustedError]` |

`continue_if_not_tool_call` defaults to `true` in the agent (eval keeps nudging).
GRPO sets `false` in the NVFlow overlay so training does not inject a synthetic
user turn. Shipped yaml does not need to set it.

The v2 values mirror `vals-ai/finance-agent-v2` and are checked against the installed upstream
package by `resources_servers/finance_agent_v2/tests/test_upstream_parity.py`.

Four benchmark-neutral loop policies have compatibility-preserving defaults in the base
config:

| Field | Values | Default |
|-------|--------|---------|
| `prose_only_behavior` | `nudge`: inject `no_tool_call_nudge` after prose; `finish`: end any turn without tool calls, including empty or reasoning-only turns | `nudge` |
| `tool_call_execution` | `sequential`; `concurrent` | `sequential` |
| `tool_error_observation` | `json`: preserve the error payload; `error_prefix`: render `[ERROR] <message>` | `json` |
| `done_tool_requires_success` | Require a successful terminal tool before ending either execution mode | `false` |

The shipped Vals v1/v2 profiles therefore retain their existing nudge and sequential execution
behavior without overrides. A profile whose protocol treats prose as the final answer can select
`finish`. A profile whose tools are independent can select `concurrent`; every call in the turn is
then executed, while `function_call_output` items are appended in the model's original call order.
`done_tool_requires_success` controls whether a failed terminal tool can end the loop in
either mode. Concurrent execution always finishes the complete batch before ending.
Custom overlays should use `done_tool_requires_success` in place of the earlier
`sequential_done_tool_requires_success` key.

Tool failures come back to the model as a tool result so the rollout survives.
Only the request's function tools run, including those declared inside a namespace tool; a call
to any other name, such as the resources server's `verify` or `seed_session`, comes back as a
"does not exist" error without reaching it.
Resources servers can set `x-nemo-gym-tool-error: true` or `false` on tool responses to
identify failures explicitly. Successful response bodies are preserved even when they
contain an `error` field or begin with `[ERROR]`. Responses without this header retain
the legacy JSON error detection. Explicit per-call statuses are saved as a JSON mapping
in response metadata under `tool_call_error_status` for stateless reverification.
Every response
carries `stop_reason` and `steps` in its metadata so a truncated trajectory is distinguishable from
a submitted answer. A `stop_reason` of `error` also records `error_cause`: `model_call_failed`,
`context_overflow` or `tool_aborted`. Prose completion also records `final_model_turn_start` so an empty
final turn cannot reuse earlier analysis as its answer. Context overflow optionally drops the oldest exchange and retries
(`truncate_on_overflow`), which is for eval only — during training the full trajectory has to be
preserved for reward assignment. The agent recognizes an overflow from the engine's sentence in the model call's error
message. `truncate_on_window_cut`, which only FrontierFinance's agent config sets, adds the other ways a full window
shows up: it reads the model server's HTTP error body, where a refusal keeps OpenAI's `context_length_exceeded` code or
the engine's sentence (the first 8 KB is read), and it treats two replies as an overflow. A `vllm_model` policy server
replies with an error only under `propagate_context_overflow_errors: true`. By default it answers a refused call with an
empty `length` reply marked `nemo_gym_context_window_exceeded`, which otherwise ends the episode. vLLM 0.33 and later
refuse only a prompt that alone fills the window: one that leaves less room than `max_output_tokens` gets a reply cut to
that room. The marked reply always counts. A reply stopped for
length before using its budget counts when it is the first in a row, or longer than the one before it: a cap below the
budget set elsewhere drops one exchange each time it cuts a reply after a kept one, and a second cut of the same length
in a row ends the episode. A reply that used its whole budget still ends the episode. Under the setting,
`truncated_exchanges` in the metadata counts the exchanges dropped.

Two opt-in fields cover a resources server that briefly cannot answer `seed_session` or `verify`,
for example a multi-worker server whose session routing answers 502 when it cannot reach the
worker that holds the session:

| Field | Effect | Default |
|-------|--------|---------|
| `resources_server_retries` | Extra attempts at `seed_session` and `verify` on 502, 503 or 504, with backoff of 1s, 2s, 4s, capped at 10s. Both calls must be safe to repeat on that server. | `0` |
| `keep_response_on_verify_failure` | When `verify` still fails, or its reply cannot be read or parsed, return the generated rollout as a masked zero (`masked_verify_failure`), instead of the empty error response a trainer cannot use. A reply lost in transport is first retried against a `STATELESS` verifier (`verify_with_transport_retry`). | `false` |

# Licensing information
Code: Apache 2.0
Data: N/A

Dependencies
- nemo_gym: Apache 2.0
