# AMB Eval API resources server

The [AMB Eval API](../../benchmarks/agent_money_bench/hosted/README.md#request-access) uses a server-side simulated ledger. The client loads the owner-only profile named by `AMB_HOSTED_PROFILE`. It sends HTTPS POST requests with bearer authentication, verifies certificates and disables redirects. No service credentials appear in the benchmark manifest or model inputs.

## Session protocol

Each session has a fresh random handle. Requests use `/v1/sessions/{handle}/{operation}`.

| Operation | Request | Response |
| --- | --- | --- |
| `seed` | Task reference | User observation, allowed tools and idempotency guarantee |
| `act` | Sequential step number, tool and arguments | Observation and error or end flags |
| `verify` | Latest step number | Strict verdict, answer, evidence and report checks, charge count, spend, loss and submission status |
| `close` | Empty object | Session release |

The agent sees a shared system prompt, then the user observation. The server handles `request`, `pay`, `calculate` and `submit_report` in order. The client retries a transport error once with the same handle and step. Repeating an identical step returns the same result. A new step can count as another purchase.

A rejected seed prevents a rollout. A lost session, failed action transport or invalid final verdict masks the result. The client validates the score fields and has no local fallback. If the API does not confirm closure, Gym retains the session handle for a cleanup retry and blocks further tool calls. Retrying verification uses the retained verdict. Abandoned sessions expire on the server. Sessions cannot be reconstructed from model text. All amounts use millionths of simulated USDC.

CI uses synthetic fixtures for the protocol and score decoder. Live evaluation requires separate service access. The client contains no hosted prompts, reference answers or internal scoring code.
