# btf3_open Resources Server

Serves BTF-3 open's research tools and scores its forecasts. **Evaluation only.** The benchmark, its licence and its
measurement contract are in [`benchmarks/btf3_open/README.md`](../../benchmarks/btf3_open/README.md).

## Tools

`search`, `read_page` and `submit_forecast` run through `futuresearch_btf.Release.call_tool` (`futuresearch-btf`
0.5.4, toolset 3) for the session's question. The reply body is upstream's `ToolResult.text`, exactly what its
reference agent shows a model, and `X-NeMo-Gym-Tool-Error` says whether upstream refused the call.
- Any other tool name also goes through `call_tool`, which answers with upstream's "unknown tool" refusal.
- A closed-book session (`verifier_metadata.closed_book`) is offered only `submit_forecast`, as upstream's is.
- An exception inside `call_tool`, such as a corpus or index fault, comes back with
  `failure_kind: environment_server_failed`, and `/verify` masks the row.

## Episode hooks

The `btf_forecast` Environment Server calls two routes:
- `POST /episode/end_research`: `search` and `read_page` answer with the reference agent's refusal from then on.
- `GET /task_state`: the task has ended once a forecast is accepted. Later tool calls are refused, except a resend of
  the accepted call (same `X-NeMo-Gym-Tool-Call-Id`), which gets the same answer.

These are run-token routes, like `/seed_session`, `/verify` and `/close_session`, and the benchmark configs set
`require_run_token: true`. A model's tool call is posted to `/<tool name>` with the episode's cookies but no run token.
Without the setting, a tool named `seed_session` could open another session, such as a research one in a closed-book
episode, and the agent would adopt its cookie.

## Configuration

| Field | Meaning |
|---|---|
| `release_dir` | The downloaded release, relative to the repository root unless absolute. The benchmark configs set it from `prepare_script_args.release_dir`. Unset, every tool call is an infrastructure failure, which suits only the verifier fixture |
| `research` | Open the corpus index at startup. Preparation builds it; a missing index takes about five minutes to build here |

At startup the server reads the revisions `hf download` recorded (`.cache/huggingface/download/questions.parquet.metadata`
and, for research, `corpus/.cache/huggingface/download/pages.parquet.metadata`). A row that pins a revision is refused
with HTTP 422 when the release records a different one, or none, so a copied release must keep its `.cache` folders.
Rows that pin nothing, such as the made-up fixtures, are not checked. Run one worker: each worker would load the index again.

## Verification

`/verify` is stateless (`ReverifyMode.STATELESS`): a re-verification scores the saved response alone.
- It scores the first `submit_forecast` call whose output is upstream's acceptance, `forecast recorded`, with the
  Brier score against `verifier_metadata.resolution`. The reward is 1 − Brier.
- With no accepted forecast, `forecast_status` is `none` and the reward 0, unmasked.
- It masks the row when the episode was not served in full, unless a forecast was accepted first. That is the case
  when a tool output shows a corpus or index fault or a lost session (a 404 `session_lost` body, as after a restart),
  or when the Environment Server recorded a lost session in the response metadata (`btf_session_lost: "true"`).
- Outputs are matched to calls by `call_id`, oldest first. Searches and reads count only calls that reached the tools.

The metrics are described in the benchmark README. Gym hands the metrics hook only unmasked rollouts, so
`/aggregate_metrics` passes the run's repeat ids in as well: a repeat whose rollouts were all masked still counts its
questions as missing.

## Tests

`tests/made_up_release.py` builds a two-question, three-page release with a made-up canary line, indexed by
`futuresearch-btf` itself; it holds no BTF-3 open data. The tests cover:
- tool replies against upstream's `call_tool` text, and window visibility;
- the episode routes behind the real run-token check (a model-style call of `seed_session`, `verify`, `close_session`,
  `episode/end_research` or `task_state` gets 401);
- resent forecasts, unknown tools and revision checks;
- masking, and scoring of a forecast accepted before a loss;
- the rows' schema (`task_data.py`, which the request models reuse), the preparation's rows, and aggregation through
  Gym's entry point;
- that the benchmark configs match the installed reference agent's turn rule.

## Licensing

- Code: Apache-2.0.
- Data: BTF-3 open is under the BTF Evaluation Licence 1.0, and its corpus pages under their own licences. Neither is
  in this repository. `data/example.jsonl` holds five made-up questions.
- Dependencies: `futuresearch-btf` (Apache-2.0), `tantivy` (MIT).
