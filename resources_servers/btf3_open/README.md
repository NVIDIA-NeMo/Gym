# btf3_open Resources Server

Serves BTF-3 open's research tools and scores its forecasts. The benchmark, its licence and its measurement contract
are in [`benchmarks/btf3_open/README.md`](../../benchmarks/btf3_open/README.md). **Evaluation only.**

## Tools

`search`, `read_page` and `submit_forecast` run through `futuresearch_btf.Release.call_tool` (`futuresearch-btf`
0.5.4, toolset 3) for the question the session was seeded with.
- The reply body is upstream's `ToolResult.text`, exactly what its reference agent shows a model.
  `X-NeMo-Gym-Tool-Error` says whether upstream refused the call.
- A call of any other tool name goes through `call_tool` too, which answers with upstream's "unknown tool" refusal.
- A closed-book session (`verifier_metadata.closed_book`) is offered only `submit_forecast`, as upstream's closed-book
  run is.
- An exception inside `call_tool`, such as a corpus or index fault, comes back with
  `failure_kind: environment_server_failed`, and `/verify` masks the row.

## Episode hooks

The `btf_forecast` Environment Server calls these:
- `POST /episode/end_research` makes `search` and `read_page` answer with the reference agent's refusal for the rest
  of the session.
- `GET /task_state` reports that the task has ended once a forecast has been accepted. Later tool calls are refused,
  except a resend of the accepted call (same `X-NeMo-Gym-Tool-Call-Id`), which gets the same answer.

Both are run-token routes, like `/seed_session`, `/verify` and `/close_session`. The benchmark configs set
`require_run_token: true`, so these routes answer only the run's own servers. A model's tool call is posted to
`/<tool name>` with the episode's cookies but no run token: without the setting, a tool named `seed_session` could open
another session, for example a research one in a closed-book episode, and the agent would adopt its cookie.

## Configuration

| Field | Meaning |
|---|---|
| `release_dir` | The downloaded release, relative to the repository root unless absolute: `questions.parquet`, and for research also `corpus/` with its index. The benchmark configs set it from `prepare_script_args.release_dir`. Unset, every tool call is an infrastructure failure, which suits only the verifier fixture |
| `research` | Open the corpus index at startup. Preparation builds it; a missing index is built here, which takes about five minutes |

At startup the server reads the revisions `hf download` recorded for the release
(`.cache/huggingface/download/questions.parquet.metadata`, and for research
`corpus/.cache/huggingface/download/pages.parquet.metadata`). A row that pins a revision is refused with HTTP 422 when
the release records another revision, or none (a missing or empty record). A copy of the release shared elsewhere
must keep these `.cache` folders. Rows that pin nothing, such as the made-up fixtures, are not checked.
Run one worker: each worker would load the index again.

## Verification

`/verify` is stateless (`ReverifyMode.STATELESS`), so a re-verification scores the saved response alone.
- It scores the first `submit_forecast` call in the response whose output is upstream's acceptance, `forecast
  recorded`, with the Brier score against `verifier_metadata.resolution`. The reward is 1 − Brier.
- With no accepted forecast, `forecast_status` is `none` and the reward 0, unmasked.
- It masks the row when the episode was not served in full:
  - a tool output before the first accepted forecast shows the server could not serve the call: a corpus or index
    fault, or a session it no longer held (a 404 `session_lost` body, as after a restart);
  - or no forecast was accepted and the Environment Server recorded that the session was lost
    (`btf_session_lost: "true"` in the response metadata), at a point no tool output shows.

  A forecast accepted before any such failure is scored.
- Outputs are matched to calls by `call_id`, oldest first. Searches and reads count only calls that reached the tools.

The metrics are described in the benchmark README. The server's `/aggregate_metrics` passes the run's repeat ids,
masked rollouts' included, to them: Gym hands the metrics hook only unmasked rollouts, and a repeat whose rollouts were
all masked must still count its questions as missing.

## Tests

`tests/made_up_release.py` builds a two-question, three-page release with a made-up canary line, indexed by
`futuresearch-btf` itself. It holds no BTF-3 open data. The tests check:
- that each tool reply equals upstream's `call_tool` text, and that search sees only the window;
- the episode hooks, behind the run-token check `run_webserver` installs: a model-style call of `seed_session`,
  `verify`, `close_session`, `episode/end_research` or `task_state` gets 401;
- the resend of an accepted forecast, refusals of tools the benchmark does not offer, and refusals of rows whose
  release records another revision or none;
- masking of tool faults and lost sessions, and scoring of a forecast accepted before a loss;
- the rows' schema (`task_data.py`), which the request models reuse;
- aggregation through Gym's own entry point, with a fully masked repeat;
- the preparation's rows;
- that the benchmark configs carry the installed reference agent's turn rule.

## Licensing

- Code: Apache-2.0.
- Data: BTF-3 open is under the BTF Evaluation Licence 1.0, and its corpus pages under their own licences. Neither is
  in this repository. `data/example.jsonl` holds five made-up questions.
- Dependencies: `futuresearch-btf` (Apache-2.0), `tantivy` (MIT).
