# btf3_open Resources Server

Serves BTF-3 open's research tools and scores its forecasts. The benchmark, its licence and its measurement contract
are in [`benchmarks/btf3_open/README.md`](../../benchmarks/btf3_open/README.md). **Evaluation only.**

## Tools

`search`, `read_page` and `submit_forecast` run through `futuresearch_btf.Release.call_tool` (`futuresearch-btf`
0.5.4, toolset 3) for the question the session was seeded with. The reply body is upstream's `ToolResult.text`,
exactly what its reference agent shows a model, and `X-NeMo-Gym-Tool-Error` says whether upstream refused the call.

- A closed-book session (`verifier_metadata.closed_book`) is offered only `submit_forecast`, as upstream's closed-book
  run is.
- `POST /end_research`, which only the Environment Server can call, makes `search` and `read_page` answer with the
  reference agent's refusal for the rest of the session.
- `GET /task_state` reports that the task has ended once a forecast has been accepted. Later calls are refused.
- An exception inside `call_tool`, such as a corpus or index fault, comes back with
  `failure_kind: environment_server_failed`, and `/verify` masks the row.

## Configuration

| Field | Meaning |
|---|---|
| `release_dir` | The downloaded release: `questions.parquet`, and for research also `corpus/` with its index. Unset, every tool call is an infrastructure failure, which suits only the verifier fixture |
| `research` | Open the corpus index at startup. Preparation builds it; a missing index is built here, which takes about five minutes |

Run one worker: each worker would load the index again.

## Verification

`/verify` is stateless (`ReverifyMode.STATELESS`). It scores the first `submit_forecast` call in the response whose
output is upstream's acceptance, `forecast recorded`, with the Brier score against `verifier_metadata.resolution`.
The reward is 1 − Brier. With no accepted forecast, the row is `failed` with reward 0, unmasked. The metrics are
described in the benchmark README.

## Tests

`tests/made_up_release.py` builds a two-question, three-page release, indexed by `futuresearch-btf` itself; it holds
no BTF-3 open data. The tests check that each tool reply equals upstream's `call_tool` text, that search sees only the
window, the episode hooks, the preparation's rows, and that the benchmark configs carry the installed reference
agent's turn rule.

## Licensing

- Code: Apache-2.0.
- Data: BTF-3 open is under the BTF Evaluation Licence 1.0, and its corpus pages under their own licences. Neither is
  in this repository. `data/example.jsonl` holds two made-up questions.
- Dependencies: `futuresearch-btf` (Apache-2.0), `tantivy` (MIT).
