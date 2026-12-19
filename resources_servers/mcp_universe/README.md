# mcp_universe resources server

Scores the MCP-Universe `financial_analysis` tasks (40 tasks) against their upstream evaluators.

`evaluator/` vendors two Apache-2.0 files from
[SalesforceAIResearch/MCP-Universe](https://github.com/SalesforceAIResearch/MCP-Universe) at
`0df6c42717f2a618d34f5b271efd05be462b9e4d` — `mcpuniverse/evaluator/functions.py` and
`mcpuniverse/evaluator/yfinance/functions.py` — plus a trimmed runner. The `compare_func` decorators register
the 25 `yfinance.*` comparison functions at import; the runner interprets each task's `func` chain
(`json -> get(...) -> ...`) and calls the matching comparison with its `value`/`op_args`, as upstream's
`Evaluator.evaluate` does. Jinja templating of `value`/`op_args` is omitted (no financial_analysis task uses it).

## Verify

The request carries the task's `verifier_metadata` from `prepare.py`. `verify()` parses
`response.output_text` as JSON and runs every evaluator in `verifier_metadata.evaluators`; the reward is 1.0
only when all pass. A malformed JSON answer or a bad evaluator config scores 0.0 and never raises. Expected
values are computed from live yfinance data at grading time, so the reward needs network (`determinism:
stochastic`).

## Tests

- `tests/test_app.py` runs the verifier fixture (`tests/verifier_cases.jsonl`): two passing evaluators, one
  failing evaluator, invalid JSON, and a malformed request.
- `tests/test_evaluator.py` runs a real yfinance evaluator with the live lookup monkeypatched, and checks
  `json -> get(...)` chains and task-level all-must-pass.
