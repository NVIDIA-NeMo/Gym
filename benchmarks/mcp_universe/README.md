# mcp_universe — financial_analysis

Port of the `financial_analysis` domain of [MCP-Universe](https://github.com/SalesforceAIResearch/MCP-Universe)
(Salesforce AI Research, arXiv:2508.14704), pinned at `0df6c42717f2a618d34f5b271efd05be462b9e4d`. The 40 task
JSONs come from `mcpuniverse/benchmark/configs/mcpuniverse/financial_analysis/` (Apache-2.0; no filtering, no
synthetic data). This is the first stage of a staged integration; the other six domains need service keys or a
desktop app (SerpAPI, Google Maps, GitHub, Notion, Blender).

## Measurement contract

- **Provenance.** `SalesforceAIResearch/MCP-Universe@0df6c42717f2a618d34f5b271efd05be462b9e4d`, path
  `mcpuniverse/benchmark/configs/mcpuniverse/financial_analysis/*.json` — 40 tasks, `canonical_split: full`.
  Data and evaluator code are Apache-2.0.
- **Task contract.** The model sees `question` followed by the upstream `OUTPUT_FORMAT_PROMPT`
  (`mcpuniverse/agent/base.py`): the task's `output_format` pretty-printed as JSON and an instruction to answer
  with valid JSON only. The prompt never contains reference answers. Every task names `yfinance` and
  `calculator` as its MCP servers; the evaluators (25 distinct `yfinance.*` comparison functions) and server
  list are in `verifier_metadata`.
- **Scoring.** `verify()` parses the final text as JSON (`func: json`) and runs every upstream evaluator config
  against it (`op` + `op_args`), e.g. `yfinance.check_portfolio_task_output`. Reward is 1.0 when all evaluators
  pass and 0.0 otherwise. Primary metric `mean/reward`, range `[0, 1]`, higher is better. Expected values are
  computed from live yfinance data at grading time (`determinism: stochastic`); network is required.
- **Run conditions.** `simple_agent` with `policy_model`; 1 repeat per task; no sampling overrides; no step or
  time limit beyond the runner defaults.

## Status

PoC: `prepare.py`, the evaluator port and the `yfinance` / `calculator` tool routes are implemented and
unit-tested; `gym env validate` and `gym env test` pass. A 2026-12-17 smoke run with `qwen3.7-plus` through
DashScope's OpenAI-compatible endpoint (`gym eval run --benchmark mcp_universe --split benchmark --limit 2
--num-repeats 1`) returned reward 1.0 on both tasks: task 0 scored 1.0 twice (10 and 7 tool calls, 96 s and
166 s) and task 1 scored 1.0 (7 tool calls, 115 s). This is not yet a representative evaluation: 2 of 40 tasks,
one model, no sampling overrides.

`yfinance`'s `Ticker.isin` lookup queries `markets.businessinsider.com`; on a network that blocks it the
yfinance tools time out at that check (upstream behaviour). The smoke above stubbed that check locally.
