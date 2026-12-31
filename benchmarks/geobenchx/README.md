# GeoBenchX

[GeoBenchX](https://github.com/Solirinai/GeoBenchX) is a benchmark of 202 multistep geospatial tasks. The
model works through 23 GIS tools (load a statistical or vector dataset, merge, filter, spatial operations,
raster work, maps) plus `reject_task`, within a limit of 25 tool calls. It follows the paper
[GeoBenchX](https://arxiv.org/abs/2503.18129).

The reward is the deterministic matcher in `resources_servers/geobenchx/scoring.py`, scaled to 0 to 1: the
agent's tool-call sequence is compared with the reference solutions with dataflow-aware matching. No LLM
judge runs. The server's README gives the rubric, the tool backends, and the train and validation split.

## Prepare and run

```bash
gym eval prepare --benchmark geobenchx
```

The first prepare downloads `tasks_and_reference_solutions.json` from the upstream commit pinned in
`resources_servers/geobenchx/prepare_data.py` and checks its SHA-256.

The rows disable parallel tool calls and carry the system prompt, so the manifest sets
`prompt_source: prepared`. The default backend simulates tool results in process. For real GIS tool execution
and its data requirements, see `resources_servers/geobenchx/README.md`.
