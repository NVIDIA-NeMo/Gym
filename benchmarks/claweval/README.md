# ClawEval

Prepare and grade ClawEval multimodal agentic tasks through Gym's generic
[`harbor` environment server](../../environment_servers/harbor/README.md) with `opencode_agent`. The committed training
entry is [`environments/harbor/claweval_train/`](../../environments/harbor/claweval_train/README.md).

| File | Role |
| --- | --- |
| `prepare_harbor_env.py` | Writes ClawEval task packages (from a task root and optional JSONL row manifests) into `environments/harbor/claweval_train/` as Harbor task folders with per-family images, `claweval-media` MCP staging, manifest ordering (`task_order.json`), and separate-verifier artifact declarations |
| `mcp_server.py` | Task-local `claweval-media` MCP server (`ReadMedia` for image/video/PDF with 64-frame/call, 160-frame/episode, and 1 GiB output budgets plus 1280px Q60 JPEG encoding, and `BrowserScreenshot`) |
| `mcp_http.py` | Loopback Streamable HTTP transport for `claweval-media` (and optional `web_real` forwarding) |
| `start_media_http.py` | Bounded readiness launcher invoked by each task's `setup.sh` |
| `judge_claweval.py` | Verifier entrypoint run by `test.sh` inside the separate verifier sandbox (restores trusted fixtures, runs scrubbed snapshot commands as its own user (or, with `CLAW_EVAL_SNAPSHOT_USER=nobody` in the task's verifier env and a root verifier, as `nobody`), loads staged `grader.py`, supports `ZeroJudge` / `none` / configured judge, emits exit 75 on maskable outages) |
| `judge_transport.py` | Judge transport adapter preserving full model IDs on NVIDIA Inference Hub Gemini endpoints |
