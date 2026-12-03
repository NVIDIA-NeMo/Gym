# WebArena response agent

`webarena_agent` runs the screenshot-based, structured-tool browser policy loop. It
communicates only with NeMo Gym model and resources servers; browser, Playwright,
Xvfb, pyautogui, task evaluation, and tool execution remain in
`resources_servers/cuagym`.

The agent:

- injects the Nemotron WebArena system prompt;
- requires one Responses API function call per environment step;
- preserves `seed_obs` and the complete flat multimodal trajectory;
- removes only old browser screenshots from future model requests while
  retaining all text, tool history, and task input images;
- aggregates model usage, uses bounded model retries and phase deadlines, and
  records typed termination metadata; and
- requests live-browser verification and then closes each environment
  best-effort in a `finally` path.

Configuration requires `resources_server` and `model_server`. The default
rollout policy uses 50 environment steps, three recent browser screenshots,
three model calls per step, and `return_transitions: false`.

## Model server requirements

The agent consumes native Responses API `function_call` output items. Text that
merely resembles XML or JSON tool markup is not executable. A vLLM endpoint must
therefore use automatic tool choice and the parser required by its checkpoint,
for example:

```bash
vllm serve /path/to/model \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3
```

Choose tool and reasoning parsers to match the model/chat template. The Gym
`vllm_model` configuration's `uses_reasoning_parser` value must agree with the
endpoint. WebAgent always sends `parallel_tool_calls: false` and requires exactly
one structured call per environment step.

The model's multimodal limit and context length must cover retained browser
screenshots, task input images, and tool history. Lower
`max_recent_screenshots` when testing a model with a small image or context
budget.

Use `responses_api_models/vllm_model/configs/vllm_model.yaml` for evaluation.
Train with `context_history` enabled and NeMo RL token capture with forest
training (`parent_resolution: source_history`), as in
`resources_servers/cuagym/configs/cuagym_cc_authority_n2k2.yaml`.
`max_recent_screenshots` pruning is for evaluation only. Its model calls do not
use the token-capture route, and once it drops an earlier screenshot, a turn's
`prompt_token_ids` no longer extend the previous turn.

## Saved rollout shape

One JSONL row is one complete rollout, not one turn. The initial screenshot is
stored under `response.seed_obs`; the flat multi-turn sequence is stored under
`response.output` as reasoning/messages, function calls, function outputs, and
subsequent browser observations. Live-browser verification happens inside
`/run` before `/close`, so saved rows cannot be reverified later with
`ng_reward_profile`.

## Evaluating trained checkpoints on WebArena

Training runs against `CUA-Gym-Hub` (`resources_servers/cuagym`), whereas downstream
812-task WebArena evaluation requires a self-hosted WebArena site deployment
(the standard WebArena Docker services plus an OpenAI-compatible semantic judge
for `fuzzy_match` tasks) managed outside this repository.

To evaluate an exported checkpoint within NeMo Gym, use the repository's
maintained [`benchmarks/webarena`](../../benchmarks/webarena/README.md) profile
(`benchmarks/webarena/configs/nano_omni.yaml`, backed by
`resources_servers/webarena_browser`) pointed at your `vllm serve` endpoint and
self-hosted `WA_*` site URLs.

For reference, the 812-task WebArena progression numbers reported for the
CUA-Gym recipe use the following protocol against a dedicated self-hosted
WebArena deployment:

- **Deployment & reset**: one evaluation at a time per WebArena instance, with a
  full site-state reset and service/map warm-up before every 812-task run; when
  evaluated without `webarena_browser`'s in-process site locking, non-mutating
  tasks run first (wave 1) followed by state-mutating tasks (wave 2).
- **Inference & judge**: `vllm serve` with `--enable-auto-tool-choice
  --tool-call-parser qwen3_coder --reasoning-parser qwen3`, `temperature: 0.6`,
  `max_steps: 100`, `8192` max output tokens per turn, `3` recent screenshots
  (context compaction disabled at evaluation time), and `gpt-4.1` as the
  `fuzzy_match` judge.

## Licensing information

Code: Apache 2.0

Data: N/A

## Agent sessions

The CUA configurations use `resources_server: null` and pair this agent with
`environment_servers/single_agent_turn_legacy/cuagym.py`. The environment owns browser seed, reward
finalization and browser cleanup. The agent accepts exactly one direct HTTP
browser grant and binds one activation to the seeded episode. Identical retries
share the activation; changed, closed and unknown bindings return 409. Close
cancels pending model/tool work and returns resource cookies and an explicit
observation gap. It does not close the browser before verification.

This is an in-process Evaluation-level adapter, not a shell harness. It does not
emit invocation/tool timing records, and the shell conformance probes do not
apply. Context-history token capture keeps its existing model route and returned
history behavior. Real-model rollout validation is not run under this lane's
user waiver. Browser and dataset-program images require separate deployment.

An explicit `resources_server` binding keeps the legacy `/run` compatibility
path. Sessionless requests with no such binding are rejected; they never create
a browser or silently fall back to host execution.
