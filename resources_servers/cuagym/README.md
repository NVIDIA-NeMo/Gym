# CUA-Gym-Hub resources server

Multimodal browser environment over [CUA-Gym-Hub](https://github.com/xlang-ai/CUA-Gym-Hub)
mock web applications, speaking the `/seed_session`, `/step`, `/verify`,
`/finalize`, and `/close` session protocol driven by
`responses_api_agents/webarena_agent`.

## Why CUA-Gym-Hub for RL training

A standalone WebArena deployment is one shared mutable state: concurrent tasks
(and repeats of the same task) contaminate each other, requiring collision
planning and full-site resets between waves. CUA-Gym-Hub namespaces all state
by a per-episode session id (`?sid=`), so:

- every rollout gets a private copy of the app world (state injection);
- `num_repeats > 1` yields i.i.d. samples from identical initial states;
- parallelism is bounded by browser workers and hub throughput, not by
  task-interference semantics;
- there is no collision machinery and no cross-episode deployment reset.

For downstream 812-task WebArena benchmark evaluation of checkpoints trained on
CUA-Gym, use [`benchmarks/webarena`](../../benchmarks/webarena/README.md)
(`resources_servers/webarena_browser`) against a self-hosted WebArena site
deployment; see
[`responses_api_agents/webarena_agent/README.md`](../../responses_api_agents/webarena_agent/README.md#evaluating-trained-checkpoints-on-webarena)
for the reference evaluation protocol.

## Self-contained rows, no files

Task rows inline everything the episode needs as code strings (produced by
the dataset converter in the CUA-Gym repo, `scripts/convert_to_nemo_gym.py`):

```json
"cuagym": {
  "bundle_id": "…",                  // provenance only
  "app_dir": "slack_mock",
  "initial_setup": "…python…",       // injects the initial app state
  "eval_reward_code": "…python…"     // scores the episode, prints REWARD: <float>
}
```

The programs contain two kinds of placeholders, both filled by the server at
episode time with plain `str.replace`:

- `__CUA_GYM_SID__` — the per-episode session id (the server mints a fresh
  uuid4 per episode; there is no sid handoff file and nothing under `/tmp`);
- `__CUA_GYM_<APP>_URL__` — hub endpoints, resolved from `hub_base_url` +
  the app's port (position in the hub's C-locale sorted `websites/*_mock`
  list at `CUA-Gym-Hub` commit `b8207bf`; start the hub with
  `LC_ALL=C ./deploy-all.sh` so `sort` assigns the same ports — under UTF-8
  collation `_` and `-` sort differently after `slack_mock` — or declare
  explicit per-app URLs via `$CUA_GYM_ENDPOINTS_YAML`).

The converter also strips the bundles' trailing GUI browser launch
(`launch_gui`/google-chrome) — the server's pooled Playwright browser does
the real navigation, and the launch would leave dangling chrome processes.

## Episode lifecycle

1. **seed** — mint sid, fill placeholders into `initial_setup`, run it in a
   subprocess (source over stdin; it POSTs the initial state to
   `/post?sid=`), then navigate the pooled Playwright browser to
   `<app>/?sid=<sid>`.
2. **step** — structured browser actions (`navigate`/`computer`/`tabs_*`/
   `terminate` from `resources_servers.cuagym.actions`).
3. **verify / finalize** — check hub reachability, fill placeholders into
   `eval_reward_code`, run it (it reads `/go?sid=` from the hub), and parse
   the printed `REWARD: <float>` (rubric scores may be fractional; values are
   clamped to `[0, 1]`). The agent's terminate answer/status and open-tab URLs
   are exposed as `CUA_GYM_AGENT_ANSWER`, `CUA_GYM_AGENT_STATUS`, and
   `CUA_GYM_FINAL_URLS` env vars.
4. **close** — close the browser context and best-effort reset the per-sid
   remote state.

The dataset guarantees `reward(initial) = 0.0` and `reward(golden) = 1.0`;
the resource-only smoke asserts the former without a model.

## Configuration

```yaml
hub_base_url: http://<hub-ip>     # substituted at episode time; rotating an
hub_base_port: 8000               # ephemeral hub IP is a one-line change here
setup_timeout_seconds: 90
reward_timeout_seconds: 120
```

## Data and licensing

`data/example.jsonl` holds five tasks across distinct mock web applications
converted from [`xlangai/CUA-Gym`](https://huggingface.co/datasets/xlangai/CUA-Gym)
(`tasks` configuration, revision `3c021d06`). Task rows validate as
`WebArenaTaskRow` (`webarena_agent`'s row schema): the `eval` block is an inert
stub and everything CUA-Gym-specific rides in the `cuagym` field.

- **Code**: Apache 2.0
- **Data**: Creative Commons Attribution 4.0 International (CC-BY-4.0), adapted
  from [`xlangai/CUA-Gym`](https://huggingface.co/datasets/xlangai/CUA-Gym) (`xlang-ai`).

## Known limits

- Only `platform=web` bundles convert; desktop bundles need a VM executor,
  and web bundles with auxiliary asset files are skipped by the converter.
- Broken hub builds are quarantined at conversion time via `--exclude-apps`
  (at hub commit `b8207bf`: `monday_mock`, `outlook_web_mock`, and
  `uber_eats_mock` fail to render; `monday_mock` additionally violates the
  `reward(initial)=0` guarantee; `github_mock` needs `Github as XitHub` in
  `websites/github_mock/src/components/Layout.jsx` before `npm run build`).
- `pyproject.toml` pins `playwright==1.62.0` so component environments resolve a
  consistent Chromium revision.
