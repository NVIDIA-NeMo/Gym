# CUA-Gym-Hub resources server

Multimodal browser environment over [CUA-Gym-Hub](https://github.com/xlang-ai/CUA-Gym-Hub)
mock web applications, speaking the `/seed_session`, `/step`, `/verify`,
`/finalize`, and `/close` session protocol. `environment_servers/single_agent_turn_legacy/cuagym.py` owns
browser seeding, finalization and episode cleanup. It seeds the WebAgent with a
direct HTTP grant; the agent owns only its model/tool interaction and agent close.

## Dataset program sandbox

Setup and reward programs run in a fresh Sandbox API sandbox for each invocation.
There is no host-process fallback. Set `sandbox_provider` to an existing provider
block that enforces the `hosts_only` network rule and has no host-home or host-process
mounts. The server derives the allowed hosts from `hub_base_url` and the endpoint
overrides, including reward services. It does not allow model-server connectivity
or forward its merged configuration, environment or provider credentials to the program.

1. Build and publish `resources_servers/cuagym/program.Dockerfile` to a registry your
   sandbox provider can pull. The image supplies Python and the dataset's `requests`
   dependency before execution; the sandbox downloads no packages.
2. Set `CUA_GYM_PROGRAM_IMAGE` to that image's immutable digest.
3. Configure the provider block named `sandbox`, or override `sandbox_provider` to
   your existing block. Use a remote provider with enforced egress isolation, not a
   host-process adapter. Providers that cannot enforce this network rule fail closed.
4. Set `CUA_GYM_HUB_URL` and all endpoint overrides to addresses reachable from the
   sandbox. `localhost` names the sandbox itself and is not a hub address.

Only the substituted program and the explicit answer, termination status and final
URLs enter the sandbox. Each invocation has a 300-second reclamation limit and is
stopped on success, program failure, timeout or provider error. A reward execution
failure is an inconclusive verifier result, which the agent marks ungraded instead
of treating it as an incorrect answer. Browser host isolation is a separate requirement;
this program boundary does not isolate the browser process.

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

## Self-contained task rows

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
  uuid4 per episode; there is no host sid handoff file);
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

### Isolated browser deployment

Set `CUA_GYM_BROWSER_IMAGE` to a browser image built from `browser.Dockerfile`
with the repository root as context and a digest-pinned public Gym image as
`--build-arg GYM_IMAGE=...`. The image installs the locked CUA dependencies,
Chromium and Xvfb at build time. Permit Chromium's user-namespace sandbox in the
provider runtime; a provider that cannot run it is unsupported. Browser startup
fails instead of disabling Chromium's sandbox or falling back to the host.

The Resources Server owns the provider client. Its Ray controller sends only
browser settings, hub endpoints, the episode SID and browser actions through
provider uploads and exec. Chromium, Xvfb and screenshots run inside the isolated
sandbox as UID 65532. The browser never receives provider credentials, model
configuration, dataset setup/reward programs or a host-home mount. Its RPC socket
is private to the sandbox and exposes no network port. Configure a remote
OpenSandbox provider with packet-level network policy enforcement and no host
filesystem/process grants and hub hosts reachable
from that provider. Network rules are mandatory even when Chromium's additional
DNS allowlist is disabled. Browser close removes episode state; controller
shutdown stops the sandbox, and the provider TTL bounds abandoned allocations.

```mermaid
flowchart LR
  R[Resources Server] --> C[Ray episode controller]
  C -->|provider exec and files| B[Isolated Chromium and Xvfb]
  C -->|explicit program inputs| P[Fresh program sandbox]
  B --> H[Hub browser apps]
  P --> V[Hub state and verifier endpoints]
```

The browser image recipe and a real provider isolation run need deployment
validation. Protocol-fake unit tests cover explicit input selection and teardown;
they do not prove a provider's filesystem, process or network isolation.
