# Benchmark implementation notes

Read the [add-benchmark](../SKILL.md) workflow first. For exact code, start from the scaffold (`gym env init`) and the repository examples below; these notes cover the decisions that change what a score means.

## Code to copy from

| Need | Example in the repository |
| --- | --- |
| Compare the answer with a reference | `resources_servers/example_single_tool_call/`, `resources_servers/mcqa/` |
| Grade with an LLM judge | `resources_servers/math_with_judge/`, `resources_servers/equivalence_llm_judge/` |
| Run generated code | `resources_servers/code_gen/`, `resources_servers/evalplus/` |
| Wrap an upstream library that uses `httpx` | `resources_servers/tavily_search/app.py` (`TavilySearchAIOHTTPClient`) |
| Install an external tool at startup | `resources_servers/bird_sql/setup_bird_sql.py`, and "External Tool Auto-Install" in the root `AGENTS.md` |
| The upstream harness owns the episode (`external-agent-loop`) | `benchmarks/osworld/`, `benchmarks/labbench2_pdf/`, and `benchmarks/pinchbench/` for the wiring of a harness run as a subprocess with no resources server |
| Rollout coordination above the agent (`external-rollout-driver`) | `benchmarks/gdpval/` |
| Task folders on the `harbor` environment server | `environments/hello_world/` |

## Scoring and fixtures

Keep task tools, state and scoring on the resources server, and reuse a harness. `nemo_gym/environment/scaffold.py` generates a verifier that the production server and `VERIFIER_FIXTURE` share. `nemo_gym/verification/verifier_fixture.py` defines the fixture cases: both reward endpoints, malformed requests and reseeding. Honor the declared reward range, including partial credit, and keep upstream scoring quirks, each with a regression case, when you reproduce a published metric.

- `verify()` is async. `verifier_metadata` is the task's own dict; guard optional fields: `(body.verifier_metadata or {}).get("key", default)`.
- Handle missing model output without crashing. Tell invalid task metadata apart from a wrong answer.
- Strip `<think>` and `<thinking>` blocks before parsing an answer, unless upstream scores them.
- For structured tool-call tasks, add no text parser the source contract lacks: it can change scores and hide model-server parser errors.
- Treat sandbox, provider, judge and other infrastructure failures as inconclusive, not as reward 0. Retry on a fresh resource a bounded, configurable number of times. When the failure remains, set `mask_sample` with a nonblank `failure_kind` and `failure_reason`, and test that path. Only `mask_sample` takes a row out of the score; `evaluation_completed: false` alone still counts it.
- Expect thousands of concurrent requests. Bound subprocess and external calls with `asyncio.Semaphore`.

## Server communication and execution

- Use `ServerClient` or `nemo_gym.client.http_client.request()` (aiohttp) for async HTTP. Propagate session cookies (`cookies=request.cookies`) and check each downstream status. Keep `/run` async.
- Route every policy model call through Gym's model server, and pass configuration through Gym's YAML config, not environment variables.
- End the entrypoint with the scaffold's module-level `app` pattern, so each worker process can import the FastAPI application.
- Await Ray futures directly in async code; never call `ray.get()` there. Ray is optional: a server that uses it declares `ray_enabled = True` on its entrypoint class and requests `nemo-gym[ray]` in its `pyproject.toml`. For isolated code execution, prefer the Sandbox API (`nemo_gym.sandbox`).
- Decode subprocess output with `errors="replace"`, enforce timeouts, and support Linux.
- Install external tools at startup as the root `AGENTS.md` describes. Tests skip with `pytest.mark.skipif` when a tool is missing; when the server installs the tool itself, add a `pytest_configure` hook in `tests/conftest.py` that installs it before collection, because `skipif` is evaluated at import time.

## Per-session state

Read [State Management](../../../../fern/versions/latest/pages/environment-tutorials/resources-server-apis.mdx#state-management) first. Then check:

- State keyed by the session ID needs no `num_workers: 1`: session routing sends every request of a session to the worker that owns it, and a lost owner answers 410. Override `multiple_workers_unsupported_reason()` only for state keyed by another ID in the request body.
- Implement the state hooks `has_session_state()`, `initialize_session_state()` and `release_session_state()`, and set `seed_request_model`; the base then serves seed, close and checkpoint retirement under a per-session lock. Score inside `async with self.verifying(session_id) as verification`; mask `verification.is_lost`, and use `verification.retain(payload)` for compact retry evidence. Call `retain` before an awaited judge; use `retain(None)` explicitly only when the request contains everything needed to score a retry. Omitting retention makes the retry `session_lost`, including after a judge failure. The context releases state even when scoring raises. Cleanup failure is observed without replacing the score or original scoring exception, and ownership stays available for close or retirement to retry release. Release hooks must be async, idempotent, and retain handles on failure. Exported servers restore ownership through `restore_session_identity()` or `restore_session_identities()`. Use `verifying(session_id, allow_missing=True)` for a request-scored verifier that accepts an unseeded call.
- A seed override that widens the cookie arm declares it as `Annotated[CookieModel, BeforeValidator(reject_partial_typed_seed)]`. Override `seed_session()` and `close_resources_session()` only when the hooks cannot express the lifecycle, refuse an unfixable seed with `ResourcesSeedRejectedError` (422) or `ResourcesSessionConflictError` (409) and never a plain exception, and never add your own `/close_session` route. Close must succeed for a session that is already closed or never seeded, must not let a later seed recreate the session, and must raise if the release fails.
- A custom lifecycle holds a per-session `asyncio.Lock` around the session dict, so a close racing a seed cannot leak a sandbox. If seed fails after allocating a resource, free it before re-raising.
- Export `VERIFIER_FIXTURE` (`gym env test` needs it). Set `REVERIFY_MODE = ReverifyMode.STATELESS` on the config only when `verify()` uses just the request payload.
- Its tests call `check_resources_session_contract` (`nemo_gym.server_runtime.testing.session_conformance`).

## An upstream harness that owns the episode

When the upstream benchmark ships a harness that runs the whole episode (it calls the model, runs the tools and grades), declare `integration_profile: external-agent-loop` and adapt its result back to Gym; see the examples above and [Integration Profiles](../../../../fern/versions/latest/pages/contribute/environments/new-environment.mdx#integration-profiles). Running that harness's entire episode through `/run` with `legacy_agent` is allowed only under the single-harness exception in the skill's [pairing policy](../SKILL.md#pairing-policy).

- Add the harness as a dependency in the agent's `pyproject.toml`, run `uv lock` and commit `uv.lock`.
- Point every model client the harness makes, auxiliary ones included, at the rollout-prefixed model server URL from `resolve_model_base_url()` or `base_url_for_run()`, so Gym captures and counts each call; see [Route every model call through the Model Server](../../../../fern/versions/latest/pages/agent-server/add-or-update-a-harness.mdx#route-every-model-call-through-the-model-server). A harness run as a subprocess, as in `responses_api_agents/pinchbench/`, takes that URL as its base URL and keeps its own HTTP client.
- Its `/run` returns a verify response (`BaseVerifyResponse`), so type an infrastructure failure there as Step 3 says: `mask_sample`, `failure_kind` and `failure_reason`.
- An agent that grades its own rollouts records that grade as [failure-handling.md](failure-handling.md#declare-the-grading-path) describes (path D).
- Reproduce the published numbers with the original repository first, then again after the Gym integration. This separates integration bugs from benchmark bugs.

If the server imports a library that makes async HTTP calls with `httpx`, replace its transport with an adapter over Gym's aiohttp client, because `httpx` connection pooling hangs at high concurrency (see `fern/versions/latest/pages/infrastructure/engineering-notes/aiohttp-vs-httpx.mdx`):

```python
from nemo_gym.client import request


class AIOHTTPAdapter(BaseModel):
    headers: dict[str, str]
    base_url: str

    async def post(self, endpoint: str, content: str, **kwargs) -> AdapterResponse:
        response = await request(method="POST", url=f"{self.base_url}{endpoint}", headers=self.headers, data=content)
        return AdapterResponse(status_code=response.status, data=await response.json())

    @classmethod
    def from_httpx_client(cls, client: AsyncClient) -> "AIOHTTPAdapter":
        return cls(headers=dict(client.headers), base_url=str(client.base_url))
```

Swap it in once, in `model_post_init()`: `self._client._http_client = AIOHTTPAdapter.from_httpx_client(self._client._http_client)`.

## Preparation and prompts

Preparation lives in `benchmarks/NAME/prepare.py`. A synchronous `prepare()` returns the declared output `Path`; `prepare_script_args` supplies its parameters. Pin the source, and validate the download before replacing the output, so an authentication error page can never become task data. Use `prompt.yaml` for templates; complete Responses inputs use `prompt_source: prepared` and omit the template fields. Next-action tasks keep history order, call IDs, call and output pairing, and conversation isolation. Keep the current turn's target out of the model-visible history. Stable task IDs name tasks, not rollout attempts.

## Dataset sources

Set `jsonl_fpath` to the local data path. Data already present there can omit `source`; data that Gym downloads declares a `source`. Commit only representative example rows; the scaffold's `data/.gitignore` keeps generated files out of Git (add a pattern if your file name does not match it, and `git rm --cached` a file that was already tracked).

A registry upload is separate from onboarding and is not needed for a public benchmark whose `prepare.py` downloads the pinned upstream source. To share prepared data anyway, `gym dataset upload` stores it on Hugging Face by default. `--storage gitlab` targets NVIDIA's internal GitLab dataset registry (then a `source` with `type: gitlab`), which needs credentials that outside contributors do not have.

## Moving a standalone resources server onto a benchmark manifest

1. Scaffold the benchmark beside the existing server and keep the existing work.
2. Port the verifier and its behavior tests without changing the reward formula.
3. Move the data conversion into `prepare.py`, keeping its filtering and history. If the raw source cannot be found, a pinned registry artifact can serve as the source; document that gap instead of inventing a source pin.
4. Put task wiring and datasets in the benchmark config, on the resources server instance for Gym-row tasks, with the environment server the runtime requires.
5. Complete the manifest metadata and its composition mirror. A source `validation` split can become Gym `type: benchmark` while `canonical_split` stays `validation`.
6. Add serialized verifier fixtures; mocks alone do not exercise the request schema.
7. Point callers at the benchmark config and `gym eval prepare`, not at train and validation collation.
8. Run preparation, validation, the fixtures, component tests, a real model smoke and the publish check, and record the actual results and limitations.

Component `verified` and manifest `experimental` are separate fields. Neither may claim a review or a baseline that did not happen.
