# AGENTS.md

Unified root instructions for AI coding assistants (Cursor, Claude, Codex, OpenCode, Copilot, and similar).

`CLAUDE.md` is a symlink to this file so Claude Code and other tools share one source of truth.

Humans: see [Development Setup → Use of AI and LLM Tools](https://docs.nvidia.com/nemo/gym/latest/contribute/development-setup#use-of-ai-and-llm-tools) (maintainer response policy) and [Agent Skills](https://docs.nvidia.com/nemo/gym/latest/contribute/agent-skills).

## Quality bar

- Prefer focused changes. Do not make unrelated "drive-by" edits. If a drive-by fix is worth keeping, open a separate issue or PR.
- Intentional synthetic scaling of environments is fine when scoped via an issue or focused PR; do not dump unreviewed bulk diffs.
- You (the human author) own every line submitted. Treat model output as untrusted until reviewed.
- For behavior-changing environment or agent work: run representative real smoke rollouts with a model and inspect
  agent and verifier behavior. Green unit tests alone are not enough. Metadata-only catalog or manifest changes and
  docs-only changes do not require model compute.
- Before opening a PR, run the local checks that mirror CI: tests (skip or N/A for docs-only), `pre-commit run --all-files`, and DCO sign-off (`git commit -s`). Cryptographic `-S` signing is optional and not required.
- AI-generated tests must assert real behavior; avoid vacuous pass-through tests.
- Prefer the vetted skills under `.agents/skills/` (see [Agent Skills](https://docs.nvidia.com/nemo/gym/latest/contribute/agent-skills)).
- Follow [Terminology](#terminology) in code, docs, and PR text.
- Docs live under `fern/versions/latest/pages/`. Bleeding-edge nav is `fern/versions/main.yml`. See the `nemo-gym-docs` skill (one-time local setup: `fern/README.md`).
- Do not introduce licenses incompatible with Apache-2.0. New source files need the standard NVIDIA SPDX header.

## Terminology

One concept gets one name, everywhere: identifiers, config keys, CLI flags, wire fields, docstrings, comments, log and
error messages, test names, docs, commit messages, and PR text.

- `fern/versions/latest/pages/about/concepts/key-terminology.mdx` is the source of truth. Use its terms in every
  section, not only Sessions, and never use a term its **Not** column rejects. Its "Other features" list names the few
  features that keep a word in their own sense.
- Before naming a concept, grep `nemo_gym/` and the docs for an existing term for the same concept, and reuse it.
  Keep the glossary selective: add an entry only when the PR author or a maintainer asks for one, not for every new
  concept.
- Do not reuse an existing name for different behavior. Two operations share a name only when they behave the same;
  for example, token capture's retire, delete, and fence mean the same thing in every store that offers them.
- Renaming a public name is an API change: keep the old name working with a deprecation warning
  (`nemo_gym/_moved_paths.py` for modules and names), and update the glossary if it lists the name.
- Spell out Gym components: resources server, agent server, model server, environment server. Never "resource server",
  "env server", or invented abbreviations such as "RS". Established names (HTTP, JSON, MCP, GPU) and abbreviations the
  glossary lists are fine. Code identifiers and command names stay verbatim.
- Name what a thing is, not its age or origin. Do not use "native", "new", "old", or "v2" as part of a concept's name,
  and use "legacy" only for the `legacy_agent` path and an agent's own `/run` episode. For example, say "episode
  request" or "flat row", not "native request" or "legacy row".
- Gym serves evaluation and training alike, so its terms must read correctly for both. Do not adopt a training
  framework's vocabulary for a Gym concept; integration docs map the framework's terms onto Gym's.
- Metric and attribute names follow `fern/versions/latest/pages/observability/metrics.mdx`: durations in milliseconds
  end in `_ms`, counters end in `_total`, and Gym attributes live under `nemo.gym.`.

## Code provenance

- Avoid copying or adapting code from other repositories. Write an independent implementation whenever possible.
- When copying or adapting external code is necessary, you **must** record the source URL, exact revision (commit SHA),
  and applicable license in **both the PR description and the header of every file containing that code**. Identify
  the original source file(s) and the affected Gym files in the PR description.
- Retain all required copyright notices, license notices, and attribution. Follow the Apache-2.0 compatibility and
  vendoring requirements in [CONTRIBUTING.md](CONTRIBUTING.md#licensing-of-contributions).

## Pull Requests

- For normal authored PRs, use a Conventional Commit-style title: `type(optional-scope): imperative summary`.
  Common types are `feat`, `fix`, `docs`, `test`, `refactor`, `perf`, `build`, `ci`, and `chore`; use `design` for a
  design-only proposal. The scope is optional but should name the affected component, such as `agent`, `eval`,
  `sandbox`, or a specific environment. Automated release and cherry-pick PRs may keep their generated title format.
- Do not copy Megatron Bridge's `[area]` title prefix into Gym. Use the repository's `area:*` label taxonomy instead.
- The PR body must explain what changed and why, link the relevant issue or state why one is unnecessary, list the
  exact validation performed, and include rollout evidence or an explicit `N/A` with justification. Call out user-facing
  compatibility, migration, or benchmark-result impact when applicable.
- For non-docs PRs, a person with repository write access must comment `/ci <full 40-character head SHA>`
  (`git rev-parse HEAD`). Autobot mirrors eligible heads and releases the protected `public-ci` environment.
  A new head needs a new `/ci` command, including verified member commits. Contributors without write access
  must ask a maintainer. If Autobot cannot vet a fork head, a qualified vetter must post `/ok to test <sha>`
  before retrying `/ci`; `/ok to test` alone does not release the CI command gate. Never post CI authorization
  yourself unless the user explicitly requests it. Suggested reviewers are requested after the mirror push,
  with drafts skipped. Details: [CONTRIBUTING.md](CONTRIBUTING.md#continuous-integration-ci).
- PRs targeting `main` start in draft. Post `/review <full head SHA>` or `/review-approve <full head SHA>`,
  address findings, then mark ready for engineering review. The draft gate checks only for a prior review
  command on the PR, without requiring bot approval or a review of the latest commit. A missing command
  returns the PR to draft with an explanation.
- Keep incomplete work as a draft. Mark it ready for review only after reviewing the final diff and recording the
  applicable local checks. Use the `nemo-gym-pr-checks-and-labels` skill for CI routing and label selection.

## What This Is

NeMo Gym is an open-source library for evaluating and improving AI agents: run agents on tasks, score every attempt, and use the results to optimize the agent or train the model.

`README.md` says when to use NeMo Gym and what it provides. Keep that description there and do not repeat it in this file.

An environment is the complete system an agent interacts with to complete a task. It consists of a dataset (tasks to solve), an agent harness (how the model interacts with the world), a verifier (task completion scoring), and state (per-task execution context).

## Architecture

Environments decompose into these concepts:

| Concept | NeMo Gym Component |
|---------|-------------------|
| Episode order | FastAPI Environment Server (`environment_servers/`): receives each episode and orders seed, agent turn, verification and cleanup; the default `legacy_agent` relays `/run` to the agent |
| Dataset | JSONL: one row per task, or a folder of task folders (see below) |
| Agent Harness | FastAPI Agent Server (`responses_api_agents/`) |
| Verifier + State | FastAPI Resources Server (`resources_servers/`), or for a task folder its own verifier and the sandbox the `harbor` Environment Server seeds from it |
| Model | FastAPI Model Server (`responses_api_models/`) or your own |

Base class hierarchy:
```
BaseServer (Pydantic model with config + server_client)
└── SimpleServer (FastAPI app setup, middleware stack)
    ├── SimpleResourcesServer  →  implement verify()
    ├── SimpleResponsesAPIModel  →  implement chat_completions(), responses()
    ├── SimpleResponsesAPIAgent  →  implement responses(); run() is deprecated
    └── BaseEnvironmentServer  →  implement run()
```

Who owns what (details in `fern/versions/latest/pages/about/architecture.mdx`):

- The environment server owns the episode: which servers it binds and the order of their calls. A new interaction
  pattern gets its own environment server; do not put episode ordering into an agent server. An agent's own `run()`
  is deprecated: new agents implement agent sessions, and custom episode logic goes in an environment server.
- The resources server owns environment tools, per-task state, and verification. The agent server owns the loop of
  model and tool calls. The model server owns inference.
- Whoever creates a session, sandbox, or other per-task resource releases it, on every path.

`BaseServer` and `SimpleServer` live in `nemo_gym/server_runtime/base_server.py`, `SimpleResourcesServer` in
`nemo_gym/server_runtime/base_resources_server.py`, `SimpleResponsesAPIModel` in
`nemo_gym/models/base_responses_api_model.py`, `SimpleResponsesAPIAgent` in
`nemo_gym/agents/base_responses_api_agent.py`, and `BaseEnvironmentServer` in
`nemo_gym/server_runtime/base_environment_server.py`.

`nemo_gym/` is split into layered packages. From top to bottom: `cli`, `environment`, `eval`, `orchestration`,
`rollouts`, `data`, `agents`, `models`, `server_runtime`, `artifacts`, `metrics`, `verification`, `trajectory`,
`sandbox`, `client`, `telemetry`, `core`, `utils`, `config`. A package imports only packages below it. The
import-linter contract in `pyproject.toml` enforces the order; its `ignore_imports` list holds the known exceptions,
which are removed as the code moves and must not grow. `nemo_gym/verifiers/` sits outside the layers: it runs inside
Harbor verifier sandboxes and uses only the standard library. Each package's `__init__.py` docstring says what it holds. Old flat paths such as `nemo_gym.server_utils` still import, with a deprecation warning, until 0.10.0
(`nemo_gym/_moved_paths.py`). For a summary of each package, see `fern/versions/latest/pages/api-reference/index.mdx`.

`nemo_gym.orchestration` is a Gym-aware orchestrator (submit, Slurm/Kubernetes executors, job tracking). It provides no
core functionality. No module in `nemo_gym/` outside `nemo_gym/orchestration/`, and no server, benchmark or script built on it, may import it, except `nemo_gym/cli/main.py`, which wires the
orchestration entrypoint into the CLI. If another package needs something that lives there, move that code into the
package that owns it. Deleting `orchestration/` should leave only the CLI wiring to change.
`tests/unit_tests/test_orchestration_boundary.py` and the import-linter contract "only the CLI entrypoint imports orchestration" in `pyproject.toml` enforce this.

For full architecture and concepts (environments, training approaches, verification), see `fern/versions/latest/pages/about/`.

## Creating Environments

The typical workflow is to create your own environments tailored to your evaluation or training task. An environment consists of:

1. **Dataset** — JSONL with one task per row. NeMo Gym uses the OpenAI Responses API as its data format because it represents multi-turn, tool-calling agentic trajectories without custom serialization. Each row has `responses_create_params.input` (the input messages in Responses API format) and `verifier_metadata` (task-specific data passed to the verifier)
2. **Resources Server** — implements verification logic, environment-specific tools, and per-task state isolation
3. **Agent Harness** — reuse a built-in agent harness (e.g. OpenHands) or bring your own
4. **Model** — use any LLM endpoint via the Model Server (supports inference providers like OpenAI, and vLLM for local/open models), or manage inference in your own agent harness
5. **YAML config** — wires the resources server, agent, and model server together

The second way to define tasks is task folders in the Harbor format (`task.toml` and usually `instruction.md`, `environment/`, `tests/`, `solution/`), run by the `harbor` Environment Server: it seeds a sandbox from the folder, runs the agent, then runs the task's own verifier, with no Resources Server. Copy `environments/hello_world`, then read `fern/versions/latest/pages/data/task-folders/harbor-tasks.mdx` (tutorial), `data/task-folders/task-folder-format.mdx` (canonical spec), `data/task-folders/task-folder-verifiers.mdx` and `agent-interactions/harbor.mdx`. For where a new task-folder benchmark goes, its name and the checks before a PR, follow "Task-folder benchmarks" in `fern/versions/latest/pages/contribute/environments/adding-a-benchmark.mdx`; `gym dataset validate <folder>`, the oracle run of every `solution/`, must pass, apart from known upstream failures the README lists (leave those out with `--exclude-tasks`).

To contribute an environment or benchmark, search for an existing one first (`gym search`), scaffold with
`gym env init`, then run `gym env validate` and `gym env test`. See
`fern/versions/latest/pages/contribute/environments/` and the `add-benchmark` skill. For an agent harness, see
`fern/versions/latest/pages/agent-server/add-or-update-a-harness.mdx` and the `add-harness` skill.

For guidance on how to build environments, see `fern/versions/latest/pages/environment-tutorials/`. For evaluation, see `fern/versions/latest/pages/get-started/quickstart.mdx`. For training framework integrations, see `fern/versions/latest/pages/training-tutorials/`.

## Environment Design Recommendations

- **Use NeMo Gym's Model Server for inference** — standardizes different model providers behind a common format and manages token IDs needed for training. Route every policy model call through it: capture and training see only those calls.
- **Hydra YAML for configuration** — pass configuration through Gym's Hydra config system so it's composable and reproducible across runs.
- **Graceful error handling** — environments must handle tool failures and bad model outputs with meaningful error responses, not crash the server.
- **A failure is not a score.** Before `verify()` or an agent's `run()` returns a reward, sort every failure it caught. The
  model's own failure (a wrong, missing or malformed answer, its own output budget) is scored, and 0 is right. A failure
  the model cannot have caused (a sandbox, provider or judge outage, broken task data, a crashed harness) is never scored
  as the model's result: raise a typed failure so Gym records it and can retry it, or mask the sample with a
  `failure_kind` when a retry cannot help. Where the code must carry on and return a result anyway, keep the reward and
  call `observe_scored_despite_failure(...)` from `nemo_gym.core`, so the row says so. An exception alone does not say
  whose failure it is: score the task's own expected answer first to tell bad task data from a bad model output. Never
  write `except Exception: return reward 0.0`. Test the failure, a real wrong answer that stays 0, and a pass. See
  [Verification patterns](fern/versions/latest/pages/build-verifiers/verification-patterns/index.mdx#when-verification-fails).
- **Async endpoints** — the `/run` endpoint must be async. Use `asyncio.Semaphore` for concurrency control if shelling out to external processes.
- **Test skip guards** — tests should skip gracefully if external tools aren't installed (e.g. `pytest.mark.skipif(shutil.which("tool") is None, ...)`).

## Communication & Async Patterns

Servers communicate via `ServerClient`, which wraps aiohttp with retries and connection pooling via a singleton aiohttp client.

- **Use aiohttp, not httpx, for async HTTP.** All async HTTP calls must go through NeMo Gym's global aiohttp client (`nemo_gym.client.http_client.request()`). Do not use `httpx.AsyncClient` — httpx/httpcore has O(n^2) connection pooling that causes hangs at high concurrency (16k+ requests). When wrapping external libraries that use httpx internally, replace their HTTP transport with an aiohttp adapter. See `resources_servers/tavily_search/app.py` (`TavilySearchAIOHTTPClient`) for the adapter pattern.
- **Propagate session cookies** through all downstream calls (`cookies=request.cookies`) for stateful environments.
- Use `asyncio.Semaphore` to bound concurrent subprocess/external calls
- For Ray remote tasks in async code: `result = await future` (Ray futures are directly awaitable). Never call `ray.get()` directly in async context.
- Ray is optional. A server that uses Ray must declare `ray_enabled = True` on the class its entrypoint runs and request `nemo-gym[ray]` in its own `pyproject.toml`; otherwise Gym doesn't start Ray for it and Ray calls fail with "Ray has not been started yet". For isolated code execution, use the Sandbox API instead of Ray.
- Decode all subprocess output with `errors="replace"` to handle non-UTF8
- Guard optional nested fields: `(body.field or {}).get("key", default)`
- Build a payload sent to another library, server, or persisted output from the fields that consumer reads, for
  example `model_dump(include=set(ConsumerModel.model_fields), exclude_none=True)`, not a dump of the whole model.
- Name a Gym-defined HTTP header like the existing constants in `nemo_gym` (`git grep -n '_HEADER = ' nemo_gym`):
  lowercase, `x-ng-` prefix, hyphenated words that say what it carries. Define it once as a constant and import it.
  Headers another system defines keep that system's name.

## External Tool Auto-Install

When an environment requires an external tool (compiler, runtime, etc.), auto-install it on server startup so users don't need manual setup:

1. Create a `setup_<tool>.py` module with an `ensure_<tool>()` function that:
   - Checks `shutil.which("tool")` — returns early if already on PATH
   - Forks on `sys.platform`: macOS (brew), Linux (build from source via bash script)
   - Updates `os.environ["PATH"]` and `os.environ["LD_LIBRARY_PATH"]` for the current process
   - Verifies the tool runs successfully after install
2. Call `ensure_<tool>()` in the server's `model_post_init()` (runs once at startup)
3. For tests: add a `pytest_configure` hook in `conftest.py` that calls `ensure_<tool>()` before collection, so `skipif(shutil.which("tool") is None)` markers see the installed tool
4. Build-from-source scripts should be idempotent (skip if artifacts exist) and install into a local prefix (e.g. `.<tool_name>/` in the server dir, gitignored)

For sandboxed harnesses, install the harness runtime inside the sandbox during agent-session setup, before activation;
do not install an unused copy on the agent-server host. An optional local execution path may install its host runtime
on first use instead of startup. Document that first-call setup, share concurrent installation attempts, surface
installation failures, and allow a later call to retry. Required host tools still follow the startup rule above.

## Sandbox

Servers and agent harnesses run tasks in remote sandboxes through `nemo_gym.sandbox`, which hides provider differences.

- **Keep the `nemo_gym.sandbox` public API minimal and lifecycle-only**: create/start, exec, upload/download, stop
  (and provider capabilities such as pause/resume or endpoints). Put utilities and helpers built on top of it outside
  `nemo_gym.sandbox`, for example in `nemo_gym/agents/utils/` or the server that uses them. A helper that
  `nemo_gym.verification` also needs, such as `borrowing` or `python_runtime`, goes in its own module under
  `nemo_gym.sandbox` and may be exported from the package, because `verification` cannot import from `agents` or
  `server_runtime`, which sit above it.
- **Resolve providers from config** with `resolve_provider_config(sandbox_provider, global_config_dict)` and merge
  `resolve_provider_metadata(...)` into `SandboxSpec.metadata`. Do not hard-code a provider or parse provider blocks by
  hand. Merge metadata as provider defaults, then `sandbox_config.metadata`, then per-task labels, and keep label
  values short (truncate IDs to 63 characters).
- **Deliver files through `SandboxSpec.files` or `start_with_setup()`**, not ad hoc writes after `start()`. Both stop
  the sandbox if file delivery or setup fails. Send text with `upload`, not by interpolating it into an `exec` shell
  command, and `shlex.quote` every value that does go into a command.
- **Stop every sandbox you start, on every path.** Wrap use in `try/finally` and call `stop()`. For sandboxes kept per
  session, key them by session ID, pop the entry only after `stop()` succeeds (so a later close can retry), and stop
  any remaining sandboxes in the server's lifespan shutdown. Set `ttl_s` so the provider reclaims leaked sandboxes.
- **Check `return_code` and `error_type` on every `exec` result.** A non-`None` `error_type` (for example a timeout)
  means the sandbox did not report a process exit code. Treat `stdout`/`stderr` as optional (`result.stdout or ""`).
- **Separate infrastructure failures from task failures.** When verification is inconclusive (sandbox start, exec,
  or provider error), retry on a fresh sandbox a bounded, configurable number of times
  (`inconclusive_verification_retries`). When no grade is possible, report a typed ungraded failure, or return a
  verification result with `mask_sample: true` and a `failure_kind`. Only `mask_sample` excludes a result from the
  score. A row with `evaluation_completed: false` alone still counts. Keep genuine wrong answers as unmasked zeros.

## Common Commands for Building & Testing Environments

```bash
# Setup
uv venv && uv sync --extra dev
pre-commit install

# Run servers
gym env start \
    --resources-server example_single_tool_call \
    --model-type vllm_model

# Run tests for a specific server (creates .venv per server, installs deps, runs pytest)
# First run is slow. Use skip_venv_if_present to reuse a .venv that has the .nemo-gym-setup-complete marker.
gym env test --resources-server example_single_tool_call

# Run all server tests (slow: one venv per server, so it needs an explicit opt-in)
gym env test --all

# Run core library unit tests
pytest tests/unit_tests/ -x

# Run a single test file
pytest tests/unit_tests/client/test_openai_client.py -x

# Lint and format
ruff check --fix .
ruff format .

# Pre-commit (runs ruff, formatting, custom hooks)
pre-commit run --all-files

# Check server health
gym env status

# Collect rollouts and score them (gym <group> --help lists every command)
gym eval run --config ...
gym eval profile ...

# Dev test (runs the core unit tests with coverage: pytest --cov)
gym dev test

# Dump merged config
gym env resolve --config ...
```

## Where code and tests go

- New library code goes into the package of `nemo_gym/` whose job it is, never at the `nemo_gym/` root. The root
  holds only package-wide modules: `__init__.py`, `package_info.py`, `_public_api.py` and `_moved_paths.py`. A
  helper that imports nothing from `nemo_gym` goes into `nemo_gym/utils/`.
- Core unit tests mirror the package they test: a test of `nemo_gym/<package>/<module>.py` goes in
  `tests/unit_tests/<package>/`, and a subpackage gets its own folder where it has many tests
  (`tests/unit_tests/data/tasks/harbor/`). Put a test with the module it is about; when it exercises several, pick
  the one the test is named for.
- Two folders have no `nemo_gym` package. `tests/unit_tests/tooling/` holds tests of `scripts/`, `docker/`, packaging
  and CI configuration; it cannot be named `scripts/`, because pytest's `norecursedirs` skips that name and the tests
  would silently stop running. `tests/unit_tests/benchmarks/` holds core-suite tests of benchmark and resources server
  code.
- Only tests of the `nemo_gym/` root modules and repository-wide checks stay flat in `tests/unit_tests/`.
- `tests/` itself holds only the suites (`unit_tests/`, `functional_tests/`, `e2e/`), the shared `conftest.py`, and
  `tests/helpers/`: setup and assertions that tests in several places import, such as core unit tests and server
  tests, or the tests of several servers. A helper used by one folder's tests stays beside them.
- Every folder of test modules has an `__init__.py`, so pytest imports each test under its package name and test
  modules in different folders can share a file name.
- A fixture lives in a `fixtures/` folder beside the tests that read it. A fixture that tests in several packages
  read stays in `tests/unit_tests/fixtures/`.
- Tests find the repository root with `Path(__file__).resolve().parents[N]`, where N is the test's folder depth
  under the repository root. When you move a test, update N, the test's imports from other tests, its fixture paths,
  its key in `scripts/ci/core_test_durations.json`, and any path built from separate segments, such as
  `root / "tests" / "unit_tests" / "fixtures"`.

## Imports from nemo_gym

- Code outside `nemo_gym/` and its tests (servers and their tests, benchmarks, scripts, and code samples in docs
  and skills) imports public names from the package's public API: `from nemo_gym.<package> import Name`. If such
  code needs a name the package does not export, add it to the package's `_PUBLIC_API` in its `__init__.py` rather
  than importing the submodule. `scripts/migrate_imports.py` writes this form, and a unit test checks it.
- A subpackage that is a namespace of its own, such as a task format (`nemo_gym.data.tasks.harbor`), has its own
  public API. Code outside `nemo_gym/` imports that format's names from the subpackage, not from the parent
  package, so a name such as `load_task` keeps the format in its import and cannot collide with another format's.
- Code inside `nemo_gym/` and its tests (`tests/`) imports from the module that defines each name
  (`from nemo_gym.<package>.<module> import Name`), never a package's public API, so the import-linter contract in
  `pyproject.toml` sees every dependency and a test reads what it patches. A package imports only packages below it.
- A `mock.patch` or `monkeypatch.setattr` target names the module the code under test looks the name up in: the
  module that defines it, or the module that imports it by name and calls it. Never a package's public API or an
  old path.

## Code Style

- `pyproject.toml` is authoritative for Python, Ruff, formatter, and coverage settings;
  `.pre-commit-config.yaml` is authoritative for the hooks that enforce them.
- Line length: 119
- Python 3.13.14+, async-first
- Ruff for linting and formatting (double quotes, isort)
- Prefer the smallest clear implementation that satisfies current requirements. Do not add abstractions, options,
  dependencies, or layers for hypothetical future needs.
- Simplicity means obvious code, not merely fewer lines. Preserve required behavior, compatibility, performance, and
  observability; extract helpers when they genuinely improve clarity or reuse.
- Add parameter and return annotations to new or changed public functions and methods, and explicit types to public
  dataclass and Pydantic fields. Avoid `Any` at public boundaries when a concrete model, protocol, `TypedDict`, or
  `object` plus narrowing expresses the contract.
- Annotations on lines you add, change, or move, including code moved unchanged into a new file, follow current Python
  typing guidance for the Python version in `pyproject.toml`, not forms the `typing` docs mark as deprecated or
  superseded; for example, `X | None` over `Optional[X]`, `A | B` over `Union[A, B]`, and `list[int]` over
  `List[int]`. You may also update annotations elsewhere in a function or class you already edit. Converting
  annotations in code the change does not otherwise touch belongs in a separate PR.
- Mypy is available as a development dependency but is not a repository-wide strict CI gate. Run it on a focused area
  when that area is already type-checkable; do not claim repo-wide `mypy --strict` compliance.
- Public APIs and objects included in generated reference docs need useful docstrings. Comments should explain intent,
  invariants, or tradeoffs rather than narrating the code. Describe the behavior and the contract, not the provider,
  hosted endpoint, or model where the behavior was seen; that evidence goes in the PR description or test data. Code
  that integrates one provider may name it.
- Use keyword-only arguments for new public parameters that are easy to swap or misread, especially repeated same-type
  values and boolean controls.
- Use module loggers for library and server diagnostics. Direct console output is acceptable in CLI/user-facing paths;
  do not impose a blanket ban on `print()` copied from another repository.
- Raise specific exceptions with actionable context. Broad exception handling is appropriate only at a deliberate
  request, task, or process boundary where the error is logged, translated, or preserved for the caller.
- CI reads the coverage threshold from `[tool.coverage.report].fail_under` via `scripts/ci/cov_fail_under.py`; do not
  hard-code a second threshold in contributor guidance.

## Pre-commit Hooks

Notable custom hooks that auto-modify files:
- `add-verified-flag`: Adds `verified: false` to new resources server YAML configs (`verified: true` means the benchmark has been baselined and reviewed; new servers start as `false`)
- `update-readme-table`: Updates the environment list in root README.md
- `ruff-format`: Auto-formats code

First run may fail as hooks modify files. Stage the changes and commit again.

To avoid committing unrelated auto-fixes from other servers, scope pre-commit to your files:
```bash
pre-commit run --files resources_servers/my_benchmark/**/*
```
If hooks modify files in other directories, discard those changes:
```bash
git checkout -- resources_servers/other_server/
```

## Cluster / HPC Gotchas

- **Ray socket path length**: On systems with long working directory paths (e.g. Lustre mounts), Ray's AF_UNIX socket paths can exceed the 107-byte Linux limit. Fix: `RAY_TMPDIR=/tmp` before running tests or `ray.init()`.
- **`gym env test` venv isolation**: `gym env test` creates isolated venvs per resources server. `os.environ` changes in Python don't propagate — set env vars externally (e.g. `RAY_TMPDIR=/tmp gym env test ...`).
