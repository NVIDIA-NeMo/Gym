# Contributing to NeMo Gym

Welcome! We are excited to have you contribute to NeMo Gym. Whether you are adding new training environments, integrating RL frameworks, improving documentation, or fixing bugs, your contributions help advance RL training.

## High Priority Contributions

**New Environments**
- Novel training environments (coding, reasoning, tool use, games, and so on)
- Benchmark integrations (SWE-Bench, Tau Bench, and so on)

Refer to the [Environment Contribution Guide](https://docs.nvidia.com/nemo/gym/latest/contribute/environments) for detailed guidance.

**RL Framework Integrations**
- Integration for new RL training frameworks (TRL, SkyRL, and so on)

Refer to the [RL Framework Integration Guide](https://docs.nvidia.com/nemo/gym/latest/contribute/rl-framework-integration) for detailed guidance.

**Always Welcome**
- Documentation and Tutorials
- Bug Fixes
- Features and Enhancements

### Before Contributing

- **Bug reports**: Include reproduction steps and environment details
- **Features and breaking changes**: Open an issue to discuss before implementing
- **Environment behavior changes**: Require careful consideration as they affect versioning and result comparability

**Not sure where to start?** Refer to our [open issues](https://github.com/NVIDIA-NeMo/Gym/issues) or create a new issue to discuss your idea.

## Pull Requests

- For normal authored PRs, use a Conventional Commit-style title:
  `type(optional-scope): imperative summary`. Common types are `feat`, `fix`,
  `docs`, `test`, `refactor`, `perf`, `build`, `ci`, and `chore`. Use `design`
  for a design-only proposal, which normally carries the `docs` type label.
  Generated release and cherry-pick PRs may keep their generated title format.
- Explain what changed and why, link the relevant issue or explain why one is
  unnecessary, list the exact validation performed, and include rollout
  evidence or a justified `N/A`. State any compatibility, migration,
  configuration, or benchmark-result impact.
- Keep incomplete work as a draft. Mark it ready only after reviewing the final
  diff and recording the applicable local checks.
- Select one applicable type label and one dominant `area:*` label from the
  [repository's live labels](https://github.com/NVIDIA-NeMo/Gym/labels). Drafts normally have no state label; add
  `needs-review` when the PR is ready. If you cannot apply labels, list the
  proposed labels in the PR body for a maintainer.

### Development Workflow

For a small, self-contained change, open a single PR:

1. Create a feature branch: `git checkout -b <username>/<feature>`
2. Make changes with tests.
3. Run the [local checks](#continuous-integration-ci) that apply to your diff.
4. Commit with sign-off: `git commit -s -m "Your message"`
5. Push and open a PR, and ensure all CI checks pass.
6. Address review feedback and iterate.

### Stacked Pull Requests

For larger changes, NeMo Gym uses [GitHub Stacked PRs](https://github.github.com/gh-stack/): a chain of branches where each PR targets the branch below it, so each layer is reviewed as its own focused diff. See GitHub's [Stacked PRs overview](https://github.github.com/gh-stack/) for the concept and PR UI; the mechanics of the `gh stack` CLI in this repo follow.

#### Prerequisites

Install the [GitHub CLI](https://cli.github.com/) (`gh`) v2.0 or later, the `gh stack` extension, and the agent skill:

```bash
gh extension install github/gh-stack
gh skill install github/gh-stack gh-stack   # vendored under .agents/skills/gh-stack/; this installs it for your agent
```

> [!WARNING]
> `gh stack` requires OAuth. Personal Access Tokens are rejected during the private preview. If `gh auth status` shows a `github_pat_…` token, `submit`/`push`/`sync` fail with exit code 9. Re-authenticate with the web flow: `gh auth login`, then GitHub.com, HTTPS, "Login with a web browser".

A stack is created in the repo you push to, and that repo must have the preview enabled, so push your branches to the remote that points at `NVIDIA-NeMo/Gym`. That needs write access to the repository; from a fork, open a single PR instead. With multiple remotes, set the target once (or pass `--remote <name>` on each command) and enable conflict memory so commands do not prompt:

```bash
git config remote.pushDefault upstream   # the remote pointing at NVIDIA-NeMo/Gym
git config rerere.enabled true
```

#### Create a Stack

Build the stack bottom-up, one logical change per branch, where each branch depends on the one below it. Keep a contribution self-contained (land code together with its tests in a single PR) and stack genuinely dependent follow-ups, such as documentation, on top.

```bash
# Bottom layer: the contribution (resources server, agent config, and its tests) as one branch.
gh stack init -p <user>/my-env contribution
git add resources_servers/my_env/
git commit -s -m "feat: add my_env environment and tests"

# Next layer: a follow-up that depends on the contribution above.
gh stack add docs
git add fern/versions/latest/pages/environment-tutorials/my-env.mdx
git commit -s -m "docs: document my_env"

# Push every branch and open a draft PR per layer (--auto titles them).
gh stack submit --auto

# Inspect the result (always --json; bare `view` opens a TUI).
gh stack view --json
```

`submit` sets each PR's base to the branch below it and links them as a stack on GitHub. Run every `gh stack` command non-interactively: pass branch names to `init`/`add`/`checkout`, `--auto` to `submit`, and `--json` to `view`. Without these flags the commands prompt or open a TUI and hang.

#### Update a Stack

Make a change on the branch it belongs to, then rebase the layers above it:

```bash
gh stack down              # or: gh stack checkout <branch|pr-number>
git add <files> && git commit -s -m "..."
gh stack rebase --upstack  # replay the layers above onto the change
gh stack push
```

After a PR merges, sync to fast-forward the trunk and rebase the rest of the stack:

```bash
gh stack sync --prune      # fetch, rebase, push, drop merged branches
```

On a rebase conflict (exit code 3), resolve the listed files, `git add` them, then `gh stack rebase --continue` (or `--abort`). Merging is done from the GitHub PR UI; CLI merge is not supported yet.

#### Command Reference

The vendored skill (`.agents/skills/gh-stack/SKILL.md`) carries the full reference, exit codes, and non-interactive rules for agents.

| Task | Command |
|------|---------|
| Start a stack | `gh stack init -p <prefix> <branch>` |
| Add a layer | `gh stack add <suffix>` |
| Push and open PRs | `gh stack submit --auto` |
| Inspect state | `gh stack view --json` |
| Navigate | `gh stack up` / `down` / `top` / `bottom` |
| Rebase after a lower-layer edit | `gh stack rebase --upstack` |
| Sync after merges | `gh stack sync --prune` |

See the [gh-stack documentation](https://github.github.com/gh-stack/) for the full feature set.

## Use of AI and LLM Tools

We encourage contributors to use AI coding assistants (Cursor, Claude, Codex, OpenCode, and similar)
where they genuinely help, but AI assistance does not replace human understanding, judgment, and
accountability.

**Guiding principle:** Prefer contributions where your review and ownership clearly outweigh the
maintainer review burden. You are responsible for every line of code you submit, regardless of
whether you or an AI tool wrote it.

The quality bar for PRs (focused diffs, real rollouts for environment and agent work, CI-aligned local checks, substantive tests) lives in [`AGENTS.md`](./AGENTS.md), so coding agents and humans share one source of truth. The vetted agent skills are under [`.agents/skills/`](./.agents/skills/).

### When We Request Changes

When a pull request or issue appears to be a low-effort, AI-generated submission, maintainers will request changes and explain what needs to improve. If the feedback goes unaddressed, or the contribution is clearly unreviewed bulk output with no path to the quality bar, it may be closed. Common indicators that prompt a change request include:

- Boilerplate or generic code that ignores project conventions
- PRs that do not pass CI or pre-commit checks
- Descriptions or comments that are clearly unreviewed LLM output
- Bulk "improvements" with no corresponding issue or discussion

This is not about policing tool usage. It is about maintaining the quality bar that the community and maintainers depend on.

## Licensing of Contributions

NeMo Gym is licensed under the **Apache License, Version 2.0** (see [`LICENSE`](./LICENSE)).
We accept contributions **only** under the terms of the Apache-2.0 license. By
submitting a contribution, you agree that:

- Your contribution is your own original work (or you have the right to submit it),
  and it is licensed to the project and its users under Apache-2.0.
- Every new source file you author carries the standard NVIDIA SPDX header:

  ```text
  # SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
  # SPDX-License-Identifier: Apache-2.0
  ```

- Do **not** introduce code under a license incompatible with Apache-2.0
  (e.g. GPL/LGPL/AGPL or a proprietary/custom source license) into the main tree.
- If you must vendor third-party code, it has to be under an Apache-2.0-compatible
  license, its original notices must be preserved, any file you modify must retain
  the upstream notice and add an NVIDIA `SPDX-License-Identifier: Apache-2.0`
  modifications block, and the component must be recorded in
  [`ATTRIBUTIONS.md`](./ATTRIBUTIONS.md). See
  `resources_servers/toolsandbox/tool_sandbox/VENDORING.md` for a worked example.

## Development Setup

External contributors should fork Gym, clone their fork as `origin`, and add
`NVIDIA-NeMo/Gym` as `upstream`. Contributors with repository write access may
clone it directly as `origin`. In either case, create a focused branch from the
current authoritative default branch (`upstream/main` for a fork or
`origin/main` for a direct clone) rather than developing on `main`.

**Quick Start:**

```bash
# Install uv 0.13.4 or newer (required by the managed lockfiles).
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env

# External contributors: clone your fork, then add the upstream repository.
git clone https://github.com/YOUR-USERNAME/Gym.git
cd Gym
git remote add upstream https://github.com/NVIDIA-NeMo/Gym.git

# With write access, use https://github.com/NVIDIA-NeMo/Gym.git as the clone URL
# and omit the `git remote add upstream` step.
uv venv --python 3.13.14 && source .venv/bin/activate
uv sync --extra dev --extra telemetry --extra mlflow --extra wandb
pre-commit install
```

Existing contributors using an older uv release should run `uv self update`
(or rerun the installer), then verify `uv --version` is at least 0.13.4. The
managed lockfiles reject older uv versions; no lock regeneration is needed
when upgrading uv.

The `dev` extra provides development tools, but it does not install the optional
SDKs exercised by the core unit tests. Include `telemetry`, `mlflow`, and `wandb`
as above so their installed-dependency tests run rather than fail or skip.
To run the same non-sandbox unit tests as CI from the repository root:

```bash
./scripts/ci/core_unit_tests.sh
```

For the complete unit suite, also install the sandbox provider SDKs:

```bash
uv sync --extra dev --extra telemetry --extra mlflow --extra wandb \
  --extra sandbox --extra openshell
gym dev test
```

`--extra all` is not a substitute: it includes `dev`, `mlflow`, `sandbox`, and
`wandb`, but not `telemetry` or `openshell`. The `vllm` extra is not required for
these unit tests.

To work on servers that use Ray, or run the Ray-dependent unit tests, add `--extra ray` to `uv sync`.

Two more commands help while developing:

```bash
coverage html      # HTML coverage report after `gym dev test`
gym env resolve    # print the config as NeMo Gym resolves it
```

Cloning a public repository over HTTPS needs no GitHub credentials. If you have
an SSH key registered with GitHub, you can use `git@github.com:OWNER/Gym.git`
instead, replacing `OWNER` with your username or `NVIDIA-NeMo` as appropriate.

## DCO and Commit Signing

All NeMo Gym contributions require DCO sign-off (`git commit -s`). Cryptographic commit signing (SSH or GPG, `-S`) is optional and not enforced by CI.

### Quick Setup (required)

```bash
# Set your identity (use your GitHub email)
git config --global user.name "Your Name"
git config --global user.email "your@github-email.com"
```

Every commit must be signed off with `-s`:

```bash
git add .
git commit -s -m "Your commit message"

# The -s flag adds this line automatically:
# Signed-off-by: Your Name <your@email.com>
```

In VS Code or Cursor, you can set `"git.alwaysSignOff": true` so the IDE adds the trailer for you.

### Troubleshooting DCO

If the DCO check reports a missing sign-off and you have not pushed yet:

```bash
# Fix the last commit
git commit --amend -s --no-edit

# Fix multiple local commits
git rebase --signoff HEAD~3  # Adjust number as needed
```

The commands below use `origin/main` as the base. If you work from a fork, `origin` is your fork, so use `upstream/main` instead.

If you already pushed to your PR branch: force-pushing is disallowed on branches in the upstream `NVIDIA-NeMo/Gym` repo. If your PR branch is in a fork and your fork allows force pushes, you can re-sign commits locally and push with `--force-with-lease`; otherwise, push the signed history to a new branch and update the PR.

```bash
# Option 1: Re-sign commits locally, then push to a new branch and update your PR
git rebase --signoff origin/main
git push origin HEAD:your-user/your-feature-dco-fix

# Option 2: Squash into one signed commit on a fresh branch
git checkout -b your-feature-dco-fix origin/main
git merge --squash your-feature-branch
git commit -s -m "Your commit message"
git push -u origin your-feature-dco-fix

# Option 3 (forks only): Re-sign and force-push to the same branch
git rebase --signoff origin/main
git push --force-with-lease
```

### Optional: Cryptographic Commit Signing (SSH or GPG)

Not required for merge. If you want GitHub to show commits as "Verified":

```bash
# SSH signing (recommended)
git config --global commit.gpgsign true
git config --global gpg.format ssh
git config --global user.signingkey ~/.ssh/id_ed25519.pub
```

Add the same public key in [GitHub Settings → SSH and GPG keys](https://github.com/settings/keys) as a Signing Key, then commit with `-s` as usual (add `-S` only if you want to force a signed commit from the CLI).

For GPG instead of SSH: generate a key, set `user.signingkey` to the key ID, leave `gpg.format` unset, and upload the public key under GitHub GPG keys.

## Code, Documentation, and Tests

- Before changing established behavior, briefly review the relevant history of
  the affected code. Start with `git log --oneline -n 10 -- <path>`; for a
  non-obvious line or small range, use
  `git blame -L <start>,<end> -- <path>`. When a relevant commit links a PR or
  issue, read that discussion for compatibility constraints or corner cases
  that may not yet be documented. If a constraint still applies, preserve it
  in a regression test, documentation, or a focused code comment so future
  contributors do not have to rediscover it.
- Follow the code-style rules in [`AGENTS.md`](./AGENTS.md). Ruff, not Black,
  owns Python linting and formatting; `pyproject.toml` and
  `.pre-commit-config.yaml` are the enforced configuration. Annotate new or
  changed public boundaries and document generated public APIs; mypy is useful
  for focused type-checkable areas but is not a repository-wide strict CI gate.
- This repository is public. Do not publish NVIDIA internal or confidential
  information, including internal URLs, employee filesystem paths, private
  dataset or checkpoint details, or personal access contacts. Before merge,
  review docs, comments, scripts, configs, example data, logs, and screenshots
  against the [public repository content guidelines](#public-repository-content).
- Every change must assess whether tests and documentation need updating. State
  what was added or changed, or record a justified `N/A` in the PR body.
  Significant user-facing features should document their motivation,
  configuration or API, and an executable usage example.
- Put deterministic shared-library behavior in `tests/unit_tests/` and
  component behavior in that component's isolated test suite. Behavior-changing
  environment or agent work also requires a representative model rollout and
  inspection of agent and verifier behavior.
- When renaming a public symbol, configuration key, CLI flag, file, or path,
  search and update affected docs, docstrings, examples, scripts, configs, and
  tests. Add compatibility aliases, migration notes, or documentation redirects
  when users may still depend on the previous name.

### Contributing Documentation

You do not need Fern dashboard org membership to contribute docs.

1. Edit MDX under `fern/versions/latest/pages/`.
2. If you add a page that is not auto-discovered, update the bleeding-edge nav in [`fern/versions/main.yml`](./fern/versions/main.yml). Folders mounted with `title-source: frontmatter` usually pick up new pages automatically; otherwise add a `- page:` entry under the right section. See the [Fern docs README](https://github.com/NVIDIA-NeMo/Gym/blob/main/fern/README.md) and the `nemo-gym-docs` skill.
3. Open a pull request from a fork or branch.
4. Rely on CI: `fern check` and the automatic Fern preview comment use the repository `DOCS_FERN_TOKEN`, including for fork PRs.

To test documentation locally, follow the [Fern docs README](./fern/README.md):

- For local documentation previews, ensure Node.js 22+ is installed.
- From the repository root, run `make docs-login` once to provision and authenticate Fern.
- From the repository root, run `make docs` to generate the API reference and start the local preview.
- After the initial generation, prose-only changes can use `cd fern && npm run dev`.

If the docs check fails, the common causes are missing docstrings in public functions, broken Markdown links in the README or tutorials, and invalid MDX syntax.

Full `make docs` and library autodoc (`fern docs md generate`) may require membership in the Fern `nvidia` organization if you hit `HTTP 403: User does not belong to organization`. To request it, open a [GitHub issue](https://github.com/NVIDIA-NeMo/Gym/issues/new/choose) on NVIDIA-NeMo/Gym. Suggested title: `Fern nvidia org access request`. Add the `community-request` label if you can, and say you need Fern dashboard membership for local autodoc. Maintainers triage the request. NVIDIA employees with NVIDIA Slack can also ask in `#fern`; that channel is not required for external contributors.

### Public Repository Content

NeMo Gym's repository and documentation site are public. Do not include NVIDIA internal or confidential information. Before merging, authors and reviewers must check documentation, code comments, scripts, configs, example data, logs, and screenshots for information that is not approved for public release:

- Keep internal hostnames and URLs, private repository and issue links, employee filesystem paths, deployment identifiers, and non-public dataset or checkpoint details in approved private systems. Use portable paths, placeholders, or documented public resources in repository examples.
- Do not name individuals or publish personal handles or email addresses as contacts for credentials, access approvals, restricted artifacts, or internal support. Use a team-owned support route approved for public use.
- Give readers a public entry point, such as [maintainer issues](https://github.com/NVIDIA-NeMo/Gym/issues/new/choose), for general setup questions. Keep internal access instructions in private systems; exchange credentials and restricted policy contents through approved private channels.
- Use placeholders or environment-variable references for credentials, and review copied output and screenshots for secrets or internal details.

Preserve public contributor attribution and required license notices. Document access restrictions accurately without exposing the restricted material.

## Dependencies

- Declare each new import in the narrowest appropriate dependency file. Keep
  environment-, agent-, and model-specific packages in that component's
  `pyproject.toml` (with its `uv.lock`); add a root dependency only when shared
  Gym runtime code requires it.
- Root dependencies in `pyproject.toml` must record why they are needed, when
  they were updated, and their license. Do not introduce a license incompatible
  with Apache-2.0.
- When root dependency resolution changes, run `uv lock` and commit both
  `pyproject.toml` and `uv.lock`. Run the focused install and tests for the code
  path that imports the dependency. Then update the component locks as described in
  [Component Dependencies and Locks](#component-dependencies-and-locks).
- Guard or defer optional imports so the base package remains importable, and
  raise an actionable error when the integration is selected without its
  extra. Skip tests only when they genuinely require an unavailable optional
  dependency or external tool.

### Component Dependencies and Locks

Each component (a resources server, agent server or model server) is an independent project with a committed `pyproject.toml` and `uv.lock`. When a server starts, NeMo Gym sets up that component's own virtual environment with `uv sync --locked --inexact`; stale committed locks fail that component setup. This is separate from the contributor install in [Development Setup](#development-setup). The uv 0.13.4 minimum stated there also brings the corrected certificate trust store. Custom components and new scaffolds without a lock retain dependency resolution from their `pyproject.toml` or `requirements.txt`.

Select optional extras per component in the environment configuration (paths are `<server_type>/<component>`):

```yaml
component_extras:
  resources_servers/interactive_browser: [lexmount]
  responses_api_agents/haystack_agent: [example-tools]
```

Only the named component receives these extras. Component setup preserves additional packages already installed in the environment. To remove them, recreate the component venv or run an exact `uv sync --locked` with the selected extras.

Parent OpenAI, Ray, provider, and telemetry requirements are verified after sync. When the committed lock cannot satisfy the parent's installed requirements, component setup resolves the component with those inherited requirements and rechecks the result. This compatibility path leaves the committed lock unchanged and reuses the compatible environment on later starts while the lock and parent contract match. Sync failures, inaccessible sources, and stale locks do not trigger this path.

`UV_INDEX_URL`, `UV_EXTRA_INDEX_URL`, `UV_DEFAULT_INDEX`, and `UV_INDEX` are supported: setup validates and exports the committed lock, then installs its pinned versions through the configured indexes. Mirror users must provide the locked distributions.

After changing root dependencies or resolver policy, update all managed locks:

```bash
python scripts/component_locks.py --update
python scripts/component_locks.py
```

Component exceptions to the root uv policy are recorded in `scripts/component-lock-policy.json`. The COMET-based `wmt_translation` and `longmt_eval` components use Transformers 4 and Hugging Face Hub below 1 to preserve COMET 2.2.7's supported encoder and download APIs. These isolated components explicitly replace the shared Transformers 5 floor; other components retain it. CI checks every lock on Linux and macOS, and `Nemo_CICD_Test` requires both checks to succeed.

## Continuous Integration (CI)

Gym has three CI entry points:

1. **PR-triggered checks** — lint, copyright, secrets, DCO, and the Fern preview build/comment workflows run from pull-request activity outside the mirrored main CICD pipeline.
2. **Main Gym CICD** — `cicd-main.yml` runs on mirrored PR branches and pushes to `main`, and also on a four-hour schedule or manual dispatch. Its unit and component scope follows the change classifier; scheduled and manual runs add configured container and GPU E2E coverage.
3. **Unconditional full suite** — `full-test-suite.yml` runs every four hours or by manual dispatch, without change detection.

For mirrored PR pushes, main Gym CICD resolves the PR merge commit once and uses that exact revision for change detection, builds, and tests. A stale mirror or unavailable merge commit fails revision selection rather than testing the unmerged PR head. Main pushes, scheduled/manual runs, and merge-queue runs retain their event revision.

**Triggering trusted CI (`/ok to test`):** The mirrored Gym CICD and Fern
workflows run automatically for verified commits from NVIDIA-NeMo members. If
your commits are unverified, or you are an external contributor, these trusted
workflows do not start until a qualified NVIDIA-NeMo vetter comments
`/ok to test <full commit SHA>` on the PR. Use the full 40-character SHA
(`git rev-parse HEAD`), not an abbreviation. Approval applies to the current
head; after an unverified head changes, a qualified vetter must approve the new
full SHA.
GitHub-hosted checks such as lint, copyright, secrets, DCO, and the Fern preview
may still run directly. The trust gate prevents unreviewed contributor code
from executing on NVIDIA runners.

The same approval also starts the `Suggest Reviewers` workflow
(`.github/workflows/suggest-reviewers.yml`). It runs on the `pull-request/<n>`
mirror push and requests reviewers from the `# suggest:` lines in
`.github/CODEOWNERS`. Suggestions are advisory and not a merge requirement, and
draft PRs are skipped. To re-run it for an open PR, dispatch
`gh workflow run suggest-reviewers.yml -f pr_number=<n>`.

Run the checks applicable to your diff before you push:

```bash
pre-commit run --all-files                              # every change
gym dev test                                           # shared core behavior
gym env test +entrypoint=resources_servers/your_server # one component
gym env test +entrypoint=resources_servers/your_server \
  +should_validate_data=true                           # legacy resource-server data contract
gym env test --all                                     # all server components; expensive
python3 tests/unit_tests/test_fern_docs_links.py        # Fern internal links
make docs-check                                        # Fern configuration
```

The Fern commands require Node.js 22 or newer; see `fern/README.md` for setup
and preview instructions.

Use targeted tests for focused changes. The full local commands are appropriate
when the diff or risk warrants their cost; they are not required for a docs-only
change.

### Checks That Run on Every Pull Request

| Check | Workflow | What it enforces |
|-------|----------|------------------|
| **Copyright** | `copyright-check.yml` | New source files have the Apache 2.0 SPDX header (see below). |
| **Code linting** | `code-linting.yml` | `pre-commit run --all-files` passes for all configured hooks (see table below). |
| **Fern docs** | `fern-docs-ci.yml` | Checks internal links and runs `npm run check`; triggered by Fern content, its link test, or the workflow itself. |
| **Unit tests** | `unit-tests.yml` | Smart change detection selects the test scope, then runs it (see below). |

**Pre-commit hooks** (from `.pre-commit-config.yaml`):

| Hook | What it checks |
|------|----------------|
| `end-of-file-fixer` | Python files end with a newline |
| `trailing-whitespace` | No trailing whitespace in Python files |
| `ruff` (lint) | Python linting, with auto-fix |
| `ruff` (imports) | Import ordering (`--select I`), with auto-fix |
| `ruff-format` | Code formatting |
| `no-underscore-md` | No underscores in Markdown filenames (use hyphens) |
| `add-verified-flag` | New resources server YAML configs get `verified: false` injected automatically |
| `update-readme-table` | Root `README.md` environment table kept in sync |

Hooks that auto-modify files (`ruff`, `ruff-format`, `add-verified-flag`, `update-readme-table`) may fail the first run while they rewrite files — stage the changes and commit again.

**Every new source file must include the Apache 2.0 header using the comment syntax for that file type:**

```python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
```

The implementation in `.github/actions/classify-changes/action.yml` is
authoritative. In summary, `unit-tests.yml` selects this scope:

| Changed files | Test scope |
|---------------|------------|
| Only `**.md`, `fern/**`, `LICENSE`, `benchmarks/**` | **CI docs-classified** — unit tests are skipped |
| Only `resources_servers/**`, `responses_api_agents/**`, `responses_api_models/**` | **Server-only** — core and sandbox coverage plus changed-component tests |
| Anything else (core library, CI, scripts, and so on) | **Full suite** — core and sandbox coverage plus all 8 server shards |

Priority is `other > server > doc`: a PR touching both a server file and a core
file triggers the full suite. The full suite splits resources servers, agent
servers, and model servers across **8 parallel shards**. Every discovered
component needs an isolated test suite; missing or failed tests fail the shard.
With `fail_on_total_and_test_mismatch=true`, CI also rejects modules that cannot
enter the test set, such as a component missing its `README.md`.

The CI docs-classified bucket includes executable files under `benchmarks/**`.
When a benchmark preparation script or test changes, run its targeted
preparation and tests locally even though the path classifier skips unit tests.
For a server-only change, use
`gym env test +entrypoint=<resources_servers|responses_api_agents|responses_api_models>/<name>`;
`--resources-server <name>` is shorthand for resources servers only.

### Checks a New Environment or Benchmark Must Satisfy

New complete environments and benchmarks use the manifest-backed onboarding
workflow documented in the
[Environment Contribution Guide](https://docs.nvidia.com/nemo/gym/latest/contribute/environments):

```bash
gym env validate --sync your_environment
gym env test your_environment
gym env publish your_environment
```

Before review, the manifest and its Gym configuration must agree, licensing
metadata must be complete, the resources server must export a passing verifier
fixture, and the workload must include at least one representative input. Each
new component also needs tests for its behavior.

For behavior-changing environment or agent code, run a representative real
smoke rollout with a model and inspect the agent and verifier behavior. Record
the evidence in the PR. Saving rollout artifacts in the repository is optional,
and a full evaluation, reward profile, or training run is not a merge gate for
training environments. Fixed evaluation benchmarks must follow the reward-
profiling requirements in the linked Environment Contribution Guide.

Standalone resources-server configs without a workload manifest remain on the
legacy validation path. Run:

```bash
gym env test +entrypoint=resources_servers/your_server \
  +should_validate_data=true
```

That legacy data validator requires exactly five rows in `data/example.jsonl`,
`data/example_metrics.json` with `"Number of examples": 5`, and exactly five
rows in `data/example_rollouts.jsonl`. It also rejects `*conflict*` artifacts
and requires dataset license fields and a config `domain`. New source files
need the SPDX header, and the server needs at least one test. New legacy configs
start with `verified: false`; maintainers change that only after baselining.

A resources server that only manifest workloads use is validated through those
manifests instead. The same command checks every manifest workload that names
the server, without downloading its dataset, runs the server's committed
verifier fixture against each workload's reward contract, and rejects
`*conflict*` artifacts. This applies when at least one manifest workload names
the server and `data/` holds neither `example_metrics.json` nor
`example_rollouts.jsonl`; either file keeps the server on the legacy five-example
contract above. Do not create legacy artifacts solely to make a manifest
workload look like an unmigrated server.

### Periodic and On-Demand Coverage

`cicd-main.yml` runs periodically and on demand in addition to its mirrored-PR
and `main` triggers. Its scheduled/manual path adds the configured container
build and GPU E2E coverage.

The current GPU coverage is the **GPU E2E - Qwen vLLM rollout** job
(`tests/e2e/gpu_e2e_test.sh`, `Qwen/Qwen2.5-0.5B-Instruct`), which builds the
Gym container and runs a live vLLM rollout end to end. To exercise this path
for an inference or container change, manually dispatch `cicd-main.yml`
instead of waiting for the next four-hour schedule.

**Workflow:** `full-test-suite.yml` — runs every four hours and by manual
dispatch, with no change detection:

- **Core tests** — the same pytest markers as PR CI (`-m "not sandbox"` then `-m sandbox`).
- **Server suite** — the same 8-shard run with `fail_on_total_and_test_mismatch=true`.
- **Wheel install test** — builds the wheel, installs it in a fresh venv against a mock inference endpoint, and runs `ng_help`, `ng_dump_config`, `ng_init_resources_server`, `ng_run`, and `ng_collect_rollouts` end-to-end.
- **Slack notification** — reports failures for eligible `main` or release refs;
  a manually dispatched run may disable notification.

## Troubleshooting

Tests fail locally but not in CI:

- Check the Python version (3.13.14 or newer).
- Install the extras from [Development Setup](#development-setup); the `dev` extra alone leaves some core tests failing or skipped.
- Run in a clean environment.

Async tests fail:

- Use `pytest-asyncio` and mark async tests with `@pytest.mark.asyncio`.
- Ensure fixtures clean up.

Pre-commit hooks fail:

- Run `pre-commit run --all-files` to run every hook by hand; hooks that rewrite files may fail the first run, so stage the changes and commit again.
- `ruff check --fix .` fixes lint findings and `ruff format .` fixes formatting.
- Add the copyright header to new files.

## Pull-request reviews

Comment `/review` on a pull request for the formal review service. Use
`/review mode=strict` for deeper analysis, or add `model=claude` to select a
Claude reviewer instead of the default Codex reviewer. `/review help` lists
all options. Reviews are explicitly requested, not automatically run on
pull-request events.

The retired `/claude review` and `/claude strict-review` commands only reply
with migration instructions when posted as an exact command by an
owner, member, or collaborator. Other commenters, bots, and quoted mentions
do not trigger a notice. These commands never run or automatically request a review.

The repository policy lives in `.agents/skills/pr-review/SKILL.md`. The review service
must load this rubric from protected `main`, not the pull-request branch.
Before relying on repository-specific reviews, publish the rubric, register
its repository profile, and verify a Ready plugin snapshot containing it.
