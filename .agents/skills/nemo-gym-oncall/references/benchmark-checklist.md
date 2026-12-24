# Benchmark and resources server checklist

About half of on-call review is benchmark onboarding: new resources servers, ports of benchmarks from other
evaluation frameworks, and community benchmarks. The same gaps recur. Check these first, and post one inline note
per real gap. The `add-benchmark` skill is the authoring guide; this list is the reviewer's side.

## Configuration

- **Use `single_agent_turn_legacy`, not `legacy_agent`.** Check every config, including variant configs that
  inherit the block. A new `legacy_agent` config is not accepted, for security reasons. Post the migration message
  below.
- **Use repeats, not a custom agent.** When the benchmark needs repeats, the standard path with `num_repeats` beats
  a custom agent.
- **New resources server configs start at `verified: false`.** Maintainers flip it after baselining (see
  CONTRIBUTING.md).
- **Judges go through a model server.** Config keys use Gym's terms, for example `judge_model_server`, not
  `grader_server`. Renaming a key after merge is an API change, so ask before merge.

## Manifest

- **Set `licensing` to the dataset's real licence**, the one the README or the dataset card names. `unknown` is
  wrong when the README already states a licence.
- **Fill the selection fields:** `maintainers`, `capabilities`, `domains`, `requirements.gpu`,
  `requirements.network` and `primary_metric`. `unknown` is allowed for unestablished values. The
  `check-manifest-selection-fields` hook and `tests/unit_tests/tooling/test_check_manifest_selection_fields.py`
  enforce this.

## Data and preparation

- **`prepare()` must work on a clean checkout with no arguments.** That is how `gym eval prepare` calls it. A
  `prepare()` that only stages a file that already exists fails there.
- **No unused preparation paths.** Remove optional arguments that no config or Gym caller passes, and the tests
  for them.
- **Data with licence restrictions is built at run time and refused until cleared.** That data is not committed.

## Evidence (AGENTS.md: a behavior change needs a real smoke run)

- **The smoke must be a real-model run of the shipped config at the head**, or at a head whose scoring and config
  bytes are unchanged. Check this by comparing the two heads.
- **It must cover the scoring.** Rows of each label or class must actually be scored. A one-row smoke can leave
  recall, precision and F1 at 0 from zero denominators.
- **The rows go in the PR**: prompt, answer, reward, and judge output if any. Hashes alone let no reviewer check
  agent or verifier behavior.
- **The description is current**: files, CI result and smoke results.

## Code

- **Provenance.** Code copied or adapted from another framework or an upstream benchmark records the source URL,
  the commit SHA and the licence in the file header and the PR description. Keep the licence notices.
- **Terms.** Use "verifier" and "verifies", not "grader" and "grades". Use "resources server", not "resource
  server".
- **Imports.** Code outside `nemo_gym/` imports from the package's public API (`from nemo_gym.core import X`).
  Code inside `nemo_gym/` imports from the defining module.
- **Tests assert real behavior.** Flag tests that parse Gym's own CLI source, or that test internals unrelated to
  the server.
- **Locks.** When the server's `pyproject.toml` changes, or after a rebase onto a main with new root
  dependencies, `uv lock` the server.

## Shared code in a benchmark PR

A benchmark PR that also changes core files (`nemo_gym/`, `environment_servers/`, shared agents) needs those
changes split into their own PR or justified. Conflicts with other open PRs that touch the same core files are
common.

## `legacy_agent` migration message

Use the standard message when the agent is `simple_agent` or another agent with agent sessions
(`codex_sandboxed_agent`, `opencode_sandboxed_agent`, `pi_sandboxed_agent`). Fill in the files, the resources
server and the agent.

> Hi. Please point your agent to these instructions. Move this benchmark off the `legacy_agent` relay. The
> recommended way is `single_agent_turn_legacy`; we do not accept new `legacy_agent` configs, for security reasons.
>
> Background: "Choose an Environment Server" in
> https://github.com/NVIDIA-NeMo/Gym/blob/main/fern/versions/latest/pages/agent-interactions/index.mdx
>
> In this PR:
>
> 1. In `<files>`, replace the `legacy_agent` environment server with `single_agent_turn_legacy`. Point it at
>    `<resources server>` and `<agent>`.
> 2. Use https://github.com/NVIDIA-NeMo/Gym/blob/main/benchmarks/gpqa/config.yaml and
>    https://github.com/NVIDIA-NeMo/Gym/blob/main/resources_servers/mcqa/configs/mcqa.yaml as examples.
> 3. Do not add session hooks. Do not change `app.py` or the scoring.
> 4. Run `gym env validate` on the config.
> 5. Run a small real-model smoke test on the shipped config: `gym env start`, then `gym eval run --limit 5`. Add
>    the result to the description.

**Session variant**, for a custom agent that runs the whole episode in its own `run()`. Replace steps 2 and 3
with these:

> 2. `single_agent_turn_legacy` drives the agent through agent sessions, so `<agent type>` must serve the
>    episode's turn in a session (`responses()`), not run the whole episode in its own `run()`. If the agent only
>    exists to run the episode, `simple_agent` may be enough. Use `<examples>` as examples.
> 3. Do not change the scoring.

If the agent cannot serve sessions yet, ask for a tracking issue to add them.

`scripts/scan_legacy_agent.py` lists the open PRs that add the relay and shows whether each was already flagged.
Before posting in bulk, show the engineer the list and let them choose the scope (for example, active PRs
including drafts, but not stale ones).
