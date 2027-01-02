# GitHub mechanics (NVIDIA-NeMo/Gym)

## Starting CI

CI does not start for external contributors or unverified commits until a member authorizes the exact head (see
CONTRIBUTING.md, "Continuous integration"). The `nemo-gym-pr-checks-and-labels` skill covers which checks apply.

1. **Vet the head first.** Read the PR's own diff. Look for workflow files, scripts that send data out, and reads
   of secrets or environment tokens. Never authorize a head you have not read.
2. **Post `/review <full 40-char sha>`.** The review bot answers with `/ok to test` and starts an automated review.
3. **Check that CI started.** After a few minutes, the `pull-request/<n>` branch must point at the head:
   ```bash
   gh api repos/NVIDIA-NeMo/Gym/branches/pull-request/<n> --jq .commit.sha
   ```
   A 👀 reaction alone does not mean CI was authorized. If the branch did not move, post `/ok to test <full sha>`.
4. **A new head needs a new authorization.** Authors who are members may post it themselves.

The required gates on main are Lint check and Nemo_CICD_Test.

## Approving and queuing

```bash
gh pr review <n> --repo NVIDIA-NeMo/Gym --approve --body "<one or two sentences on what was checked>"
gh pr merge <n> --repo NVIDIA-NeMo/Gym --auto --squash --match-head-commit <sha>
```

Main uses a merge queue. The message "The merge strategy for main is set by the merge queue" is expected. Check
with `gh pr view <n> --json autoMergeRequest`.

**Before you approve**, check these:

- **Labels.** Add type, area and risk labels (`nemo-gym-pr-checks-and-labels`).
- **Draft PRs.** If the author asked for a merge and the work is complete, mark it ready with `gh pr ready`.
- **Existing approvals.** If a domain reviewer already approved the current head, queue it without a second
  approval.
- **Stacked PRs.** Do not turn on auto-merge on a PR whose base is another PR's branch. After the base merges, the
  stacked PR is retargeted to main and its approval is dismissed. Re-approve then.

## Inline review notes

Pin each note to the head you reviewed. Check the head first:

```bash
gh api -X POST repos/NVIDIA-NeMo/Gym/pulls/<n>/comments --input - <<< \
  '{"body": "...", "commit_id": "<sha>", "path": "<file>", "line": <new line>, "side": "RIGHT"}'
```

## Re-review after a push

```bash
git fetch origin pull/<n>/head
git diff <reviewed sha> FETCH_HEAD -- <the PR's files>
```

When the base moved too, check whether main changed the same files, so that main's changes are not read as the
author's.
