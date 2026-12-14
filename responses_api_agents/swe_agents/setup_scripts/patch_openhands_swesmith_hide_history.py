#!/usr/bin/env python3
# Copyright (c) 2026 Domyn. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""[CUSTOM-SWESMITH-HIDE-HISTORY 2026-12-10] Stop SWE-smith tasks from leaking their answer.

patch_openhands_swesmith_dataset_type.py builds a SWE-smith task by `git apply`-ing the
synthetic bug onto the image's bug-free default branch and committing it as
'swesmith bug injection' on top of the repo's real history. The bug-free parent commit and
the bug diff itself were then one `git show HEAD` / `git log -p` away, and the bug patch
file stayed at /tmp/swesmith_bug.patch. In run edge-agenticv3-32node-1e-6, 2,027 of 5,435
SWE rollouts surfaced the 'swesmith bug injection' commit in tool output; those rollouts
averaged reward 0.51 against about 0.25 for every other SWE dataset, and rows with an empty
problem statement still scored 0.67 by reverting HEAD.

This patch replaces that commit step with one that leaves no history to inspect: the bugged
tree becomes the single root commit of the original branch name, every other ref
(branches, tags, remote-tracking refs, stash, notes) and every remote is deleted, the
reflogs are expired and the unreachable objects are pruned, and the bug patch file is
removed. The `git tag -f swebench_baseline` step that follows is unchanged, so
complete_runtime()'s `git diff swebench_baseline` still yields exactly the agent's own edits.
Grading is unaffected: swesmith_eval_driver.py rebuilds the bugged tree from the dataset's
`patch` field and the model patch, never from the agent container's git state.

Must run after patch_openhands_swesmith_dataset_type.py, which introduces the text this one
edits. Only touches evaluation/benchmarks/swe_bench/run_infer.py (not openhands/), so no
image rebuild is needed. Idempotent: skipped once the file carries the marker.
"""

import sys
from pathlib import Path


MARKER = "CUSTOM-SWESMITH-HIDE-HISTORY 2026-12-10"
TAG = "[patch_openhands_swesmith_hide_history]"

OLD = """        action = CmdRunAction(command="git add -A && git commit -q --no-verify -m 'swesmith bug injection'")
        action.set_hard_timeout(600)
        logger.info(action, extra={'msg_type': 'ACTION'})
        obs = runtime.run_action(action)
        logger.info(obs, extra={'msg_type': 'OBSERVATION'})
        assert_and_raise(obs.exit_code == 0, f'Failed to commit SWE-smith bug patch: {str(obs)}')
"""

NEW = """        # [CUSTOM-SWESMITH-HIDE-HISTORY 2026-12-10] Commit the bugged tree as the ONLY commit
        # in the repo, so the agent cannot recover the bug-free parent or the bug diff through
        # git (it used to: 'swesmith bug injection' sat on top of the real history). See
        # Gym's setup_scripts/patch_openhands_swesmith_hide_history.py for the incident.
        # Steps: drop the bug patch file and every remote; stage the bugged tree and commit it
        # on an orphan branch; rename that branch to the original branch name; delete every
        # other ref; drop the transient *_HEAD files; expire reflogs; prune what is no longer
        # reachable; and check that exactly one commit is left.
        hide_history_cmd = (
            'rm -f /tmp/swesmith_bug.patch && '
            'for remote_name in $(git remote); do git remote remove "$remote_name"; done && '
            'BRANCH=$(git symbolic-ref --short -q HEAD || echo main) && '
            'git add -A && '
            'git checkout -q --orphan __nemo_gym_swesmith_task && '
            "git commit -q --no-verify -m 'Initial commit' && "
            'git branch -M "$BRANCH" && '
            'git for-each-ref --format="delete %(refname)" '
            '| { grep -vxF "delete refs/heads/$BRANCH" || true; } '
            '| git update-ref --no-deref --stdin && '
            'git_dir=$(git rev-parse --git-dir) && '
            'rm -f "$git_dir"/FETCH_HEAD "$git_dir"/ORIG_HEAD "$git_dir"/MERGE_HEAD '
            '"$git_dir"/CHERRY_PICK_HEAD "$git_dir"/REVERT_HEAD "$git_dir"/BISECT_HEAD '
            '"$git_dir"/AUTO_MERGE && '
            'git reflog expire --expire=now --expire-unreachable=now --all && '
            'git repack -adq && '
            'git prune --expire=now && '
            'test "$(git rev-list --all --count)" = 1'
        )
        action = CmdRunAction(command=hide_history_cmd)
        action.set_hard_timeout(1200)
        logger.info(action, extra={'msg_type': 'ACTION'})
        obs = runtime.run_action(action)
        logger.info(obs, extra={'msg_type': 'OBSERVATION'})
        assert_and_raise(obs.exit_code == 0, f'Failed to commit SWE-smith task without history: {str(obs)}')
"""


def patch_file(path: Path) -> bool:
    text = path.read_text()
    if MARKER in text:
        print(f"{TAG} {path} already patched, skipping.")
        return True
    if text.count(OLD) != 1:
        print(
            f"{TAG} ERROR: expected exactly one SWE-smith bug-commit block in {path}, found "
            f"{text.count(OLD)} (patch_openhands_swesmith_dataset_type.py must run first).",
            file=sys.stderr,
        )
        return False
    path.write_text(text.replace(OLD, NEW, 1))
    print(f"{TAG} Patched {path}.")
    return True


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: patch_openhands_swesmith_hide_history.py <path-to-openhands-dir>", file=sys.stderr)
        sys.exit(1)

    target = Path(sys.argv[1]) / "evaluation" / "benchmarks" / "swe_bench" / "run_infer.py"
    if not target.is_file():
        print(f"{TAG} ERROR: {target} does not exist.", file=sys.stderr)
        sys.exit(1)

    if not patch_file(target):
        sys.exit(1)


if __name__ == "__main__":
    main()
