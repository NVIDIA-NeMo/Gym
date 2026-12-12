# End-of-rotation handoff and retro

The next on-call has the queue. The handoff adds only what the outgoing on-call knows.

## Build the handoff

1. **Collect.** List every PR you reviewed or touched, and every queue item where the on-call is the next actor.
2. **Refresh the live state of each one**, then drop what merged or closed:
   ```bash
   gh pr view <n> --json state,reviewDecision,mergeStateStatus,autoMergeRequest,headRefOid
   ```
   Look for approvals that were reset by retargets or force-pushes.
3. **Group by next actor.** Make three groups, each item with one line on its state and one on the next action:
   - **Start here: the on-call acts next.** Ordered by priority.
   - **Waiting on authors.** List the open asks, so the next on-call can check a push against them.
   - **Needs a maintainer decision.** Licence or release clearance, score contracts, landing order, gates to add.
4. **Add the gotchas** from this rotation: the things that cost time.
5. **Publish it as one page.** Give a short chat post that tags the next on-call and links the page.

Keep the handoff accurate over complete. Quote counts only from a tracker or from your own verified checks.

## Retro entry

```
<Mon D, YYYY> · <Name>
• Workload: <time commitment>; <N> items worked on (<requests>, <PRs>, <issues>).
• <Theme>: <what happened, with PR numbers>. <What to change: a gate, an automation fix, an owner>.
• ...
• Worked well: <what to keep>.
Hand-off: <page link>.
```

Earlier rotations raised the same themes again:

- benchmark onboarding is most of the load, and reviewers lack domain context;
- gates for docs, golden numbers and smoke evidence;
- flaky CI;
- merge queue timeouts and repeated re-approvals;
- old PRs: draft after 2 weeks, close if external;
- one reviewer per PR, and reviewer groups per area.

Connect new feedback to those threads rather than restating them.
