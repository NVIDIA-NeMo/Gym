# Incident Arena

[Incident Arena](https://github.com/abundant-ai/incident-arena) (Apache-2.0) has 20 SRE incidents across Frappe,
Saleor and a Slack-like service. Each task starts a broken service stack on its own Kubernetes cluster. The agent
investigates and repairs the incident from inside the stack, then the task's verifier checks that the service is
healthy again under load. The public leaderboard is at https://incident-arena.com.

Evaluation only: never train or select on these tasks.

## Status

The `harbor` environment server does not run these tasks yet. Each task's environment is a Helm chart
(`environment/chart`, deployed with `[environment.kwargs]`), not an image or a Compose file. The loader ignores
`[environment.kwargs]` with a warning and loads the task without an image, so a run of this entry does not start
the incident stack. Helm task support for the server is the remaining work of the pull request that adds this entry.

## Prepare

```bash
python -m benchmarks.incident_arena.prepare_harbor_env
```

This copies the 20 task folders, unchanged, from the pinned upstream commit into this folder (gitignored here).
Task folder names end in a content hash, so they also pin the task versions the leaderboard scored.

## Task shape

- **Stack.** `environment/chart` plus `environment/task.values.yaml`, installed into namespace `default` of a
  per-task cluster. The agent works in the pod that matches `app.kubernetes.io/component=main` (container `main`)
  as user `agent` in `/home/agent`. A task-owned egress proxy limits the pod to the chart's allow list
  (`agentEgressProxy.allowedHosts`).
- **Tools.** An `observability` MCP server at `http://obs-mcp:8000/mcp`, reachable from the main pod. The agent ends
  its session with the stack's `declare_repair_complete` command.
- **Readiness.** `[environment.healthcheck]` waits for the load generator and the application, then starts the
  episode on the grader broker (`/run/verifier-broker/grader.sock`).
- **Verifier.** Shared mode, as root in the main pod. A verifier abort writes a zero reward plus
  `/logs/verifier/verifier_abort.json` and exits non-zero.
- **Size.** 8 CPUs, 16 GB of memory and 40 to 77 GB of storage per task. The agent has 3,930 s and the verifier
  4,770 s.

## Score

The leaderboard reports pass@1 over seven runs of every task (`num_repeats = 7` in `dataset.toml`): the mean over
tasks of each task's success fraction, with a 95% percentile bootstrap that resamples tasks. To score a run the same
way and compare it with a published setting:

```bash
curl -fsSL -o leaderboard.json https://incident-arena.com/data/leaderboard.json
python -m benchmarks.incident_arena.score <rollouts.jsonl> --leaderboard leaderboard.json --setting "latest|GLM-5.3|high"
```

A trial whose verifier left no reward (a masked sample, a missing or invalid reward file, a verifier timeout) is
omitted, as the leaderboard omits trials without a verifier result. Verifier aborts keep their zero and are counted
apart. A task with no scored trial is an error, since the leaderboard ranks only full coverage.
