# Incident Arena

[Incident Arena](https://github.com/abundant-ai/incident-arena) (Apache-2.0): 20 SRE incidents, each a broken service
stack on its own Kubernetes cluster. Evaluation only.

Not runnable yet: each task's environment is a Helm chart, which the `harbor` server cannot start yet.

```bash
python -m benchmarks.incident_arena.prepare_harbor_env  # copies the 20 pinned tasks here
python -m benchmarks.incident_arena.score <rollouts.jsonl> [--leaderboard leaderboard.json --setting "latest|GLM-5.3|high"]
```

The scorer matches the [leaderboard](https://incident-arena.com/data/leaderboard.json): pass@1 over 7 runs, 95% task
bootstrap CI, trials without a reward omitted.
