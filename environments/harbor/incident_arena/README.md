# Incident Arena

[Incident Arena](https://github.com/abundant-ai/incident-arena) (Apache-2.0): 20 SRE incidents, each a broken service
stack on its own Kubernetes cluster. Evaluation only.

Each task's environment is a Helm chart. The `harbor` server starts it with the `k3s_box` sandbox (rootless k3s in one
OpenSandbox box with deny-all egress, see `nemo_gym/sandbox/providers/k3s_box/configs/k3s_box.yaml`).

The agent in the task's main pod reaches the model at `http://model.k3s-box.svc.cluster.local:18003` (its
`anthropic_base_url`), which the box routes to the Gym model server at `sandbox.k3s_box.model_route` (`host:port`).

```bash
python -m benchmarks.incident_arena.prepare_harbor_env  # copies the 20 pinned tasks here
gym eval run incident_arena --sandbox k3s_box --agent claude_code_agent --model-type vllm_model --model <name> \
  --model-url <url> --config <your settings above>.yaml --output ia.jsonl
python -m benchmarks.incident_arena.score ia.jsonl [--leaderboard leaderboard.json --setting "latest|GLM-5.3|high"]
```

The scorer matches the [leaderboard](https://incident-arena.com/data/leaderboard.json): pass@1 over 7 runs, 95% task
bootstrap CI, trials without a reward omitted. Task 003's grader expects Redis ACL rules that Redis compacts away, so it
scores every fix 0 (as on the leaderboard).
