# Single-agent-turn legacy environment server

This Environment Server runs the [single-agent-turn protocol](../single_agent_turn/README.md) behind the flat `/run` contract of an unmigrated agent.
It accepts either a flat legacy row or a `SingleAgentTurnRequest` episode request, runs the episode, and returns the flat verify-response row that rollout collection expects. A handled failure is returned as `_ng_failure_*` fields.

Use this server for an agent and Resources Server pairing that implements the session contracts but is still collected from flat rows. The row's `task_source`, when present, must name the configured Resources Server, the configured Agent Server, or this Environment Server; collation sets it to whichever instance declares the dataset. The row's `agent_ref`, when present, must match the configured Agent Server. `/aggregate_metrics` behaves as in `single_agent_turn`: the resources server aggregates the benchmark metrics from rows without `ng_perf`, and this server adds the performance metrics for every supplied row.

## CUA browser entrypoint

`cuagym.py` uses this component's existing environment and dependencies. It adapts the CUA browser session protocol to Gym's shared
single-agent-turn lifecycle. It owns `/seed_session`, seeds a WebAgent session,
activates it once, closes the agent before `/finalize`, and closes the browser
on both success and failure. It uses caller-assigned operation IDs for seed,
finalize and close retries. Lost seed replies recover the same seed for cleanup.

The four CUA resource configurations include this pairing. The agent's
`resources_server` is null. Deploy the browser and dataset-program images and
configure the Sandbox provider as `resources_servers/cuagym/README.md` describes.
The agent receives browser identity, observations, tools and a direct HTTP grant,
not the dataset setup/reward programs or provider configuration.

Episodes use restart-only checkpointing because browser leases are not
exportable. Invocation/tool timing observations are unavailable and WebAgent
reports that gap at close. The environment keeps admission, episode deadlines,
shutdown cleanup and failure reporting from `single_agent_turn_legacy`.
