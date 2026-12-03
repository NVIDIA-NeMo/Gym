# Legacy agent environment server

The `legacy_agent` relay is deprecated and disabled by default. To run a compatibility deployment, export
`NEMO_GYM_ALLOW_LEGACY_RELAY=1` in the environment that starts the servers and in any separate rollout collector
that dispatches to the relay. Only the literal value `1` enables it. NeMo Gym emits a deprecation warning on use.
The check applies to explicit relays, relays generated for an agent without an Environment Server, and relays selected
when swapping agents. You can still inspect and prepare configs without running a relay.

The deprecated [harbor_agent](../../responses_api_agents/harbor_agent/README.md),
[harbor_agent_general](../../responses_api_agents/harbor_agent_general/README.md) (including SkillsBench), and the Hermes, mini-SWE,
OpenCode, Pi and Terminus 2 `*_sandboxed_agent` adapters require the same opt-in at startup. This includes
direct `/run`, episode sessions on the mini-SWE and Terminus 2 adapters, and the `vibench_agent` subclass of
OpenCode. The standard `terminal_bench_2_1/terminus_2` preset uses `terminus_2_agent`.

To migrate, bind a session-capable agent to [single_agent_turn](../single_agent_turn/README.md) for typed tasks or
[single_agent_turn_legacy](../single_agent_turn_legacy/README.md) for flat rows. Both drive agent and resources
sessions. For task folders, use [harbor](../harbor/README.md). For example, the
[Terminal-Bench 2.1 run command](../../benchmarks/terminal_bench_2_1/README.md#run) uses
`--benchmark terminal_bench_2_1/terminus_2` with Harbor and requires no opt-in.

With the relay enabled, the agent owns its episode.
It relays `/run` to the agent without reading either side's contract (body, cookies, status, and headers other than connection and framing headers) and forwards `/aggregate_metrics` to the agent, which aggregates its own rollouts.

Use this server so rollout collection reaches an unmigrated agent through an Environment Server. It applies none of the base episode limits except `default_episode_timeout_seconds`, which is 21600 (six hours) by default, like the other Environment Servers; the agent keeps its own limits too. Set it to `null` to leave only the agent's limits. This server ends an episode whose `/run` outlives the deadline with a retryable deadline failure (`_ng_failure_class: environment_server_failed`, `_ng_failure_message: Episode timed out`), and the relay cancels its call to the agent.

Every agent instance a run can dispatch to needs an Environment Server that names it. `scripts/add_legacy_agent_environment_servers.py` adds one of these for each agent instance in a config:

```yaml
my_benchmark_environment_server:
  environment_servers:
    legacy_agent:
      entrypoint: app.py
      agent_server:
        type: responses_api_agents
        name: my_benchmark_simple_agent
```

An episode deadline stops the relay from waiting; it does not prove that the agent stopped before generating an answer. Its recorded deadline failure therefore blocks automatic agent replay. Completed replies remain unchanged.
