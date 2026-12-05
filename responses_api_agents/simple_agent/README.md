# Description

Simple Agent supports an explicit outcome policy for confirmed policy-model response timeouts on its legacy `/run` route. The default is `retry`: an ungraded, nonterminal failure eligible for Collection’s existing bounded retry on resume. It does not start another immediate model call.

```yaml
outcome_policy:
  by_failure_kind:
    model_policy_response_timeout: count_as_zero
```

`fail` stops the rollout ungraded; `count_as_zero` stops it with an explicit zero. All three actions retain the same classified failure, IDs and causes. Classification requires every observed attempt of the final model operation to have timed out waiting for a response after a confirmed completed upload. Missing phase or attempt evidence, failed uploads, connection/pool timeouts and mixed failures do not qualify. Older reports without upload evidence therefore cannot activate this scoring rule. Model-request and episode budgets remain separate.

Status rules take precedence over kind rules, then `default_action`. The adapter selects the event’s own status; it does not search inner causes. `verify` is rejected when loading this boundary’s policy. Environment Server policies retain their existing verification behavior.

`final_on_model_timeout: true` remains a compatibility alias for the rule above; explicit false selects `retry`. The alias is resolved once into `outcome_policy` and excluded from the serialized resolved configuration. An explicitly conflicting timeout rule or default is rejected. Prefer `outcome_policy` in new configurations.


## Sandbox mode

A session seed with `sandbox_access` runs Simple Agent's loop inside the borrowed sandbox. A seed without it runs the loop in the Agent Server process. The Simple Agent component installs Gym's `sandbox` extra so it can connect through the configured provider.

| Step | What the Agent Server does |
|------|----------------------------|
| Seed | Borrows the sandbox, installs the pinned Python runtime and wheels when needed, and unpacks its own Gym and Simple Agent sources into a private session directory. |
| Activation | Stages the loop arguments and launches `sandbox_runner.py` under Gym's process supervisor. The runner calls the same `_create_episode` as in process, with the same step limit, retry settings and HTTP configuration. It calls the Model Server and any granted `direct_http` tools from inside the sandbox. Their calls carry the activation's trace parent when tracing is active. |
| Close | Stops the active loop, removes its session directory and releases the borrowed client. The sandbox owner stops the sandbox. |

The seed returns HTTP 422 if the model or tool address is unreachable from the sandbox because it names a loopback host, or if the provider SDK is missing. The execution rule also applies to subclasses. A concrete subclass that uses Simple Agent's loop unchanged can set `runs_loop_in_lent_sandbox = True` in its own class body. Other subclasses using this seed implementation refuse a lent sandbox. A Model Server HTTP error retains its status, headers and body. If the supervisor stops the runner at its time limit before it writes a result, the activation raises `TimeoutError` with the configured limit. Other errors reported by the runner become a `RuntimeError` with the original type and message.

After a crash, a session lent a sandbox restarts its episode from the input. `sandbox_install_timeout_seconds` bounds runtime installation, `sandbox_runner_timeout_seconds` bounds each runner activation and `session_close_timeout_seconds` bounds stopping it. A pairing that grants `direct_http` tools needs sandbox egress to their server. Simple Agent's `POST /rollouts/{rollout_id}/stop` returns HTTP 501 in both execution modes. The outcome policy described above applies to legacy `/run`.

A cold sandbox needs space for the private runtime. One measured build transferred about 47 MB and occupied about 190 MB after installation. Each activation launches a fresh Python process, so its startup cost depends on the host and image.

## Tools

The agent's `tools` run beside the agent loop, inside the sandbox the environment lends, never on a host. The config defines each tool by the name the model calls it, and a task opts into it by that name in its row's `agent_context`, as a Harbor task names the tools it needs. Each tool's `type` is its kind. `python`, the only kind so far, runs the model's code in a Python interpreter. Only code tools like these run in the agent's container. Tools reached over HTTP, an API or MCP are environment tools: the tool host serves them from a sidecar in the attempt's sandbox group, and they are not entries in `tools`.

```yaml
simple_agent:
  responses_api_agents:
    simple_agent:
      tools:
        execute_python:
          type: python                  # the tool's kind; python is the only one so far
          timeout_seconds: 10           # the default
          requirements: [numpy==2.5.5]  # the tool's own runtime; empty runs on the loop's runtime
          preload: {np: numpy}          # global names bound before the first call
          builtins: null                # unset allows every builtin; a list allows only those
          memory_mib: 2048              # the default cap (RLIMIT_DATA); null leaves only the sandbox's limit
```

```json
{"responses_create_params": {"tools": [{"type": "function", "name": "execute_python", "parameters": {"...": "..."}}]},
 "agent_context": {"agent": {"values": {"tools": ["execute_python"]}}}}
```

| Step | What happens |
|------|--------------|
| Seed | A task that opts into a tool the config does not define, or whose seed lends no sandbox, is refused (HTTP 422). Otherwise the agent server builds the tool's runtime from `requirements` (each pinned with `==`) on this host, as it builds the loop's, uploads it unless the sandbox has it, and checks that it imports the `preload` modules; a runtime that lacks one refuses the seed for good. |
| Request | A request outside an agent session that offers one of the agent's tools is refused (HTTP 422): only a session's lent sandbox runs them. In a session, the request must offer each opted-in tool to the model by name, and a request that offers one of this agent's tools must opt into it unless a tool grant may serve it. Otherwise the activation is refused (HTTP 422) before the model runs. |
| Call | The model calls the tool with `{"code": "<source>"}`. The loop starts the tool's worker on its first call, in the task's working directory, and runs each call's code in it. Names a call defines stay defined for later calls of the activation. A call to a tool name the task never offered answers `{"detail":"Not Found"}`, as a Resources Server does, when the session has no tool grant. |
| Reply | `{"success", "stdout", "stderr", "error_message", "result"}` as compact JSON. Each text field is capped at 1,048,576 characters plus a truncation marker. `result` is the `str` of the code's last line when that line is an expression. An error in the code returns `success: false` with its message and drops what the code printed. |
| Timeout | Code that runs past `timeout_seconds` fails with `code timed-out`, and the worker keeps its names; a long call into C answers once it returns. Code still running 20 seconds later, such as code that blocks the alarm, is killed with everything it started. That call, and a call whose code ended the worker, say that the next call starts a new worker without the earlier names. |
| Memory | On Linux the worker may allocate at most `memory_mib`, 2048 MiB by default (its `RLIMIT_DATA`): code that asks for more gets a `MemoryError` in the tool's output, and the worker keeps its names. The cap guards the loop against code that asks for too much by mistake; code that holds `CAP_SYS_RESOURCE` (root in a sandbox that keeps it; Docker drops it by default) can raise it, so the sandbox's memory limit is the boundary. Keep it below the sandbox's memory, which also holds the loop. With `memory_mib: null`, only the sandbox's limit applies, and code that fills the sandbox's memory can stop the loop, so the attempt fails. |
| End | The Linux activation supervisor adopts and terminates the workers' remaining descendants when the activation ends, including after an interrupted loop. Each whole-turn continuation starts with fresh workers. Python tool sessions reject caller-driven steps (`max_episode_steps`) so names cannot silently reset within a turn. |

Top-level names land in a locals mapping shared by every call, and functions look names up in the preloaded globals, so a function cannot call another top-level function. Writes to file descriptors 1 and 2, by the code or its subprocesses, are dropped; only what goes through `sys.stdout` and `sys.stderr` comes back. Each request has a new ID. The loop discards a mismatched reply and restarts that worker. The ID associates replies with calls. The sandbox provides isolation for code sharing the worker interpreter.

The worker shares the sandbox, and its egress, with the loop. The code can read the activation's staged input, which holds the task's input and any tool grant's headers, but never any secret the agent server holds.

# Licensing information
Code: Apache 2.0
Data: N/A

Dependencies
- nemo_gym: Apache 2.0
