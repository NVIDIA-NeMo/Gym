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

The seed returns HTTP 422 if the model or tool address is unreachable from the sandbox because it names a loopback host, or if the provider SDK is missing. Commands in the borrowed sandbox run with the owner's `SandboxAccess.env`, and the seed also returns HTTP 422, before it borrows the sandbox, if an entry's name begins with `NEMO_GYM_` or is not a shell variable name, or if its value holds a NUL character: see [Check the environment variables of a borrowed sandbox](../../fern/versions/latest/pages/agent-server/add-or-update-a-harness.mdx#check-the-environment-variables-of-a-borrowed-sandbox). The execution rule also applies to subclasses. A concrete subclass that uses Simple Agent's loop unchanged can set `runs_loop_in_lent_sandbox = True` in its own class body. Other subclasses using this seed implementation refuse a lent sandbox. A Model Server HTTP error retains its status, headers and body. If the supervisor stops the runner at its time limit before it writes a result, the activation raises `TimeoutError` with the configured limit. Other errors reported by the runner become a `RuntimeError` with the original type and message.

After a crash, a session lent a sandbox restarts its episode from the input. `sandbox_install_timeout_seconds` bounds runtime installation, `sandbox_runner_timeout_seconds` bounds each runner activation and `session_close_timeout_seconds` bounds stopping it. A pairing that grants `direct_http` tools needs sandbox egress to their server. Simple Agent's `POST /rollouts/{rollout_id}/stop` returns HTTP 501 in both execution modes. The outcome policy described above applies to legacy `/run`.

A cold sandbox needs space for the private runtime. One measured build transferred about 47 MB and occupied about 190 MB after installation. Each activation launches a fresh Python process, so its startup cost depends on the host and image.

# Licensing information
Code: Apache 2.0
Data: N/A

Dependencies
- nemo_gym: Apache 2.0
