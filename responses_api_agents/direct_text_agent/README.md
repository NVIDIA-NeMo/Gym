# Direct text agent

An evaluation harness for tasks with one plain-text user instruction. It sends
one Chat Completions request through a Gym Model Server with tools disabled
and returns the answer in the Responses API format.

In a Harbor episode, the instruction comes from the task's `instruction.md`.
The Harbor Environment Server owns the sandbox and verification. The harness
does not access the sandbox. The verifier can grade the response directly.

Select this harness with `--agent direct_text_agent`. The input is a string or
one user message with string content. Per-request `max_output_tokens`,
`temperature`, and `top_p` are forwarded. The default output budget is 4,096
tokens and the default request timeout is 600 seconds. For a Harbor task-folder
run, set the budget on the Agent Server with
`++direct_text_agent.responses_api_agents.direct_text_agent.max_output_tokens=384`.

The capability level is Evaluation. Session close reports an observation gap
because the harness does not record invocations. Enable Gym model-call capture
to inspect the request and response. Shell-tool conformance probes do not apply.
