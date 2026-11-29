# moldraft resources server

Tools, sandboxes and verification for the [MolDraft benchmark](../../benchmarks/moldraft/README.md). Evaluation
only.

## Status: not runnable

The tools run model-written commands, so the agent loop that chooses and dispatches them, and its model connection,
must run in OpenSandbox as well. No boxed agent runtime has been integrated and smoke-tested with these tools, so
`BOXED_AGENT_RUNTIMES` in `app.py` is empty:

- startup refuses every `agent_runtime`, unset or named, including host loops such as `simple_agent`, and
- every tool call is answered with HTTP 403 before it reaches a sandbox.

Adding a runtime means wiring a loop that runs in a sandbox with a fixed model relay and no credentials in reach of
its shell, adding its name to `BOXED_AGENT_RUNTIMES`, and showing representative rollouts.

## Episode

`seed_session` accepts a task only when it equals the registered case of its `case_id`. The registered cases come from
`data_dir`, whose index, descriptors, prompts and verifier must match the SHA-256s in `cases.py` (`source_sha256`),
so a row cannot point the server at another drawing, reference, charge or spin. A mismatch is refused before any file
is read or any sandbox started. The agent sandbox then starts with the drawing at `/workspace/<png_name>` and the
`view_molecule` renderer (`render_xyz.py`), nothing else. The tools run there:

| Tool | What it does |
| --- | --- |
| `view_png_file` | Returns an image file from the sandbox to the model (`tool_output_images`) |
| `bash_kernel` | Runs a shell command in `/workspace`, `bash_timeout_s` at most, its output cut to `bash_max_bytes` |
| `view_molecule` | Renders an XYZ file with `Element:index` labels, rotating the previous view by the given angles |
| `constraint_xtb` | Runs a GFN2-xTB (or GFN0, GFN1, GFN-FF) optimisation, optionally under xTB `$constrain` constraints |

`verify` reads `/workspace/answer.xyz` out as bytes and stops the agent sandbox. A fresh grading sandbox then receives
the answer, the reference structure and the released verifier from `data_dir`, and `grade_answer.py` writes the
verdict under the `verify_timeout_s` watchdog. The reference and the verifier never enter the agent sandbox, the
answer is only parsed as coordinates, and the verifier's SHA-256 is checked again before it is sent.

## Isolation and bounded reads

`agent_sandbox` and `grader_sandbox` must set `network: no_network`. Startup refuses a provider other than OpenSandbox,
a connection without HTTPS and `tls_verify: true`, and a deployment that does not declare
`networking.enforces_network_policy: true`.

Nothing is downloaded from a sandbox whole. Files are read with `head -c max_file_bytes+1` in the sandbox (base64 on
the command's output), so a large or growing file sends at most that many bytes, and a longer file counts as
missing. `bash_kernel` writes the command's output to a file in the sandbox and returns its size and at most
`bash_max_bytes` of it. Other outputs are cut with `tail -c` in the sandbox. Exec output still passes through the
provider's API, which has its own limits.

## Configuration

`configs/moldraft.yaml` reads `MOLDRAFT_IMAGE` (the image from `Dockerfile`, by digest) and `MOLDRAFT_DATA_DIR` (the
absolute path of a local MolDraft-data copy). Failures of a sandbox or its provider mask the sample, and grading is
retried on `inconclusive_verification_retries` more fresh sandboxes before it is masked, with the verifier's log tail
kept in `failure_reason`.

## Tests

`tests/` runs the server against in-memory sandboxes (`verifier_fixture.ScriptedSandboxes`): no command runs on the
host or in a real sandbox. Tool tests stand in a boxed runtime name for the test only. The fixtures in
`tests/fixtures/` (a 1x1 PNG, a water geometry, a one-row index and stand-in prompt and verifier files) were made for
these tests and hold no MolDraft data.

```bash
gym env test --resources-server moldraft
```
