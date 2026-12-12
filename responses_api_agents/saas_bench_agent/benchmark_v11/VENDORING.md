# SaaS v1.1 runtime provenance

Runtime origin: https://github.com/UniPat-AI/SaaS-Bench. The v1.1 task/app
revision is `bc95ed489aa4fc5bc74b0a227568ccd2d1a39756`; image revision is
`7dd94efc5325b8d11a49b5576eaa8abee1fa4aaf`. Some runtime infrastructure derives
from the earlier `48c22deb18b98c0ed78f81e7f3be82bc162de2c8` integration.

NVIDIA extension publication: https://github.com/NVIDIA-NeMo/Gym/tree/25e48058628ac6fc2c55e7008f0fe890fe929635/responses_api_agents/saas_bench_agent/benchmark_v11 at
Gym commit `25e48058628ac6fc2c55e7008f0fe890fe929635`. The original NVIDIA extension revision is
`9b8b72b0c8950a9eb5ca50a7d75f26e072c56130`. Source headers retain original source paths and
revision identifiers alongside the public publication URLs. `runtime-manifest.json`
records per-file adaptation and final SHA256. Installation does not require a
private source checkout.

Runtime infrastructure is Apache-2.0; task definitions, inputs and graders are
CC-BY-4.0. The original root LICENSE and tasks/LICENSE are retained. Eleven
v1.1 grader files ship as code; the remaining graders and all descriptions,
metadata and media are supplied externally under `task-data-manifest.json`.
The external data is verified against that manifest, not downloaded at rollout.

The package combines the qualified v1.1 Slurm/Enroot lifecycle with the NVIDIA
OpenCode + browser-use MCP agent, first-response parsing and named evaluation
profiles. GRPO installs a child-scoped adapter before importing the actor,
disables history rewriting and SDK retries, captures served-call witnesses,
and scores saved evidence using a frozen-rubric LLM judge. No global SDK patch
or NeMo-RL source patch is installed by this package.

Gym adaptations isolate the Browser-Use actor namespace, tag launcher requests,
keep launcher budgets independent of actor profiles, use the public token
capture API, remove evaluation profile selection during GRPO, and normalize
imports/formatting to repository style. Grader changes during packaging are
formatting/import cleanup and scoped lint annotations, with two documented
scoring corrections: Healthcare-045 treats absent form/spreadsheet entities as
failed task checks, and Software-025's Captured At check counts SQL NULL dates
as incorrect. Previously a blank date could earn that check's point. The
required date, point weight and task inputs are unchanged; affected results can
lose that point. This is not a claim of
end-to-end score parity or qualification of historical campaigns.

The current integration needs fresh model-rollout and training qualification.
The manifest binds source bytes; it is not a substitute for those experiments.


Wrapper harness v2 (2.0.0) independently implements the teammate grading/action
termination contract assessed against https://github.com/NVIDIA-NeMo/Gym/tree/25e48058628ac6fc2c55e7008f0fe890fe929635/responses_api_agents/saas_bench_agent/benchmark_v11/VENDORING.md
at fe5833b7609d5beebba945db59ce10839a952c9f, upstream recipe pinned to
https://github.com/UniPat-AI/SaaS-Bench/tree/aaa042140b585f80ad531bc8c9af296581426873
(Apache-2.0). No task data or grader logic is copied from that reference.
Model-caused incomplete runs proceed to native verification; the original verifier
and point accounting remain authoritative. The v2 actor adds a step-end action cap
and removes the default repetition cutoff. The SDK pin is 0.13.8. Evaluation's named
teammate profile permits one malformed-output refetch; training preserves first-response
capture with no parser regeneration. Strict normalization, origin checks and isolated
Chrome startup are retained adaptations. See the benchmark README for exact differences.

## Grader and license adaptations

The adapted browser harness retains UniPat's Apache-2.0 source notice at revision
`48c22deb18b98c0ed78f81e7f3be82bc162de2c8`, `saas_bench/agent.py`.
The shipped task license is `tasks/LICENSE` (CC BY 4.0).
Healthcare-045 is shipped as an adapted grader from revision
`bc95ed489aa4fc5bc74b0a227568ccd2d1a39756`: absent form and spreadsheet entities
fail their original weighted checkpoints, and exception formatting no longer
recurses. Goals, expected values and checkpoint weights are unchanged. Together
with the Software-025 NULL-date correction, this changes affected historical
scores; comparisons must identify the runtime revision. Fresh bundles are required.
