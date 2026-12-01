# SaaS v1.1 runtime provenance

Runtime origin: https://github.com/UniPat-AI/SaaS-Bench. The v1.1 task/app
revision is `bc95ed489aa4fc5bc74b0a227568ccd2d1a39756`; image revision is
`7dd94efc5325b8d11a49b5576eaa8abee1fa4aaf`. Some runtime infrastructure derives
from the earlier `48c22deb18b98c0ed78f81e7f3be82bc162de2c8` integration.

NVIDIA extension origin: https://gitlab-master.nvidia.com/pritamb/saas-bench at
`9b8b72b0c8950a9eb5ca50a7d75f26e072c56130`. Each Python file identifies its
source; `runtime-manifest.json` records the original path/source, adaptation
and final file SHA. These source references document provenance; installation
does not require access to the private extension repository.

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
formatting/import cleanup and scoped lint annotations; no task-specific gold
values or scoring rules are intentionally changed. This is not a claim of
end-to-end score parity or qualification of historical campaigns.

The current integration needs fresh model-rollout and training qualification.
The manifest binds source bytes; it is not a substitute for those experiments.


The OpenCode + browser-use MCP agent 2.0.0 independently implements the teammate grading/action
termination contract assessed against https://gitlab-master.nvidia.com/ads/cua_projects
at fe5833b7609d5beebba945db59ce10839a952c9f, upstream recipe pinned to
https://github.com/UniPat-AI/SaaS-Bench/tree/aaa042140b585f80ad531bc8c9af296581426873
(Apache-2.0). No task data or grader logic is copied from that reference.
Model-caused incomplete runs proceed to native verification; the original verifier
and point accounting remain authoritative. The v2 actor adds a step-end action cap
and removes the default repetition cutoff. The SDK pin is 0.13.8. Evaluation's named
teammate profile permits one malformed-output refetch; training preserves first-response
capture with no parser regeneration. Strict normalization, origin checks and isolated
Chrome startup are retained adaptations. See the benchmark README for exact differences.
