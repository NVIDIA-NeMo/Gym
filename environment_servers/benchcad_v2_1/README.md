# BenchCAD 2.1 environment server

Use the [BenchCAD 2.1 OpenCode preset](../../benchmarks/benchcad_v2_1/README.md) to prepare data and run the customized track.

Each episode names a case and a split. The environment server invokes the pinned publisher checkout to build the task, gives OpenCode the model-visible files and moves the workspace to a separate offline verifier. Metered episodes restrict the agent's network access to the publisher's meter. The verifier checks the private references and records the grade. The standard Gym rollout collector stores the grade, observations and trajectory, or records an ungraded attempt if verification fails.

The publisher's generated task folders require per-sandbox network restrictions. Gym's Harbor environment server does not currently support those restrictions.
