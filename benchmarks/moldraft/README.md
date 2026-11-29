# MolDraft

Evaluation only. [MolDraft](https://arxiv.org/abs/2611.25041) gives an agent one 2D chemical drawing (PNG) and asks
for the 3D structure it depicts: an `answer.xyz` with every atom, hydrogens included, within 100 model calls and
without network access. The released MolDraft verifier checks molecular identity (MAPPA atom mapping on GFN2-xTB
bond orders), stereo configuration and coarse coordination geometry. The molecules are published literature
compounds, natural products and VSEPR-curated geometries. The task is structure recognition and 3D model building.

## Status: not runnable

This draft prepares the rows and holds the tools and the grading, but it runs no episodes. The tools run
model-written commands, so the agent loop that dispatches them, and its model connection, must run in OpenSandbox
too, and no boxed agent runtime has been integrated with them yet. So there is no benchmark config or manifest
wiring an agent, the Resources Server refuses to start, and every tool call is refused before it reaches a sandbox,
a host loop such as `simple_agent` included (see the [server README](../../resources_servers/moldraft/README.md)).
The config and manifest come with that runtime.

## Data and licences

MolDraft-data ([the-matter-lab/MolDraft-data](https://github.com/the-matter-lab/MolDraft-data)) carries no licence
file, and some of its drawings, among them 19 figures from ACS journals, are under separate licences listed in its
`data/references.tsv`. Gym therefore neither downloads, commits nor redistributes any part of it, and its authors ask
that it never appear in training data. To prepare the benchmark:

1. Obtain a copy you are permitted to use, at commit `b4954fba9c42f83d1f413f16fedbd9ef022dad00`.
2. Point `MOLDRAFT_DATA_DIR` at it (an absolute path). `prepare.py` refuses a copy whose verifier, index,
   descriptors or prompts differ from that commit (SHA-256 checked). The Resources Server checks the same pins and
   accepts a row only when it equals the registered case of its `case_id`.

The prepared rows (`data/moldraft_benchmark.jsonl`, git-ignored) hold the released prompts and paths into your copy.
Rollout outputs hold the drawing as `view_png_file` returned it, so treat them as derived from the data too.

The integration code is Apache-2.0. The sandbox image installs RDKit (BSD-3-Clause), xTB (LGPL-3.0), Open Babel
(GPL-2.0) and MAPPA (MIT). No image is published: build it from `resources_servers/moldraft/Dockerfile`.

## Measurement contract

- **Tasks:** the 300 molecules of commit `b4954fba`, in a fixed random order (seed 42) under anonymous names
  `mol_0001` to `mol_0300`. No filtering and no generated tasks.
- **Model-visible input:** `configuration/system_prompt.txt` and `configuration/user_prompt.txt` from your copy,
  unchanged, and the drawing in `/workspace` as `mol_XXXX.png`. The molecule's name, its reference structure, charge
  and spin are never shown. Rows set `parallel_tool_calls: false`.
- **Tools:** `view_png_file`, `bash_kernel`, `view_molecule` and `constraint_xtb`, named and shaped as in the paper and
  its released session records. The paper's implementations are not public, so these are Gym's own: `bash_kernel`
  stops a command after 120 s and returns the head and tail of outputs over 150,000 bytes, cut in the sandbox, and
  `view_molecule`
  draws a matplotlib ball-and-stick picture labelled `Element:index`.
- **Sandboxes:** each episode runs in its own sandbox and each grading attempt in a fresh one, both with no network.
  The Resources Server starts only on OpenSandbox over HTTPS with `tls_verify: true` and
  `networking.enforces_network_policy: true`, so no tool command and no grading code runs on the host.
- **Scoring:** the agent's `answer.xyz` is read out as at most `max_file_bytes` bytes and graded with the reference in the grading sandbox.
  Reward is 1 when the verifier's `overall_pass` is true, else 0. As in the paper, a missing answer, an answer xTB
  cannot run and the 300 s whole-case watchdog (`align_timeout`) are graded failures. A sandbox or provider failure,
  or a verifier that writes no verdict on `1 + inconclusive_verification_retries` sandboxes, masks the sample
  (`evaluation_completed: false`) instead of scoring it 0. Report passes of 300 with masked case IDs listed. The
  primary metric is `mean/reward`.
- **Run conditions:** a boxed agent runtime (none supported yet) with at most 100 model calls and one attempt per
  molecule (`num_repeats: 1`). Sampling settings and output caps are the run's own and belong in any reported number.

Known differences from the paper's harness: Gym's own tool implementations and limits above, the
`parallel_tool_calls: false` request field in place of the system prompt line the paper adds for some open models
(Appendix C), and the watchdog, whose 300 s budget depends on machine speed. Log `verify_ms` with every result.

## Prepare

```bash
export MOLDRAFT_DATA_DIR=/abs/path/to/MolDraft-data
python -m benchmarks.moldraft.prepare
```

Run it from the repository root. It writes `benchmarks/moldraft/data/moldraft_benchmark.jsonl`. There is no
`gym eval prepare --benchmark moldraft` until a benchmark config wires a boxed agent runtime.

The sandbox image is built from `resources_servers/moldraft/Dockerfile` and named by digest in `MOLDRAFT_IMAGE`. The
provider config binds `sandbox` to OpenSandbox with `connection.domain: https://...`, `connection.tls_verify: true`
and, only for a deployment that enforces egress policy at the packet level, `networking.enforces_network_policy:
true`. A deployment with a private certificate authority adds it to the CA bundle (`SSL_CERT_FILE`) and keeps
verification on.

## Published reference

The paper's leaderboard (v18, 300 molecules, one attempt each) lists Kimi K3 at 128 of 300 (42.7%), its only
open-weights row.
