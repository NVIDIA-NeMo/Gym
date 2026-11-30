# MolDraft

[MolDraft](https://arxiv.org/abs/2611.25041) asks an agent to build the 3D structure a 2D chemical drawing depicts.
Each of the 300 tasks gives one PNG drawing and a short instruction. The agent must write `answer.xyz` with every
atom, hydrogens included, within 100 model calls and without network access. The released MolDraft v18 verifier
checks molecular identity (MAPPA atom mapping on GFN2-xTB bond orders), stereo configuration and coarse coordination
geometry. The score is passes over all 300, timeouts and verifier failures count as fails.

## Data

MolDraft-data carries no licence file, so nothing is committed here. `prepare.py` downloads the repository at a
pinned commit into `resources_servers/moldraft/data/MolDraft-data` and writes one row per molecule:

```bash
python benchmarks/moldraft/prepare.py
```

The system prompt is taken from the released Kimi K3 session records (MolDraft's prompt plus the line the paper's
Appendix C lists for open models), the user prompt from `configuration/user_prompt.txt`. Tool names, arguments and
result formats follow the paper (Appendix B.1) and the released session records. The tool implementations are new.

## Running

The agent is `simple_agent`. The image tools (`view_png_file`, `view_molecule`) return their PNG under
`tool_output_images`, which `simple_agent` sends to the model as an image after the turn's tool outputs, so the model
must accept image input. Boxes run on OpenSandbox from `resources_servers/moldraft/Dockerfile` (RDKit 2026.03.1,
xTB 6.7.1, Open Babel 3.2.1, MAPPA at the commit the verifier pins) with deny-all egress. Build and push the image,
set `MOLDRAFT_IMAGE` to it by digest, and chain a provider config that binds `sandbox`:

```bash
export MOLDRAFT_IMAGE=<registry>/moldraft-sandbox@sha256:<digest>
gym eval run --benchmark moldraft --model-type vllm_model \
  --config nemo_gym/sandbox/providers/opensandbox/configs/opensandbox.yaml \
  --split benchmark --num-repeats 1 --concurrency 32 --temperature 1.0 --top-p 0.95 --max-output-tokens 65536 \
  --output results/moldraft.jsonl ++policy_base_url=... ++policy_api_key=... ++policy_model_name=...
```

A box or provider failure during grading is retried on a fresh grading box (`inconclusive_verification_retries`) and,
if it persists, reported as `evaluation_completed: false` with `mask_sample: true`, never as a scored zero. Report the
score over all 300 inputs with masked and missing case IDs listed: Gym's mean reward leaves masked rows out.

## Verifier parity

Our driver (MAPPA's `run_xtb` plus the released `verify_arrays`, composition checked before the answer's xTB run, a
300 s whole-case watchdog) reproduces the released verdicts on all 3,000 released answers: 2,981/3,000 flags equal at
300 s on x86, every non-timeout verdict equal under an 1800 s watchdog except one platform-dependent xTB SCF crash,
and stereo, geometry and mapping fields equal on all 2,146 coordinate verdicts. The 300 s budget depends on machine
speed, so grading runs in OpenSandbox boxes and `verify_s` is logged.

## Reference result (this harness, k=1)

Kimi K3, self-hosted, temperature 1.0, top-p 0.95, 64 K output tokens per turn: 130 of 300 passed, 166 graded failed,
4 masked for infrastructure (boxes stopped after an hour without a tool call while the model server was overloaded),
0 missing, so 43.3% to 44.7% over all 300. The paper's Kimi K3 row is 128/300 (42.7%). Collected in three resumed
segments at concurrency 32, 32 and 12, with the grading-box pool compared against fresh grading boxes on 32 released
answers first (identical verdicts).
