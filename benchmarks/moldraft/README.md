# MolDraft

[MolDraft](https://arxiv.org/abs/2611.25041) asks an agent to build the 3D structure a 2D chemical drawing depicts.
Each of the 300 tasks gives one PNG drawing and a short instruction. The agent (`simple_agent`, the model must accept
image input) writes `answer.xyz` with every atom, hydrogens included, in an OpenSandbox box with RDKit, xTB and Open
Babel, within 100 model calls and without network access.

Reward is `1.0` when the released MolDraft v18 verifier passes the answer (molecular identity, stereo and coarse
geometry), else `0.0`. A grading failure for infrastructure reasons is masked, not scored `0.0`, so report passes over
all 300 and list the masked case IDs.

Source: [MolDraft-data](https://github.com/the-matter-lab/MolDraft-data) at commit
`b4954fba9c42f83d1f413f16fedbd9ef022dad00`. It carries no license file, so `prepare.py` downloads it and nothing is
committed here. Prompts and tool formats follow the paper and its released session records, the tool code is new.

## Run it

1. Build the box image and push it to a registry your OpenSandbox deployment pulls from:

   ```bash
   docker build --platform linux/amd64 -t <registry>/moldraft-sandbox:<tag> resources_servers/moldraft
   docker push <registry>/moldraft-sandbox:<tag>
   ```

2. Prepare the 300 rows:

   ```bash
   python benchmarks/moldraft/prepare.py
   ```

3. Run with the image by digest and a provider config that binds `sandbox`:

   ```bash
   export MOLDRAFT_IMAGE=<registry>/moldraft-sandbox@sha256:<digest>
   gym eval run --benchmark moldraft --model-type vllm_model \
     --config nemo_gym/sandbox/providers/opensandbox/configs/opensandbox.yaml \
     --split benchmark --num-repeats 1 --concurrency 32 --temperature 1.0 --top-p 0.95 --max-output-tokens 65536 \
     --output results/moldraft.jsonl ++policy_base_url=... ++policy_api_key=... ++policy_model_name=...
   ```
