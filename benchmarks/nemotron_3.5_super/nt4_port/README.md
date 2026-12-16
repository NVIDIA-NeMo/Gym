# NT4 serving recipe and regression gates

`../build_container_configs/nemotron_4_super.yaml` is the NT4 overlay for
`current_sota_aga.yaml`. Warmup and serving resolve the same supplied step-30000
checkpoint. Override `shared_run_warmup_env_vars.MODEL` to move both together;
the explicit `run.env.MODEL` interpolation prevents AGA's Super 3.5 model override
from taking precedence.

The recipe inherits the vLLM and FlashInfer `-nt4-optim` branches, Gym, router,
Mooncake, and the v0.32 wheel identity from `current_sota.yaml` through
`current_sota_aga.yaml`. Builds resolve the latest pushed source branches while
retaining the pinned CUDA/C++ wheel. `nemotron_4_super.yaml` supplies the explicitly
tested dependencies because FlashInfer is installed with `--no-deps`. The original
`build_contract.json` remains a record of the starting sources and tested runtime
requirements; its source commits do not pin the serving recipe.

The self-contained `nemotron_4_super.sh` consolidates the exp8 serving settings.
`enable_multithread_load=false` selects the sequential, shard-aware safetensors
iterator for online NVFP4 conversion and DWDP resident-expert selection. This
bounds loading concurrency; it is not a measured full-model peak-memory guarantee.

The four-node P2D2 recipe runs four independent TP1/DP1 DWDP4/Prims prefill
engines per prefill node and one TP1×DP8/EP8 TRTLLM decode group across two nodes.
It uses the Rust frontend, seven-token MTP, FP8 attention KV, FP32 recurrent
state, shared-prefix caching, 128-token prefix matching, retention interval 0,
NIXL, asynchronous Mooncake caching, and disk offload. Hidden-state-only ReplaySSM
uses a 16-token buffer on both pools.
Prefill disables drafting for batches of 1–1024 requests and disables graphs;
decode uses FULL_DECODE_ONLY graphs through 2048 tokens. Both roles allow 256
sequences, with GPU memory utilization 0.92. NT4 takes GDP geometry, the SDSA top-k of 2048, logit-space
routing, and sequential MTP attention/MoE behavior from its checkpoint config.
No dense-attention debug fallback or model math override is used. The supplied
chat template and built-in `nemotron4_tool`/`nemotron4` parsers are retained,
with temperature 1.0, top-p 0.95, and maximum reasoning effort.

## Build and validation

From the Gym checkout, the build entrypoint is:

```bash
gym build-containers --config benchmarks/nemotron_3.5_super/build_container_configs/nemotron_4_super.yaml
```

This entrypoint can allocate Slurm jobs, build the image, warm up the model, and
run the configured benchmark. Recipe validation by itself does not perform those
operations. For a standalone build the pinned NCCL runtime is 2.30.7; align all
trainer/generator libraries separately before cross-image NeMo RL refits.

Recipe gates run without GPUs in the Gym environment:

```bash
python -m pytest tests/unit_tests/orchestration/test_nt4_build_contract.py
```

Shared-code gates run in a built vLLM/FlashInfer environment with two Blackwell
GPUs visible. The two repositories' `tests` packages run in separate processes. FlashInfer is
preloaded from the chosen runtime before pytest imports its test checkout, so
a source checkout cannot silently replace the installed wheel.
Use a Python executable from that runtime, not Gym's Python 3.13 environment:

```bash
python benchmarks/nemotron_3.5_super/nt4_port/run_regression_gates.py \
  --python /path/to/runtime/bin/python \
  --vllm-root /path/to/vllm \
  --flashinfer-root /path/to/flashinfer \
  --report-dir /path/to/results
```

`--list` prints the exact suite inventory. Repeat `--suite NAME` to rerun selected
gates. A failure, an empty collection, or a skipped selected test fails the gate;
JUnit XML, logs, commands, and counts are retained. Four deliberate deselections
are visible in the inventory: an import-error test requires FlashInfer to be
absent, a gated Gemma config is outside this model-family regression scope, and
two existing ReLU2 cases use an unsupported intermediate size of 704. The Prims
persistent-tile gate selects all 12 supported cases explicitly; the other 20
upstream parameter combinations deliberately skip because their layouts require
a different tactic or token-scale deferral.
Some upstream metadata tests fetch public Hugging Face config files on first run.

The suites cover Super 3.5 Mamba state shapes, request migration, padding,
speculation metadata, replay numerics, online quantization, ReLU2 MoE arithmetic,
DWDP storage/refits, and shared NIXL/Mooncake geometry. The local engine gate uses
a small dummy-weight NemotronH model with both MoE backends. It checks 64-token
continuations and log probabilities across ordinary decoding, five-token MTP,
ReplaySSM, FULL decode graphs, and prefix reuse. It exercises the serving path;
it does not measure Super 3.5 checkpoint quality. The recorded dummy-weight run
rejected all proposed drafts; positive accepted lengths are exercised by the
Mamba/ReplaySSM kernel tests, not proven by this engine case.

Full NT4/Super 3.5 trained-checkpoint evaluations, the production four-engine
DWDP and DP8/EP capacity runs, multi-node RDMA, Rust HTTP serving, and Mooncake
disk-restoration deployment checks remain release gates. Local kernel and tiny
engine passes must not be reported as those production results. Step-by-step
evidence is archived in the pipeline's `results/nt4-build-contract/step8`.
