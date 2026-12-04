# NT4 serving recipe and regression gates

`../build_container_configs/nt4-super-sa.yaml` is the NT4 overlay for
`current_sota_aga.yaml`. Warmup and serving resolve the same supplied step-30000
checkpoint. Override `shared_run_warmup_env_vars.MODEL` to move both together;
the explicit `run.env.MODEL` interpolation prevents AGA's Super 3.5 model override
from taking precedence.

The recipe pins the reviewed vLLM and FlashInfer NT4 commits and the v0.32 native
wheel identity. `nt4_runtime.yaml` supplies the explicitly tested dependencies
because FlashInfer is installed with `--no-deps`. The step-1 build probe also uses
that dependency fragment, while retaining its original source pins and disabled
warmup/run stages. The original `build_contract.json` remains a record of the
starting sources, not a claim that those starting sources can serve NT4.

The dedicated `nemotron_4_super.sh` sources the Super 3.5 script and changes only
checkpoint loading: `enable_multithread_load=false` selects the sequential,
shard-aware safetensors iterator. The inherited 96-thread iterator loads whole
shards concurrently and does not use the local-expert filter. Online NVFP4 stays
enabled from initial model construction. This bounds loading concurrency; it is
not a measured full-model peak-memory guarantee.

All other inherited features remain: TP1, the V2 model runner and Rust frontend,
four DWDP/Prims prefill engines per node, DP4/EP TRTLLM decode, five-token MTP,
FP8 attention KV, FP32 recurrent state, ReplaySSM, shared-prefix caching,
128-token prefix matching, decode graphs, NIXL, asynchronous Mooncake caching,
and disk offload. NT4 takes GDP geometry, the SDSA top-k of 2048, logit-space
routing, and sequential MTP attention/MoE behavior from its checkpoint config.
No dense-attention debug fallback or model math override is used. The supplied
chat template uses the existing Qwen3 Coder tool syntax and Nemotron reasoning
tags, so both parsers and the inherited sampling settings are retained.

## Build and validation

From the Gym checkout, the build entrypoint is:

```bash
gym build-containers --config benchmarks/nemotron_3.5_super/build_container_configs/nt4-super-sa.yaml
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
DWDP and DP4/EP capacity runs, multi-node RDMA, Rust HTTP serving, and Mooncake
disk-restoration deployment checks remain release gates. Local kernel and tiny
engine passes must not be reported as those production results. Step-by-step
evidence is archived in the pipeline's `results/nt4-build-contract/step8`.
