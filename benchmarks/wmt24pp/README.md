# WMT24++ Translation Benchmark

English-to-X segment-level translation across all 55 target locales in
[`google/wmt24pp`](https://huggingface.co/datasets/google/wmt24pp).

Verification reports deterministic corpus-level spBLEU and chrF (sacrebleu) per language
pair, with spBLEU consistently using the `flores200` SentencePiece tokenizer
and cross-pair aggregations `en->xx`, `xx->xx`, and `xx->{tgt}`.
Optionally augments with xCOMET-XXL neural QE scores when
`compute_comet: true` is set on the wmt_translation server.
Each rollout also reports CLD2 target-language consistency. CLD2 cannot
distinguish the regional varieties in the `ar_EG`/`ar_SA`,
`fr_CA`/`fr_FR`, `pt_BR`/`pt_PT`, and `sw_KE`/`sw_TZ` pairs, so these scores
validate the major language only and cannot detect the wrong regional variety.

See `resources_servers/wmt_translation/README.md` for the verifier
details and the Ray GPU-scheduled COMET path.

## Prepare benchmark data

```bash
gym eval prepare --benchmark wmt24pp
```

In addition to writing `data/wmt24pp_benchmark.jsonl`, the prepare step
pre-fetches SacreBLEU's FLORES-200 SentencePiece model into its cache, plus
the xCOMET-XXL checkpoint and its xlm-roberta-xxl tokenizer into `HF_HOME`
(when `unbabel-comet` is installed in the active env).
That keeps the resource server's Ray actors fully offline at runtime —
no HF Hub calls during `verify()`, no rate-limit retries.

Target-locale display names are loaded from the checked-in
`data/wmt24pp_language_names.json` file. Regenerate it deliberately with
`resources_servers/wmt_translation/scripts/generate_wmt24pp_language_names.py`
when updating the WMT24++ dataset; preparation does not query metadata at
runtime.

## Running servers

The xCOMET-XXL actor pool requires the `extra_gpu` Ray resource, which
is only advertised on multi-node SLURM deployments via NeMo-Skills'
`get_ray_server_cmd` (see the SLURM block below). Local / single-node
runs disable COMET via Hydra override and rely on local spBLEU and chrF;
xCOMET scoring still works end-to-end on the cluster path:

```bash
gym env start \
    --model-type vllm_model \
    --benchmark wmt24pp \
    "++wmt24pp_wmt_translation_resources_server.resources_servers.wmt_translation.compute_comet=false"
```

## Collecting rollouts

```bash
gym eval run --no-serve \
    --agent wmt24pp_wmt_translation_simple_agent \
    --input benchmarks/wmt24pp/data/wmt24pp_benchmark.jsonl \
    --output results/wmt24pp_rollouts.jsonl \
    --num-repeats 4 \
    --prompt-config benchmarks/wmt24pp/prompts/default.yaml
```

## End-to-end reproduction on a SLURM cluster (via NeMo-Skills)

The commands above assume the Gym head and a Ray cluster have been
brought up manually. For a fully reproducible run on SLURM, use
NeMo-Skills' `ns nemo_gym_rollouts` CLI — it handles vLLM bring-up
with the right Ray topology (the `vllm_dp_ray` server type reserves a
hidden `extra_gpu` node for the streaming xCOMET-XXL actor pool),
placement-group setup, and Gym launch in one shot.

### One-time setup

NeMo-Skills is deprecated. Moving this recipe to Gym alone is tracked in
[#7313](https://github.com/NVIDIA-NeMo/Gym/issues/7313).

```bash
# 1. Install NeMo-Skills (provides the `ns` CLI), pinned to the commit that removed
#    its code-execution sandbox (NVIDIA-NeMo/Skills#1565). The overrides let its
#    dependencies resolve: the first two are the ones Skills declares for uv, and
#    leptonai 0.47+ no longer ships leptonai.api.v1, which nemo_run imports.
cat > ns-overrides.txt <<'EOF'
httpx[http2]>=0.28.1
urllib3>=2.6.3
leptonai>=0.26.6,<0.47
EOF
uv pip install --override ns-overrides.txt \
    "nemo-skills @ git+https://github.com/NVIDIA-NeMo/Skills.git@b123c1ac994f105a0624c099725229bfd1fd19d8"
```

#### Cluster config

Define a cluster config at `cluster_configs/<your-cluster>.yaml`. See
[the NeMo-Skills cluster-configs docs](https://nvidia-nemo.github.io/Skills/basics/cluster-configs/)
for the full schema; this recipe needs:

| Field | Why | Example |
|---|---|---|
| `executor: slurm` | recipe is SLURM-only | `slurm` |
| `ssh_tunnel:` | so `ns` submits jobs over SSH | `host:`, `user:`, `job_dir:`, `identity:` |
| `account` / `partition` / `cpu_partition` | SLURM accounting + queue | per-cluster values |
| `containers.vllm_dp_ray` | the policy server image | based on `vllm/vllm-openai:v0.18.1` (or any 0.18.x with `ray>=2.48`) |
| `containers.nemo-gym` | the Gym + xCOMET-XXL image | any image with `nemo-gym[dev]` + `unbabel-comet` installed |
| `mounts:` | a directory for the HF cache (paired with the `HF_HOME` env var below — Skills requires both) and a writable workspace dir for `--output_dir` | `<host-hf-dir>:/models`, `<host-workspace>:/workspace` |
| `env_vars:` | `HF_HOME=<in-container-path>` is **required** by Skills and must point inside one of your mounts (so the COMET prefetch survives across jobs). Optionally bump `VLLM_ENGINE_READY_TIMEOUT_S` above vLLM's 600s default if your model's cold-load (weights + KV-cache init + warmup) exceeds it — typical triggers are very large models or cross-node TP. | `HF_HOME=/models/hf-cache` (matching the `:/models` mount above) |

The two container fields that aren't trivial:

- **`vllm_dp_ray`**: any vLLM 0.18.x image. The Skills repo ships
  `dockerfiles/Dockerfile.vllm` which builds on `vllm/vllm-openai:v0.18.1`
  with `ray[cgraph]` + audio/Qwen-VL extras. **The bundled `ray` version
  in this image MUST match the `ray` resolved by `nemo-gym`'s `uv.lock`**
  — cross-container Ray-cluster joins fail with `ConnectionError: Could
  not read 'temp_dir' from GCS` on protocol mismatch.
- **`nemo-gym`**: any image where `pip install -e <gym>[dev]` resolves
  cleanly AND has `unbabel-comet`, `torch>=2.5`, `sacrebleu`, and
  `sentencepiece` baked in.
  The lazy-install path in `resources_servers/wmt_translation/.venv`
  works as a fallback but adds 2–3 min to first-job startup.

#### Prepare benchmark data on the cluster

The local `gym eval prepare` from [above](#prepare-benchmark-data)
writes the JSONL to your dev workstation. For a SLURM run, the JSONL
plus the `Unbabel/XCOMET-XXL` cache need to live on the cluster's
filesystem. Dispatch the prepare via `ns run_cmd` with the `nemo-gym`
container (which has `unbabel-comet` so the prefetch step actually
runs):

```bash
ns run_cmd \
    --cluster <your-cluster> \
    --container nemo-gym \
    --expname wmt24pp_prepare \
    --command 'gym eval prepare --benchmark wmt24pp'
```

This populates `benchmarks/wmt24pp/data/wmt24pp_benchmark.jsonl` and
prefetches `Unbabel/XCOMET-XXL` + its `xlm-roberta-xxl` tokenizer into
the cluster's `HF_HOME`. Subsequent rollout jobs read both from the
shared filesystem.

### 2-node smoke topology (1 model node + 1 extra_gpu COMET node)

Sized to fit on an `interactive` partition for fast iteration. Bump
`server_nodes` for DP>1 (`server_nodes = dp_size + num_extra_gpu_nodes`)
and switch to a batch partition for larger evaluations.

```bash
# Pick a translation-capable policy model accessible from your cluster.
# Example translation-capable policy model.
MODEL="nvidia/Nemotron-3-Nano-30B-A3B-BF16"

ns nemo_gym_rollouts \
    --cluster <your-cluster> \
    --partition interactive \
    --server_type vllm_dp_ray \
    --server_gpus 8 \
    --server_nodes 2 \
    --server_args "--tensor-parallel-size 8 --data-parallel-size 1 --data-parallel-size-local 1 --data-parallel-backend ray --distributed-executor-backend ray --api-server-count 1 --reasoning-parser deepseek_r1 --trust-remote-code --dtype auto --enforce-eager" \
    --model "$MODEL" \
    --config_paths "benchmarks/wmt24pp/config.yaml,responses_api_models/vllm_model/configs/vllm_model.yaml" \
    --input_file benchmarks/wmt24pp/data/wmt24pp_benchmark.jsonl \
    --output_dir /workspace/wmt24pp_smoke \
    --expname wmt24pp_smoke \
    -- \
    +agent_name=wmt24pp_wmt_translation_simple_agent \
    +prompt_config=benchmarks/wmt24pp/prompts/default.yaml \
    +num_repeats=1 \
    +limit=20 \
    +num_samples_in_parallel=64 \
    ++wmt24pp_wmt_translation_resources_server.resources_servers.wmt_translation.compute_comet=true
```

`--reasoning-parser deepseek_r1` is required for the Nemotron-3-Nano
family above; drop it for non-reasoning models.

The job allocates 2 nodes (1 model node hosting `server_gpus` vLLM
workers + 1 extra_gpu node hosting the xCOMET-XXL actor pool), starts
vLLM in DP-on-Ray mode on the model node, schedules the actor pool onto
the extra node via the custom `extra_gpu` Ray resource, and writes
`rollouts.jsonl` (with per-row `comet_score`) plus
`rollouts_aggregate_metrics.json` to `--output_dir`.
