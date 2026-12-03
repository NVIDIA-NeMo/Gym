# GRPO pilot38 dataset and preparation handoff

OpenCode + browser-use MCP agent 2.0.0 update: use Browser-Use 0.13.8 and fresh prepared bundles/rows
with identity `opencode-browser-use-mcp-2.0.0`. Verified pilot38 releases bearing
1.0.1 can be migrated by `prepare_pilot` into a new destination; source task and
rubric bytes remain unchanged and the migration is recorded. The existing legacy
and experimental GRPO budgets remain explicit; first-response capture, framework
sampling and no history rewriting remain mandatory. Model-caused incomplete
rollouts can reach judging; judge/capture failures remain masked. See the
[OpenCode + browser-use MCP agent 2.0.0 contract](README.md#agent-version-2) before using historical recipes.


This is the small training dataset used by the earlier SaaS GRPO smoke runs,
exported for another cluster. Use it with the **OpenCode + browser-use MCP agent**
in [Gym PR6940](https://github.com/NVIDIA-NeMo/Gym/pull/6940) and the
[training-job handoff](grpo-agent-handoff.md). It is separate from the official
106-task SaaS evaluation dataset.

AGA deployment paths and current wrapper-v2 evaluation/training bindings: [AGA ARM64 site handoff](aga-arm64.md).

## Published asset

| Item | Value |
|---|---|
| S3 prefix | `s3://saas_bench_assets/assets/grpo/saas_v11_pilot38/20261130-v1/` |
| Data Mover prefix | `team-dir-share:saas_bench_assets/assets/grpo/saas_v11_pilot38/20261130-v1/` |
| Endpoint | `https://pbss.s8k.io` |
| Archive | `saas-v11-grpo-pilot38.tar.gz` |
| Archive size | 503797 bytes |
| Archive SHA-256 | `309203ea102248f88f00a4612d2c475fce5ce5a6b4fdfc41fb8b27be013f0ee8` |
| Inner manifest SHA-256 | `9e74d62304a543f2f17a829176d0329252f1349b84d69b219ea4e9964570447a` |
| Data Mover upload job | `e0e2dd4e-f4dc-45e2-ada5-e32cb22c4495` |
| Data Mover readback job | `d761743a-87ef-4ff2-959d-63e0e790849f` |

The source transfer uses `cpu_datamover`, QoS `cpu-datamover`, account
`nemotron_n4_omni`, one node and four CPUs. These are source-cluster settings;
select the receiving cluster's actual account/partition/QoS. Dataset publication
is complete only when `TRANSFER_VERIFIED.json` and `_SUCCESS` are present and the
archive matches the SHA above. A DM manifest or S3 ETag alone is not SHA parity.

The upload and independent DM download both finished with3 files copied and
zero startup/fatal/copy errors. All3 downloaded SHA-256 values matched; the
downloaded archive was extracted and all38 tasks/rubrics passed preparation.

## What the dataset contains

- **38 generated tasks**, all in the `Generated` category, covering **16 apps**.
- **76 task files**: one `description.md` and one `meta.json` per task. This pilot
  has no multimodal input files or task-specific `verify.py` scripts.
- **38 frozen LLM-judge rubrics**, with **1785 atomic checks** in total. Each
  rubric defines task-specific binary checks with normalized weights; the
  rollout reward can therefore be fractional.
- Flat Gym `train.jsonl`, a relative rubric index, a judge-config template,
  release metadata and a per-file byte/SHA-256 manifest.
- A separately labeled `deployment/bridge/` dependency supplement: the exact
  previously qualified NVIDIA vision-device overlay, its patch and before/after
  file hashes. It is deployment support, not a training example or model weight.

There is **no held-out split**. This package is a smoke-training pilot, not an
independent evaluation or a full training corpus. It contains no saved rollout
screenshots/transcripts, actor or judge API keys, model checkpoints, browser
binaries or app container images. The dataset license field is `TBD`; configure
the supplied data's actual Gym license value in the destination YAML.

Task descriptions, metadata and frozen rubric bytes are preserved. Training
source fingerprints match the historical smoke dataset. Export only adds the
current v1.1/agent/purpose metadata and explicit routing; it does not redesign
rubrics or claim that old rollouts qualify the current v1.1 runtime. Historical
provenance paths inside a sealed rubric remain text: do not rewrite them. Only
the outer rubric-file index and judge request-lock directory need relocation.

Archive layout:

```text
saas-v11-grpo-pilot38/
  pilot_tasks/<task-id>/{description.md,meta.json}
  rubrics/<task-id>.json
  train.jsonl
  rubrics.relative.json
  judge-config.template.json
  dataset.json
  manifest.json
  README.md
  deployment/bridge/{modeling_nemotron_omni.py,vision-device.patch,dependency.json,README.md}
```

## Download on the receiving cluster

Use a fresh shared project directory visible from all rollout nodes. Configure
Data Mover's destination-side identity/storage location through your approved
credential mechanism; credentials from SVG are not part of this handoff.

```bash
export ASSET_STAGE=/YOUR_SHARED_STORAGE/saas/grpo-pilot38-download
export DATA_ROOT=/YOUR_SHARED_STORAGE/saas/data
mkdir -p "$ASSET_STAGE" "$DATA_ROOT"

dm --runtime slurm job copy \
  team-dir-share:saas_bench_assets/assets/grpo/saas_v11_pilot38/20261130-v1/ \
  "$ASSET_STAGE/" \
  --slurm-nodes 1 --slurm-cpus-per-task 4 \
  --slurm-partition YOUR_DATAMOVER_PARTITION --slurm-qos YOUR_DATAMOVER_QOS \
  --slurm-account YOUR_ACCOUNT --slurm-time 00:30:00 \
  --slurm-log-dir "$ASSET_STAGE/dm-logs" --manifest --yes
```

Wait for `dm job status JOB_ID` to report `finished` with no startup, fatal or
copy errors. Check the local filenames against the published prefix; DM file
sources append their basename to the destination parent, rather than renaming a
file. Do not sync the bucket root or unrelated historical trajectory prefixes.

```bash
cd "$ASSET_STAGE"
test -f _SUCCESS
test -f TRANSFER_VERIFIED.json
sha256sum -c saas-v11-grpo-pilot38.tar.gz.sha256
# Require the exact archive SHA printed in the table above as well.
tar --no-same-owner -xzf saas-v11-grpo-pilot38.tar.gz -C "$DATA_ROOT"
export PILOT_RELEASE="$DATA_ROOT/saas-v11-grpo-pilot38"
```

## Bind the dataset to local paths

Use the Gym checkout from PR6940 that contains `prepare_pilot.py`. The helper
uses only Python's standard library; it does not start a model or call a judge.

```bash
cd "$NEMO_GYM_ROOT"
python -m benchmarks.saas_bench_v11.prepare_pilot \
  --release "$PILOT_RELEASE" \
  --output-dir "$DATA_ROOT/pilot38-ready"
source "$DATA_ROOT/pilot38-ready/pilot.env"
```

Preparation verifies every payload file, all38 unique IDs, task-source hashes,
prompt/task equality, rubric file hashes, rubric content seals and task seals.
It rejects missing/extra files, paths escaping the release and an existing output
directory. It does not modify a rubric or include rubric checks in actor prompts.

Generated files:

| File | Purpose |
|---|---|
| `train.jsonl` |38 flat rows with `task_source=saas_bench_agent` and explicit `agent_ref` |
| `llm-rubrics.json` |Task ID → absolute destination rubric path, frozen hash and task-source hash |
| `llm-judge-config.json` |Judge template with a destination-local request-lock directory |
| `pilot.env` |Sourceable dataset/task/rubric/judge path exports; no credential values |
| `preparation.json` |Counts, release-manifest binding and preparation receipt |

The helper supports `--agent-name NAME` when the destination config deliberately
renames the agent instance. Raw task rows without routing are not ready for
NeMo-RL dispatch: preserve the helper's `task_source` and `agent_ref` fields.
Provide `NVIDIA_API_KEY` securely to the judge parent process, or set the
read-only `SAAS_GRPO_JUDGE_SECRET_FILE` reference. Changing a cluster path does
not require changing the selected judge model or frozen rubric checks.

## Prepare the app runtime and compare the rows

App images/runtime assets remain separate inputs. Use the official v1.1 task
release data pinned by Gym's `benchmark_v11/task-data-manifest.json`, the v1.1
31-image map, browser runtime and Enroot helpers. The official data supplies the
existing authentication hints; its106 evaluation tasks are not training rows.
Older bucket image directories or the November20 mixed-agent code release are
not proof of v1.1 parity. Require all committed image/data hashes to match.

```bash
export SAAS_GRPO_TASK_SOURCE="$PILOT_RELEASE/pilot_tasks"
export SAAS_BENCH_V11_RUNTIME="$SAAS_GRPO_RUN/runtime-v11"
python -m benchmarks.saas_bench_v11.prepare \
  --data-dir "$SAAS_V11_RELEASE_DATA" \
  --image-dir "$SAAS_BENCH_APP_IMAGES" \
  --raw-images-dir "$SAAS_V11_RAW_IMAGES" \
  --bundle-root "$SAAS_BENCH_V11_RUNTIME" \
  --output-fpath "$SAAS_GRPO_RUN/preparation/train.base.jsonl" \
  --purpose grpo --training-tasks "$SAAS_GRPO_TASK_SOURCE"
python -m benchmarks.saas_bench_v11.prepare_pilot \
  --release "$PILOT_RELEASE" \
  --prepared-rows "$SAAS_GRPO_RUN/preparation/train.base.jsonl" \
  --output-dir "$SAAS_GRPO_RUN/data"
source "$SAAS_GRPO_RUN/data/pilot.env"
export SAAS_BENCH_V11_DATASET="$SAAS_GRPO_DATASET"
```

The second preparation cross-checks all38 runtime-prepared prompts and metadata
against the frozen release, then supplies usable routing and relocated judge
paths. Always keep the folder basename `pilot_tasks`: metadata/input paths and
source fingerprints must not be silently rewritten. Use distinct run/output
roots for sync and async; the immutable release itself can be shared read-only.

To prepare another training corpus, supply your own tasks and separately sealed,
task-bound rubrics. Do not relabel other tasks with these38 rubric hashes, train
implicitly on the106 evaluation cases, or treat missing evidence as a measured
zero. See the training-job handoff for the staged qualification sequence.
