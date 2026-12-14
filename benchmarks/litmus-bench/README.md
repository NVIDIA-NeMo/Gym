# Litmus-Bench

[Litmus-Bench](https://huggingface.co/datasets/nvidia/Nemotron-RL-litmus-bench-v0.3)
contains 3,056 benchmark questions. By default, `litmus-bench` runs 2,056
direct-answer questions on the [Litmus verifier](../../resources_servers/litmus_agent/README.md)
and 1,000 retrosynthesis questions with the
[BioNeMo-SynClaw agent](../../responses_api_agents/synclaw_agent/README.md) and BioNeMo-SynClaw resources server.
For training data, see
[the preparation commands in the training config](config_train.yaml).

| Subset | Question families | Questions | Config |
| --- | --- | ---: | --- |
| Tier 1/2 | `tier1_rdkit`, `tier2_rdkit` | 1,000 | `config_tier12.yaml` |
| Tier 5 ADME direct | `tier5_admet_direct` | 598 | `config_adme_direct.yaml` |
| Tier 5 ADME analogue | `tier5_admet_analog` | 358 | `config_adme_analogue.yaml` |
| Tier 5 ADME comparison | `tier5_admet_comparison` | 100 | `config_adme_comparison.yaml` |
| Tier 7 | `tier7_synclaw` | 1,000 | `config_tier7.yaml` |

Gym converts `messages` to `responses_create_params.input`, sets `dataset` to
`litmus_bench_v0.3` and copies `uuid` to `task_id`. For direct answers, Gym reads `output_regex` and the optional `match`
rule from `task_config`. For Tier 7, it uses the target, tool exclusions and
budgets in `task_config` to build the agent context and check the published
messages. `metadata.synclaw.subset` identifies the Tier 7 source subset.

## Prepare

```bash
# Full benchmark (Tiers 1, 2, 5 and 7)
gym eval prepare --benchmark litmus-bench
```

To prepare only selected tiers, use one of these alternatives.

```bash
# Direct questions only (Tiers 1, 2 and 5)
gym eval prepare --benchmark litmus-bench/config_direct

# Tier 7 only
gym eval prepare --benchmark litmus-bench/config_tier7

# Optional individual subsets, in one run or separately:
gym eval prepare --benchmark litmus-bench/config_tier12 \
    --benchmark litmus-bench/config_adme_direct \
    --benchmark litmus-bench/config_adme_analogue \
    --benchmark litmus-bench/config_adme_comparison
```

Preparation downloads the held-out file, verifies its SHA-256, row count, schema,
and question-family counts, then writes gitignored datasets under `data/`.
A `.source.json` sidecar records the source and prepared-content fingerprints;
Gym rebuilds cached artifacts when these do not match. Re-run preparation after
updating the checkout, before evaluating an existing local benchmark file.

For an exact local copy, pass `+prepare_script_args.source_dir=/path/to/release`;
that directory must contain the published `validation.jsonl`. The same checks
apply. Source selection and content pins live in `prepare.py`.

`gym eval plan` accepts one dataset at a time, so plan the full benchmark in
two calls using `--benchmark litmus-bench/config_direct` and
`--benchmark litmus-bench/config_tier7` with separate `--out` paths.

## Evaluate

For Tier 7, [build the BioNeMo-SynClaw database](../../environments/synclaw/README.md#building-the-bionemo-synclaw-database)
with `python resources_servers/synclaw/prepare_db.py`. Direct-only runs need no
BioNeMo-SynClaw installation or database.

Use the same benchmark selector for preparation and evaluation. This example
runs all four tiers.

Because `--limit` selects the first tasks in the combined dataset and can skip
entire tiers, use `--task-ids-file` instead for a smoke test across tiers.

```bash
gym eval run \
  --benchmark litmus-bench \
  --model-type vllm_model \
  --model "$MODEL" \
  --model-url "$MODEL_URL" \
  --split benchmark \
  --output results/litmus-bench.jsonl \
  ++policy_model.responses_api_models.vllm_model.propagate_context_overflow_errors=true
```

Direct-answer benchmarks default to five attempts per question and report
accuracy. Tier 7 defaults to one attempt and reports mean reward. Report
these separately. The direct-answer config allows 131,072 output tokens
and individual ADME configs allow 8,192. Tier 7 enforces each task's own budgets.

### Tier 7 retrosynthesis

`--benchmark litmus-bench/config_tier7` replaces `--benchmark synclaw_chembl_1k`.
It uses the same 1,000 ChEMBL targets with new IDs and ordering.
`metadata.sources[0].row_id` points to the line in
[SynFormer's target file](https://github.com/wenhao-gao/synformer/blob/bef02bc4481adf3ed792090fc6169331d4d0553a/data/chembl_filtered_1k.txt)
(lines 2–1001, with the header on line 1). The release
strips isotope labels from three radiotracers because the stock lacks labelled
building blocks. Match historical results by `canonical_target_smiles`.

For comparable scores, use BioNeMo-SynClaw v0.1.1, the 2026-12-01 eMolecules stock
plus 37 common reagents, and a tool-capable endpoint with a 262,144-token
context. Keep the vLLM overflow flag above so a context refusal ends the
rollout with its best route. See [endpoint setup](../../environments/synclaw/README.md#hosted-model-endpoint)
and [replica routing](../../environments/synclaw/README.md#vllm-replicas-recommended-for-throughput).

Each scored Tier 7 rollout records the configured SQLite file’s SHA-256 in
`db_sha256`. When staging is enabled, `staged_db_sha256` identifies the local
copy used by the tools. SQLite backups can change header bytes, so compare
`db_sha256` across runs.

Report the fraction of rows with `exact_reconstruction=true` alongside mean
reward. The [verifier](../../environments/synclaw/README.md#verification-logic)
awards 1 for an exact reconstruction, 0.5 × similarity for an accepted analogue,
and 0 without an accepted pathway.

## Examples

[Bundled examples](data/examples/) use Gym's prepared v0.3 format and run
without downloading the full dataset. The direct-answer files contain five
questions each from Tiers 1 and 2 and ten per ADME category.

### Direct answers

Start the Litmus resources server and model bridge. For NVIDIA's inference gateway:

```bash
: "${NVIDIA_API_KEY:?Set NVIDIA_API_KEY first}"

gym env start \
  --resources-server litmus_agent \
  --model-type vllm_model \
  --model-url https://inference-api.nvidia.com \
  --model azure/openai/gpt-5.5 \
  '++policy_api_key=${oc.env:NVIDIA_API_KEY}' \
  ++policy_model.responses_api_models.vllm_model.extra_body.reasoning_effort=medium
```

In another terminal:

```bash
gym eval run --no-serve \
  --agent litmus_agent_agent \
  --input benchmarks/litmus-bench/data/examples/litmus-tier12_example.jsonl \
  --output results/litmus-tier12-example.jsonl \
  --num-repeats 1 \
  --concurrency 8 \
  --max-output-tokens 8192
```

For ADME examples, use
`data/examples/adme-tier5-<subset>_example.jsonl`, where `<subset>` is `direct`,
`analogue`, or `comparison`. Give each run its own output file. Explicit input
files use `--num-repeats` directly; increase it for repeated-rollout profiling.

Reward profiling consumes the materialized inputs written beside the rollout:

```bash
gym eval profile \
  --inputs results/litmus-tier12-example_materialized_inputs.jsonl \
  --rollouts results/litmus-tier12-example.jsonl
```

### Tier 7

The [Tier 7 examples](data/examples/litmus-tier7_example.jsonl) use the five
public BioNeMo-SynClaw targets with example-specific UUIDs. After building the
database, [start the BioNeMo-SynClaw servers](../../environments/synclaw/README.md#running-servers)
and run this in another terminal.

```bash
gym eval run --no-serve \
  --agent synclaw_agent \
  --input benchmarks/litmus-bench/data/examples/litmus-tier7_example.jsonl \
  --output results/litmus-tier7-example.jsonl \
  --num-repeats 1
```

## License

Tier 1/2 and Tier 7 rows declare `CC-BY-SA-4.0`. The original Tier 7 validation
structures come from ChEMBL (CC BY-SA 3.0) via SynFormer. ADME rows declare `OpenMDW-1.1`.
The direct-answer benchmark and training configs record both as
`CC-BY-SA-4.0 AND LicenseRef-OpenMDW-1.1`. The `LicenseRef` spelling represents
the dataset's OpenMDW license in Gym's SPDX-expression field; each source row's
`question_license` is retained unchanged. See the linked dataset card for terms.
