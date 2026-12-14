# Litmus-Bench

[Litmus-Bench](https://huggingface.co/datasets/nvidia/Nemotron-RL-litmus-bench-v0.3)
contains 3,056 held-out questions. The `litmus-bench` benchmark keeps the 2,056
direct-answer questions on the [Litmus verifier](../../resources_servers/litmus_agent/README.md).
`litmus-bench/config_tier7` runs 1,000 retrosynthesis questions with the
[BioNeMo-SynClaw agent](../../responses_api_agents/synclaw_agent/README.md) and BioNeMo-SynClaw resources server.
Select both benchmarks to evaluate the full release.

| Subset | Question families | Questions | Config |
| --- | --- | ---: | --- |
| Tier 1/2 | `tier1_rdkit`, `tier2_rdkit` | 1,000 | `config_tier12.yaml` |
| ADME direct | `tier5_admet_direct` | 598 | `config_adme_direct.yaml` |
| ADME analogue | `tier5_admet_analog` | 358 | `config_adme_analogue.yaml` |
| ADME comparison | `tier5_admet_comparison` | 100 | `config_adme_comparison.yaml` |
| Tier 7 | `tier7_synclaw` | 1,000 | `config_tier7.yaml` |

Preparation copies each top-level `uuid` to `task_id` and removes `agent_ref`.
Gym routes each prepared dataset to its configured agent. Direct questions keep
their answer extraction and matching rules. For Tier 7, preparation checks the
published messages against the target and budgets in `metadata.synclaw` and
builds the agent context. The verifier scores submitted pathways against the target.

## Prepare

```bash
# Omit the second benchmark for direct questions only.
gym eval prepare --benchmark litmus-bench --benchmark litmus-bench/config_tier7

# Optional individual subsets:
gym eval prepare --config benchmarks/litmus-bench/config_tier12.yaml
gym eval prepare --config benchmarks/litmus-bench/config_adme_direct.yaml
gym eval prepare --config benchmarks/litmus-bench/config_adme_analogue.yaml
gym eval prepare --config benchmarks/litmus-bench/config_adme_comparison.yaml
```

Preparation downloads the held-out file, verifies its SHA-256, row count, schema,
and question-family counts, then writes gitignored datasets under `data/`.
A `.source.json` sidecar records the source and prepared-content fingerprints;
Gym rebuilds cached artifacts when these do not match. Re-run preparation after
updating the checkout, before evaluating an existing local benchmark file.

For an exact local copy, pass `+prepare_script_args.source_dir=/path/to/release`;
that directory must contain the published `validation.jsonl`. The same checks
apply. Source selection and content pins live in `prepare.py`.

## Evaluate

For Tier 7, [build the BioNeMo-SynClaw database](../../environments/synclaw/README.md#building-the-bionemo-synclaw-database)
with `python resources_servers/synclaw/prepare_db.py`. Direct-only runs need no
BioNeMo-SynClaw installation or database.

To run both benchmarks, supply both selectors. For Tier 7 alone, omit
`--benchmark litmus-bench`.

```bash
gym eval run \
  --benchmark litmus-bench \
  --benchmark litmus-bench/config_tier7 \
  --model-type vllm_model \
  --model "$MODEL" --model-url "$MODEL_URL" \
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
It uses the same 1,000 [SynFormer](https://github.com/wenhao-gao/synformer)
ChEMBL targets (`chembl_filtered_1k.txt`) with new IDs and ordering. The release
strips isotope labels from three radiotracers because the stock lacks labelled
building blocks. Match historical results by `canonical_target_smiles`.

For comparable scores, use BioNeMo-SynClaw v0.1.1, the 2026-12-01 eMolecules stock
plus 37 common reagents, and a tool-capable endpoint with a 262,144-token
context. Keep the vLLM overflow flag above so a context refusal ends the
rollout with its best route. See [endpoint setup](../../environments/synclaw/README.md#hosted-model-endpoint)
and [replica routing](../../environments/synclaw/README.md#vllm-replicas-recommended-for-throughput).

Report the fraction of rows with `exact_reconstruction=true` alongside mean
reward. The [verifier](../../environments/synclaw/README.md#verification-logic)
awards 1 for an exact reconstruction, 0.5 × similarity for an accepted analogue,
and 0 without an accepted pathway.

## Training

Use the BioNeMo-SynClaw resources server project to prepare the unified `train.jsonl`.
The training config routes 47,118 direct questions and 47,217 Tier 7 questions
to their respective agents. The standalone Litmus verifier configs still
reference the v0.2 direct-only training data.

```bash
uv run --locked --project resources_servers/synclaw python -m benchmarks.litmus-bench.prepare --train
gym dataset collate --config benchmarks/litmus-bench/config_train.yaml \
  --mode train_preparation --output-dir data/litmus-bench
```

For an exact local export, append `--source-dir /path/to/release` to the preparation command.

## Examples

Ten-question samples from the public v0.2 held-out data are committed under
`data/examples/`: five Tier 1 plus five Tier 2 questions, and ten per ADME
category, taking the first rows in source order. All examples are direct-answer
questions. The resource server's
`data/example.jsonl` contains one question from each of the five families.

Start the resource server and model bridge, then pass a bundled example as
explicit input with `--no-serve`. For NVIDIA's inference gateway:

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

## License

Tier 1/2 and Tier 7 rows declare `CC-BY-SA-4.0`. The original Tier 7 validation
structures come from ChEMBL (CC BY-SA 3.0) via SynFormer. ADME rows declare `OpenMDW-1.1`.
The direct-answer benchmark and training configs record both as
`CC-BY-SA-4.0 AND LicenseRef-OpenMDW-1.1`. The `LicenseRef` spelling represents
the dataset's OpenMDW license in Gym's SPDX-expression field; each source row's
`question_license` is retained unchanged. See the linked dataset card for terms.
