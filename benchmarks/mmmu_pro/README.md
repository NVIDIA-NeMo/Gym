# MMMU-Pro benchmark proposal

Add two public NeMo Gym presets for MMMU-Pro. The presets would use the public
[Apache-2.0 dataset](https://huggingface.co/datasets/MMMU/MMMU_Pro/tree/0d7426df4ccb3d8704a992fe6850abee7c262127)
and a vision-capable policy model. Each preset declares one dataset so that it
can be selected independently with `gym eval prepare` and `gym eval run`.

## Proposed configuration

The following YAML is a proposal. It requires a data preparer and validation of
the deterministic scorer before the presets can be enabled.

`benchmarks/mmmu_pro/config.yaml` would register `mmmu_pro` for the standard
10-option image-and-text split.

```yaml
config_paths:
  - resources_servers/mcqa/configs/mcqa.yaml

prepare_script_args:
  dataset_revision: 0d7426df4ccb3d8704a992fe6850abee7c262127
  variant: standard

mmmu_pro_mcqa_resources_server:
  _inherit_from: mcqa
  resources_servers:
    mcqa:
      grading_mode: lenient_answer_colon_md

mmmu_pro_mcqa_simple_agent:
  _inherit_from: mcqa_simple_agent
  responses_api_agents:
    simple_agent:
      max_steps: 1
      resources_server:
        name: mmmu_pro_mcqa_resources_server
      datasets:
        - name: mmmu_pro
          type: benchmark
          jsonl_fpath: benchmarks/mmmu_pro/data/standard.jsonl
          prompt_config: null
          prepare_script: benchmarks/mmmu_pro/prepare.py
          num_repeats: 3

mmmu_pro_mcqa_environment_server:
  _inherit_from: mcqa_environment_server
  environment_servers:
    single_agent_turn_legacy:
      resources_server:
        name: mmmu_pro_mcqa_resources_server
      agent_server:
        name: mmmu_pro_mcqa_simple_agent
```

`benchmarks/mmmu_pro/vision.yaml` would register `mmmu_pro/vision` for the
screenshot-only split, replacing the dataset list in the standard preset.

```yaml
config_paths:
  - benchmarks/mmmu_pro/config.yaml

prepare_script_args:
  variant: vision

mmmu_pro_mcqa_simple_agent:
  responses_api_agents:
    simple_agent:
      datasets:
        - name: mmmu_pro_vision
          type: benchmark
          jsonl_fpath: benchmarks/mmmu_pro/data/vision.jsonl
          prompt_config: null
          prepare_script: benchmarks/mmmu_pro/prepare.py
          num_repeats: 3
```

## Data and scoring

- Prepare the pinned `test` split of `standard (10 options)` and `vision`,
  with 1,730 rows per preset. Write stable task identifiers and materialize the
  question and images in `responses_create_params.input`, following the public
  [HLE-Diamond preparation pattern](https://github.com/NVIDIA-NeMo/Gym/blob/main/benchmarks/hle_diamond/config.yaml).
  Keep gold answers in grading fields outside the model input.
- Preserve every `<image N>` occurrence in the standard question and ordered
  options. The same image can occur more than once, and some standard requests
  need up to 35 image blocks. The vision preset sends the screenshot and the
  response-format instruction. Both presets request an `Answer: X` final line.
  See the [author’s input construction](https://github.com/MMMU-Benchmark/MMMU/blob/b26bdefc7e5e007962fde8f93b2bb53c99c8d13d/mmmu-pro/README.md#L58-L67).
- Grade each attempt by its extracted choice, with zero for unparseable answers.
  The existing Gym `mcqa` mode above is a candidate. Compare it on fixed model
  replies with the authors’ extraction logic and decide any needed scorer
  changes before activation. The [authors’ evaluator](https://github.com/MMMU-Benchmark/MMMU/blob/b26bdefc7e5e007962fde8f93b2bb53c99c8d13d/mmmu-pro/evaluate.py#L215-L275)
  falls back to a random guess on parse failures. Report the deterministic
  protocol explicitly when comparing with published scores.
- Use three seeded attempts per question, report each preset’s mean pass@1 over
  the three attempts, and report the equal-weight mean of the two preset scores
  when both runs are complete. Use `--num-repeats 3` and enable
  `num_repeats_add_seed` when collecting the reference runs. A full two-preset
  evaluation has 10,380 attempts.

## Acceptance checks

- Verify discovery and preparation for both presets from a fresh public checkout
  with no private artifacts or judge credentials.
- Check the 1,730-row counts and unique IDs, image ordering and repeats, the
  largest standard request, and the absence of transcribed question text from
  the vision model input.
- Replay fixed responses covering correct, incorrect, ambiguous, and unparsed
  answers. Document grading differences against the authors’ evaluator.
- Run a real smoke evaluation in both modes with three seeded attempts, then
  verify the per-mode scores and combined metric on full runs.
