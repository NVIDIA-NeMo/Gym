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
  with 1,730 unique upstream `task_id` values per preset. Materialize the model
  input in `responses_create_params.input`. For scoring, both modes need an
  `expected_answer` letter and `options` in the MCQA format `[{"A": "text"}, ...]`
  with non-null values for every valid choice. Match screenshot rows to the
  standard split by upstream ID and check the gold letter and option count.
  Keep the gold answer outside both model inputs and the choices outside the
  screenshot input. Key the preparation cache by dataset revision, mode, and
  prompt and renderer versions.
- Preserve every `<image N>` occurrence in the standard question and ordered
  options. The same image can occur more than once, and some standard requests
  need up to 35 image blocks. Reject missing referenced images during
  preparation. The vision preset sends one screenshot and the response-format
  instruction. Start with the authors' reasoning-prompt setting for both modes
  and record the exact prompt and answer format used in the parity check.
  See the [author’s input construction](https://github.com/MMMU-Benchmark/MMMU/blob/b26bdefc7e5e007962fde8f93b2bb53c99c8d13d/mmmu-pro/README.md#L58-L67).
- Score a parsed choice against the gold answer and score replies that yield
  no valid choice as zero. Validate the candidate `mcqa` mode before adoption.
  It can fall back to an earlier `Answer:` line or extract the leading letter
  from prose. Replay these cases, ambiguous choices and boxed answers against
  the [authors' evaluator](https://github.com/MMMU-Benchmark/MMMU/blob/b26bdefc7e5e007962fde8f93b2bb53c99c8d13d/mmmu-pro/evaluate.py#L215-L275),
  which falls back to a random guess on parse failures. Document differences
  before using the public preset to compare scores.
- Run each preset separately with `--num-repeats 3 +num_repeats_add_seed=true`
  on the reference vLLM route. Record resolved sampling and output limits
  and use the same setup across modes. Report each mode's
  `pass@1[avg-of-3]/accuracy` and take the arithmetic mean of those two values.
  A full two-preset evaluation has 10,380 attempts.

## Acceptance checks

- Add one experimental benchmark manifest per preset with canonical split
  `test`, public data revision, and the per-mode accuracy metric. Validate and
  prepare both presets from a fresh public checkout with no private artifacts
  or judge credentials. Keep prepared data out of Git.
- Check the 1,730-row counts and unique IDs, image ordering and repeats, the
  largest standard request, and the absence of transcribed question text from
  the vision model input. Compare rendered examples with the authors' input
  construction in both modes.
- Replay correct, incorrect, ambiguous, and unparsed answers, including earlier
  answer lines, leading letters in prose, and boxed answers. Document grading
  differences against the authors' evaluator.
- Run a real smoke evaluation in both modes, including the 35-image standard
  request. Make sure the endpoint allows that many image blocks and enough
  context for the prompt and answer. Record serving refusals as infrastructure
  failures and retry after correcting the endpoint limits. Report truncated or
  empty model replies separately from parse misses. Require full runs with no
  unresolved serving failures before reporting per-mode scores or their mean.
