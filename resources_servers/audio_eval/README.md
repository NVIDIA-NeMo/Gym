# Audio evaluation resources server

One resources server scores the speech and audio benchmarks under `benchmarks/` that declare `audio_eval` as their
resources server. It is for evaluation only: the reward is a constant placeholder, so it gives a trainer no signal. The
generic evaluator covers ASR (several normalizations), mixed error rate, speech translation (BLEU), hallucination,
punctuation and multi-speaker cpWER; benchmark-specific scorers (language identification and entity recovery, for
example) are added together with their benchmarks. A benchmark ships a `profiles.json` and a Gym `config.yaml` that
inherits this server's config and sets `profile_contracts` to its profile file. The benchmarks are listed in the
"Speech and audio benchmarks" section of the [root README](../../README.md).

## Scoring model

Many audio metrics (corpus WER and BLEU, session merging, per-subset micro averages) are not averages of per-rollout
scores, so scoring is corpus-level:

- `verify` checks the request, extracts the assistant text, runs the profile's judge call if it has one, and returns
  a **constant placeholder reward of 0.0** (it is not a completed-generation indicator). Do not read the per-row
  reward as a quality signal; the server is evaluation only.
- `aggregate_metrics` scores all unmasked rows per profile and publishes flat scalar metrics named
  `audio/<profile>/pass@1/<metric>` (and `audio/<profile>-<subset>/...` for each `subset_for_metrics` value).
  These are the benchmark results.
- `no_answer` is the percentage of scored entries whose extracted answer is empty or `None`: two empty answers out of
  four report `no_answer` 50.0.
- A response is scored when it is `completed`, truncated at `max_output_tokens`, or `incomplete` because the model
  ended its turn without an answer (`metadata.ng_termination_reason` of `incomplete_reasoning` or `empty_output`: the
  hypothesis is empty, as in NeMo Skills). Only an infrastructure outcome (`failed`, `cancelled`, or `incomplete` for
  another reason such as `content_filter`) is a masked row (`mask_sample`, `failure_kind:
  audio_eval:generation_failed`) excluded from the metrics. A failed or unusable judge reply masks the row with
  `failure_kind: judge_failed`.
- A request that no retry can fix (a `benchmark_profile` the server was not given, a source row that no longer matches
  its digest, a judge template that names a field the row lacks) is answered with HTTP 422 and is not retried.
- A verified row whose `sample_id` repeats, or whose source row no longer matches its digest, is skipped at
  aggregation and counted in `audio/skipped_rows/duplicate_sample_id` and `audio/skipped_rows/changed_source_row`.
- Run with one rollout per task (`num_repeats=1`): corpus metrics are defined per source row and
  `aggregate_metrics` rejects repeats (it checks the rollouts before masked ones are removed). Every benchmark config
  declares `num_repeats: 1`, but Gym does not pass the repeat count to a resources server at startup, so
  `--num-repeats N` with N above 1 collects all rollouts and only then fails in `aggregate_metrics`; keep it at 1.

## Profile contract

`profiles.json` maps a profile name to its contract; the server reads it once at startup and fails fast if it is
empty or inconsistent. For every profile it resolves the evaluator module and the metrics class, builds the evaluator
(so an unknown `++eval_config.*` key or `normalization_mode` fails at startup, not at scoring time), and, for a judged
profile, requires a judge model server with an endpoint.

| Key | Meaning |
|---|---|
| `skills.EVAL_ARGS` | `++eval_type=<evaluator>` and `++eval_config.<key>=<value>` settings (for example `report_loop_cleaned=true`, see [Loop-cleaned scores](#loop-cleaned-scores)). These two forms are the only ones accepted; any other token raises when the profiles load. |
| `skills.METRICS_TYPE` | Metrics aggregator for the profile. |
| `judge_prompt_template` | Optional `system`/`user` templates, filled from the source row and the generation, for a judged profile. |
| `request`, `prompt_override` | Used by benchmark preparation, not by the server. |

To avoid repeating identical contracts, a `profiles.json` may add a top-level `defaults` object that every profile
inherits (an object-valued key such as `request` or `skills` merges one level deep with the profile's own, any other
value is replaced by the profile's), and `judge_prompt_templates`, named judge templates that a profile selects with
`"judge_prompt_template": "<name>"`. `load_profiles` resolves both, so consumers always see complete contracts.

### Scorers are found by name

`++eval_type=<name>` and `METRICS_TYPE` name modules; there is no registry file, so adding a scorer means adding a module:

| Name | Module | Defines |
|---|---|---|
| evaluator `foo-bar` or `foo_bar` | `_scoring/evaluation/evaluator/foo_bar.py` | a function `eval_foo_bar`, or exactly one `BaseEvaluator` subclass |
| metrics `foo-bar` or `foo_bar` | `_scoring/evaluation/metrics/foo_bar_metrics.py` | exactly one `BaseMetrics` subclass |
| either, `nemo_skills.dataset.<dataset>.scorer::<Class>` | `_scoring/dataset/<dataset>/scorer.py` | `<Class>` |

A metrics name may carry a variant suffix: `foo_bar_open_ended` uses `foo_bar_metrics.py` when no module matches the full
name, if that module declares the suffix in a module-level `VARIANTS = ("open_ended", ...)`; an undeclared suffix (a typo
such as `audio_wer`) is a `KeyError`. The generic evaluator is `audio` (WER, CER, mixed error rate, BLEU, punctuation, multi-speaker cpWER, selected by
the row's `task_type`); `audio` metrics aggregate its output and judge ratings. A benchmark-specific scorer lives in
its own modules, and a module that needs a text normalization mode or a task type of the generic evaluator adds it with
`register_normalization_mode` or `register_task_type` (in `audio.py`) when it is imported.

A scorer whose judge call is not a prompt template defines a module-level `JUDGE` in its evaluator module. The object has
`validate(settings)` (raise `ValueError` for settings it cannot judge), `request(row)` (the chat request for a scored
row) and `fields(completion, row)` (the row fields the reply contributes), as described in `judges.py`; a profile that
names that evaluator is then judged without a `judge_prompt_template`.

## Example data

`data/example.jsonl` holds five synthetic rows of an ASR profile (`example-asr` in `data/example_profiles.json`), each
with a 0.1-second silent WAV as a `data:` URI in `metadata.audio_data`, so no audio file is committed.
`create_examples.py` writes them. To run the example, set the profile file, since the shared config leaves it empty
for a benchmark to fill in:

```bash
gym env start --config resources_servers/audio_eval/configs/audio_eval.yaml --model-type vllm_model \
    +audio_eval.resources_servers.audio_eval.profile_contracts=resources_servers/audio_eval/data/example_profiles.json
```

The reply of the model is not meaningful (the audio is silence); the rows only exercise the request, verify and
corpus-scoring path. `data/example_rollouts.jsonl` was collected with a stub chat model that returns a fixed
transcript per request, so its metrics (`audio/example-asr/pass@1/wer` of 8.57) are not a model result.
`data/example_metrics.json` comes from `gym dataset collate` in `example_validation` mode, which also adds
`task_source` to `example.jsonl`.

## Prepared rows

Each row carries the Gym request fields plus `benchmark_profile`, `sample_id`, a `task_id` equal to `sample_id`, the
immutable source row `ng_source_row` and its digest `ng_source_row_sha256`
(`resources_servers.audio_eval.profiles.source_hash`). `task_id` is the stable identity Gym keeps for resume and
comparison, so a re-prepared, narrowed or reordered benchmark keeps it. `benchmarks.audio_manifest.build_row` stores
the source row after a JSON round trip and hashes that form, so the digest survives the JSONL file (a NaN or an
integer beyond 64 bits fails at prepare time). The server rejects a request whose source row no longer matches its
digest and scores the source row, not the request copy. `resources_servers.audio_eval.profiles.load_profiles` is the shared profile loader.

## Preparing and running an audio benchmark

Every benchmark below `benchmarks/` is prepared and run the same way (the benchmark README gives its sizes, narrowing
arguments and caveats):

```bash
gym eval prepare --benchmark <name>
gym eval run --benchmark <name> --model-type vllm_model --split benchmark --num-repeats 1 \
    --output results/<name>_rollouts.jsonl
```

- The model server must accept audio (`vllm_model` or a compatible audio-capable endpoint).
- Audio is written under `benchmarks/<name>/data/` and rows reference it by absolute local path. If the model server
  sees that directory elsewhere (a container mount), prepare with the path it will see, for example
  `+prepare_script_args.audio_root=/data/<name>`.
- `+prepare_script_args.max_samples_per_profile=20` keeps only the first rows of each profile (a smoke run). A few
  benchmarks cap per subset, locale or pair instead (`max_samples_per_subset`, `max_samples_per_locale`,
  `max_samples_per_pair`); their READMEs say so.
- The default of every narrowing argument is the complete benchmark. Narrowed, capped or `audio_root`-remapped data is
  never reported as already prepared, so a later default `prepare` rebuilds the full set.
- Per-row rewards are placeholders (`0.0`); read the corpus metrics, published as `audio/<profile>/pass@1/<metric>` in
  `rollouts_aggregate_metrics.json`, and keep `num_repeats` at 1.
- Unless a benchmark README says otherwise, requests use the `greedy` preset (temperature 0, seed 0, thinking
  disabled, at most 256 output tokens) with the benchmark's fixed prompt. Scores are of the original model output;
  see [Loop-cleaned scores](#loop-cleaned-scores) for the optional second set after repetition cleanup.

## Loop-cleaned scores

A model that loops (`profit profit ... profit rose`) produces insertions, which WER-style metrics are meant to count:
with the reference `profit rose` and the word `profit` repeated 20 times before `rose`, the original output scores
19 insertions and 950% WER. Collapsing the repetition before scoring would report 0%. So profiles score the original
output by default, and loop cleanup (`cleanup_generation_loops` in `_scoring/text.py`: repeated character runs and
repeated blocks) is reported next to it, from the same model outputs and without a second model call:

| `++eval_config.*` setting | Effect |
|---|---|
| none (default) | Primary scores of the original output only. |
| `report_loop_cleaned=true` | Primary scores of the original output, unchanged, plus an auxiliary group scored from the loop-cleaned text by the same evaluator and metrics. |
| `cleanup_generation_loops=true` | Only the loop-cleaned text is scored and published under the profile's usual name (the original stays in `generation_raw`). Kept for compatibility; prefer `report_loop_cleaned`. |

Group names: the primary group keeps its keys (`audio/<profile>/pass@1/<metric>`, and
`audio/<profile>-<subset>/...` for `subset_for_metrics` values). The auxiliary group is `<profile>.loop_cleaned` with
the same metric keys (`audio/<profile>.loop_cleaned/pass@1/<metric>`, `audio/<profile>.loop_cleaned-<subset>/...`),
and it counts the same rows (`num_entries`). `get_key_metrics` publishes both. In the rows `score_rows` returns, the
primary text stays in `generation` and the cleaned text is added as `generation_loop_cleaned`.

The settings are validated at startup, like every `++eval_config.*` key: each must be `true` or `false`; setting both
raises; a misspelled name raises; a profile named `<profile>.loop_cleaned...` next to a profile that publishes that
group raises.

A judged profile (a `judge_prompt_template` or an evaluator with `JUDGE` hooks) cannot enable `report_loop_cleaned`:
its grade is computed once in `verify`, and a second grade for the cleaned text would double the judge cost, so the
server raises at startup. (`cleanup_generation_loops=true` on a judged profile still cleans the text the judge sees.)

## Judged profiles

Judged profiles (a `judge_prompt_template`, or an evaluator with `JUDGE` hooks) call a chat-completions judge through
Gym's judge mechanism. Point the server at a model server defined in `env.yaml`:

```bash
gym env start ... \
    +audio_eval.resources_servers.audio_eval.judge_model_server.name=judge_model
```

The server fails at startup if a judged profile is configured without `judge_model_server`, or if its endpoint is still
the `http://unset.local/v1` placeholder of the judge model config. The judge's model is the one the model server is
configured with; a benchmark's README names the judge its reference results use, and scores from other judges are not
comparable. `judge_max_concurrency` (default 40) bounds in-flight judge calls.

### Judge ratings

The `audio` metrics read a template judge's reply on a 0 to 5 rubric (the judge score is the rating times 20, and a
rating of 3 or more is correct). A reply is checked in `verify`, before the row is scored:

- `Rating: X` is accepted for any number from 0 to 5, fractions included, and may be written `X/5`.
- A rating outside 0 to 5 (`Rating: 6`, `Rating: -1`) or written on another scale (`Rating: 8/10`) is not clamped or
  rescaled. A `Rating:` label without a number is rejected too, so a "yes" in the explanation cannot stand in for it.
- A reply with no `Rating:` label still falls back to `Judgement: Yes/No`, then to the first plain yes or no.
- A reply with none of these is rejected rather than scored as a wrong answer.

A rejected reply is a judge error (`failure_kind: judge_unparseable`): the row is masked, `compute_metrics` skips it, and
recovery judges it again. A metrics module opts in by defining `check_judgement(text)`, which raises `ValueError`; the
server calls it on every template-judge reply of the profiles that use that module.

## Dependencies and data

`pyproject.toml` pins `kaldialign`, `whisper-normalizer`, `jiwer` and `jieba`, which define the scoring numerics, and lists
the libraries the scorers of the benchmarks import, so that one environment serves every benchmark.

## Known behaviors inherited from NeMo Skills

The scorers match NeMo Skills at the pinned commit so that results are comparable. These behaviors of that code are kept
as they are; an upstream issue should track them rather than this series changing them:

- `evaluate_pc_rate` can match several reference punctuation marks to one hypothesis mark, so punctuation F1 can exceed
  100%.
- A blank hypothesis is replaced by `"empty"` before scoring.
- A judge reply without a `Rating:` label falls back to `Judgement: Yes/No`, then to the first plain yes or no anywhere in the text (see "Judge ratings"); it never overrides a `Rating:` grade.

## Provenance and licensing

The scorers adapt code from other repositories, recorded in `ATTRIBUTIONS.md` and in each file header:

- `_scoring/evaluation/`: evaluators and metrics adapted from NVIDIA-NeMo/Skills (Apache-2.0) and the NeMo cpWER
  implementation (Apache-2.0).
- `_scoring/chime8_normalizer.py` and `_scoring/chime8_normalizer_data/`: the CHiME-8 text normalizer adapted from
  chime-utils (MIT, derived from the OpenAI Whisper English normalizer, MIT) at a pinned commit, with NVIDIA's
  modifications under Apache-2.0; see its file header and `CHIME_UTILS_LICENSE`.
