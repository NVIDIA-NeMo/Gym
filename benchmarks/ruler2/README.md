# RULER v2 (`ruler2`) benchmark

Long-context benchmark suite from
[NVIDIA-NeMo/Skills/dataset/ruler2](https://github.com/NVIDIA-NeMo/Skills/tree/main/nemo_skills/dataset/ruler2).

Twelve sub-tasks across three families:

| Family | Sub-tasks | Source data |
| --- | --- | --- |
| `mk_niah_*` (multi-key needle-in-haystack) | basic, easy, medium, hard | synthetic + `cais/mmlu` |
| `mv_niah_*` (multi-value NIAH) | basic, easy, medium, hard | synthetic + `cais/mmlu` |
| `qa_*` (long-doc QA) | basic, easy, medium, hard | `hotpotqa/hotpot_qa` |

Each sub-task is generated synthetically with tokenizer-aware length
control: the generator binary-searches the haystack/document count so
total tokens (using the model's tokenizer) stay under a configurable
`max_seq_length`.

Per-sub-task verifier routing — wired into the JSONL by `prepare.py` so
the [`ruler2` resources server](../../resources_servers/ruler2/README.md)
verifies each row correctly:

| Sub-task | `eval_type` | `match_type` |
| --- | --- | --- |
| `mk_niah_basic`, `mk_niah_easy` | `ruler2` | `all` |
| `mk_niah_medium`, `mk_niah_hard` | `multichoice` | — |
| `mv_niah_basic`, `mv_niah_easy`, `mv_niah_hard` | `ruler2` | `all` |
| `mv_niah_medium` | `ruler2` | `2steps` |
| `qa_basic`, `qa_easy`, `qa_medium`, `qa_hard` | `ruler2` | `part` |

## Prepare benchmark data

```bash
gym eval prepare --benchmark ruler2
```

Knobs (set via env or pass to `prepare.py` directly):

| Variable | Default | Meaning |
| --- | --- | --- |
| `RULER2_MODEL` | `nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16` | Tokenizer for length control |
| `RULER2_MAX_SEQ_LENGTH` | `16384` | Total token budget per sample |
| `RULER2_DATASET_SIZE` | `100` | Per-sub-task sample count |
| `RULER2_TASKS` | (all 12) | Comma-separated subset of canonical tasks (or `none`) |
| `RULER2_EXTENSION_TASKS` | (empty) | Opt-in stress-extension tasks (excluded from canonical `ruler2_suite_avg`) |
| `RULER2_RECIPE_ONLY` | `0` | Emit compact offline extension recipe manifest JSONL (extension tasks only) |
| `RULER2_ATOMIC_CONCAT` | `0` | Worker-bounded concurrency and atomic temporary-file concatenation for canonical tasks |
| `RULER2_MAX_WORKERS` | auto | Concurrency cap (`1` at `>= 2M` and `2` at `>= 512K` with `--atomic-concat`, `4` default) |
| `RULER2_MAX_BUFFER_MIB` | `256` | Fail-loud per-sample prompt byte guard in MiB for extension assembly |
| `RULER2_RESERVED_OUTPUT_TOKENS` | `64` | Output token reserve enforced during extension prompt assembly |
| `RULER2_PROMPT_CONFIG` | `benchmarks/ruler2/prompts/default.yaml` | Prompt template YAML accounted for during extension budget enforcement |
| `RULER2_SEED` | `42` | Deterministic generation seed |

You can also pass `--materialize-recipes <manifest.jsonl>` directly to
`benchmarks/ruler2/prepare.py` to materialize an offline extension recipe
manifest into audited Gym JSONL rows.

The first run installs `wonderwords`, `nltk`, `inflect`, `transformers`,
`tiktoken`, `tenacity`, `datasets`, `tqdm`, and `editdistance` into a
private `.venv/` at `benchmarks/ruler2/`. Subsequent runs reuse it.

## Chunked extension assembly, offline compact recipes, and opt-in stress tasks

With all opt-in flags off, `prepare.py` preserves canonical 12-task
generation unchanged. For ultra-long evaluations across selected nominal
scaling rungs plus the published 1,000,000-token point (`524288`, `1000000`,
`1048576`, `2097152`, `4194304`, `8388608`, `16777216`), this benchmark adds:

- **Worker-bounded atomic concatenation (`--atomic-concat`)** for canonical
  sub-tasks: bounds concurrent upstream subprocess generators (`prepare_niah.py`,
  `prepare_mmlu.py`, `prepare_qa.py`) and concatenates outputs via temporary
  files + atomic `os.replace`. Upstream canonical subprocesses themselves are
  unchanged.
- **Chunked prompt assembly** for opt-in extension tasks (`--extension-tasks`):
  uses chunked filler token accounting and at most four proportional/binary
  convergence passes so adapter-reported `rendered_input_tokens +
  reserved_output_tokens <= max_seq_length` (including
  `benchmarks/ruler2/prompts/default.yaml` template overhead and tokenizer
  chat-template framing). Role-framed rendered token counting requires an
  adapter with `supports_exact_rendered_count=True` (an `HFTokenizer` with a
  `chat_template`); `OpenAITokenizer` (plain-text `tiktoken` joins),
  template-less HF tokenizers, and `GeminiTokenizer` fail loudly with
  `ValueError`. Note that exact token counting still allocates full token-ID
  lists in memory during verification, and exceeding `--max-buffer-mib` raises
  `ValueError` loudly rather than truncating or dropping evidence.
- **Offline compact extension recipes (`--recipe-only` and `--materialize-recipes`)**:
  `--recipe-only` writes KiB-scale deterministic recipe manifests to
  `benchmarks/ruler2/data/ruler2_ext_recipes.jsonl` by default (never
  overwriting `ruler2_benchmark.jsonl`) and loudly rejects unsupported
  canonical tasks (`ValueError`). Each recipe binds `tokenizer_fingerprint` and `prompt_template_sha256` into
  `recipe_id`, and `materialize_recipe_row()` fails loudly (`ValueError`) on
  tokenizer or prompt-template drift. NeMo Gym evaluation consumes materialized
  JSONL rows produced directly via `--extension-tasks` or materialized on
  demand from a recipe manifest via `--materialize-recipes <manifest.jsonl>`
  (or `materialize_recipe_row()`).

Four opt-in stress-extension tasks are available via `--extension-tasks`
(all routed to `eval_type=ruler2_exact` / `match_type=exact_single` and kept
strictly outside canonical `ruler2_suite_avg`):

| Extension task | Focus | Independent oracle |
| --- | --- | --- |
| `perturbation_niah_v1` | Paired clean vs single-transform query perturbation (`case_fold`, `punctuation_strip`, `constrained_paraphrase`) sharing a byte-identical haystack assembled once; case-insensitive record identifier semantics stated in prompt | Exact pair identity + verbatim evidence uniqueness |
| `temporal_retraction_v1` | Timestamped `SET` / `RETRACT` ledger replay placed in shuffled document order (latest, retracted -> `NONE`, retract-then-set, absent -> `NONE`) | `replay_temporal_events()` on events parsed from final prompt |
| `abstention_qa_v1` | Matched answerable/unanswerable pairs sharing an assembled haystack with single-slot distractor swap (no format cue leak) | Exact target value and entity absence verification |
| `multihop_chain_v1` | Directed 3-hop opaque-ID chains with near-miss shared-prefix dead-end branches, backward distractors, and a disconnected 3-hop decoy chain | `verify_unique_hop_path()` (unique path + edge necessity) on final prompt |

Notes on methodology: `perturbation_niah_v1` measures paired clean vs
perturbed accuracy deltas on a byte-identical haystack; it does not measure
reference-trace attention or cache divergence. Extension haystacks use neutral
procedural filler explicitly labeled as `synthetic_neutral_v1`. Every row
records `realized_char_depth_fractions`, and fast HF tokenizers also record
`realized_token_depth_fractions` mapped from one rendered offset-mapping
tokenization via `return_offsets_mapping=True` plus a direct chat-template
tokenization for parity (set to `null` when
`offset_mapping` is unavailable).

## Start environment

```bash
gym env start \
    --benchmark ruler2 \
    --model-type vllm_model
```

## Collect rollouts

```bash
gym eval run --no-serve \
    --agent ruler2_benchmark_simple_agent \
    --input benchmarks/ruler2/data/ruler2_benchmark.jsonl \
    --output results/ruler2_rollouts.jsonl \
    --prompt-config benchmarks/ruler2/prompts/default.yaml \
    --num-repeats 4
```

The generated rows carry a plain `question` field rather than a
pre-populated `responses_create_params.input` — `--prompt-config` (the same
template the benchmark config declares) is what turns them into input
messages.

## Metrics

`compute_metrics()` emits:

- Overall `pass@k/accuracy` and `pass@1[avg-of-k]/accuracy` over the
  whole 12-task suite.
- Per-sub-task breakdown like `mk_niah_basic/pass@1[avg-of-4]/accuracy`,
  `qa_hard/pass@4/accuracy`, etc. via `compute_subset_metrics(subset_key="task")`.
- A Tier-3 composite suite mean: arithmetic mean of the per-sub-task
  accuracy across all 12 sub-tasks, emitted as
  `ruler2_suite_avg/pass@1[avg-of-k]/accuracy` (only when all 12
  sub-tasks are present in the run). Mirrors the
  [`ruler2_score.compute_score`](https://github.com/NVIDIA-NeMo/Skills/blob/main/nemo_skills/dataset/ruler2/ruler2_score.py)
  aggregation in NeMo Skills.

Canonical-only `compute_metrics()` output keys remain unchanged by default.
When opt-in extension tasks are evaluated, the `ruler2` resources server
enforces strict `(task, eval_type)` isolation, emits `ruler2_ext_avg/...` and
`ruler2_ext_harmonic/...` once all 4 `eval_type=ruler2_exact` extension tasks
are present (never mixed into `ruler2_suite_avg`), reports arm-specific rates
plus `paired_delta` for correlated paired tasks (`perturbation_niah_v1`,
`abstention_qa_v1`) without pooled Wilson CIs, and emits 95% Wilson score CIs
(approximate binomial interval for independent binary trials) strictly for
single-rollout independent binary tasks (`temporal_retraction_v1`,
`multihop_chain_v1`). Opt-in canonical fail-loud harmonic mean
(`ruler2_suite_harmonic/...`) is available via `enable_suite_diagnostics: true`
on `Ruler2ResourcesServerConfig`.
