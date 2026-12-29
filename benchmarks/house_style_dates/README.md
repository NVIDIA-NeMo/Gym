# House-style dates

A synthetic date-normalization benchmark used by the [GEPA recipe](../../cookbook/gepa/README.md).
The model must return a date in `YYYY-MM-DD` format. Slash-separated dates use a hidden
**day-first** convention; two-digit years denote 2000–2099. The baseline prompt states
only the output format and year range, so optimization can discover the convention.

## Data and preparation

These Apache-2.0 tasks were authored in Gym. No external dataset or download is required.
`prepare.py` reproduces the original recipe rows and ordering using Python's seeded
`random.Random`, calendar-valid date pools, sampling without replacement, and shuffling.
Each split owns its random stream and decade; generating another split consumes none of its state.

| Split | Seed | Years | Tasks | Ambiguous / controls |
| --- | --- | --- | --- | --- |
| train | 11 | 2000–2009 | 48 | 36 / 12 |
| validation | 23 | 2010–2019 | 48 | 36 / 12 |
| test | 37 | 2020–2029 | 48 | 36 / 12 |

IDs remain `<split>-<seed>-<index>` before and after prompt rendering and materialization.
Both IDs and normalized dates are disjoint across splits. Controls use ISO dates or English
ordinal dates. `example.jsonl` contains the first five train tasks and is not a fourth split.
Generated full splits stay out of git; only the example is committed.

```sh
gym eval prepare --benchmark house_style_dates
gym env validate house_style_dates
```

The default config declares train and validation as such and test as the benchmark dataset.
`house_style_dates/search` selects a combined train/validation input for `plan_benchmark`,
which currently returns only benchmark-type rows. The original `split` field survives
under `task_input.metadata`; the recipe passes the two partitions separately to GEPA. Test is absent from
this search input. Both configurations use the same taskset and `single_agent_turn` environment server,
so search and standalone evaluation preserve the full task identity.

## Task and scoring contract

The benchmark reuses `simple_agent` and the `string_match` resources server. The template
renders only `metadata.date_text` into the user message. Prepared rows use a `task_id` envelope
and `task_input`; descriptive fields (including source IDs, split, and seed) live in its `metadata`.
The reference `expected_answer`, split, and seed never enter the model prompt. Candidate placement changes
only the system message and preserves task identity and verifier settings.

The resources server grades the full response against the ISO reference, case sensitively,
after stripping surrounding whitespace: correct answers earn 1; wrong answers earn 0.
The headline metric is mean reward. There are no tools, sandbox, or judge-model calls.
Preparation and grading are deterministic; model answers can vary. There is no episode
deadline configured here; the agent's model-call limits apply. The recipe's documented
Terra/Sol run uses the model server's default sampling and output budget, and one repeat.

## Check and evaluate

```sh
python -m pytest benchmarks/house_style_dates/tests -q -o addopts=''
# Configure a policy model first; this command makes model calls.
gym eval run --benchmark house_style_dates --split benchmark --limit 5 \
  --num-repeats 1 --output results/house_style_dates_smoke.jsonl
```

The benchmark is experimental and unverified. Historical recipe scores are not a baseline
for this extracted configuration; inspect real rollout and verifier evidence before baselining.
