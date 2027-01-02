# HLE-Diamond benchmark

[Dataset](https://huggingface.co/datasets/cais/hle-diamond) (MIT; the dataset card asks users not to
publicly share, re-upload or redistribute it) and
[announcement](https://lastexam.ai/blog/hle-diamond) (Center for AI Safety and Scale AI, 2026-09-22).

HLE-Diamond is a 1000-question subset of
[Humanity's Last Exam](https://huggingface.co/datasets/cais/hle) split into two partitions of 500
questions each: `reasoning` (the answer has to be derived) and `knowledge` (the answer has to be
recalled). 272 questions include an image; 796 are exact-match and 204 multiple choice. The model
must produce an explanation, a final answer and a confidence; an LLM judge compares the extracted
final answer with the reference answer.

Preparation pins revision `04eeb7efa7e3e4f83a00cbd5ce436a38fd5dda23` <!-- pragma: allowlist secret -->
of the `test` split and downloads it at run time. Nothing from the dataset is committed.

## Scope

| Benchmark | Rows | Prompt | Use |
| --- | --- | --- | --- |
| `hle_diamond` (default) | 1000 (272 with an image) | `prompts/default.yaml`, baked at prepare time (`prompt_config: null`) | the published no-tools setting; needs a vision-capable policy model |
| `hle_diamond/text` | 728 (no image) | `prompts/default.yaml` at rollout time | text-only policy models |
| `hle_diamond/opencode`, `hle_diamond/pi` | 728 | `prompts/opencode.yaml` | sandboxed code tools, no search (`opencode_agent` / `pi_agent` agent sessions) |
| `hle_diamond/opencode_search`, `hle_diamond/pi_search` | 728 | `prompts/opencode.yaml` | sandboxed code tools plus Tavily search (agent sessions) |
| `hle_diamond/opencode_reference` | 728 | `prompts/opencode.yaml` | `opencode_search` on the reference sandbox image (upstream's Python 3.11.16 environment) under upstream's egress policy; needs the OpenSandbox provider (see Reference preset) |
| `hle_diamond/opencode_full`, `hle_diamond/opencode_search_full` | 1000 (272 with an image) | `prompts/opencode.yaml`, baked at prepare time by `prepare_opencode_legacy.py` | deprecated: the OpenCode presets over the full set, images attached through `opencode run -f`, on `opencode_sandboxed_agent`; needs a vision-capable policy model |
| `hle_diamond/opencode_hle_tools` | 728 | `prompts/opencode.yaml` | upstream's with-tools protocol on every point Gym controls: `opencode_reference`'s agent, reference image and enforced egress with the Tavily tools replaced by upstream's `web_search` and `web_fetch` behind its blocklist (`resources_servers/hle_web_tools`, Tavily backend); needs the OpenSandbox provider; see Upstream web tools for the fidelity table |
| `hle_diamond/opencode_hle_tools_full` | 1000 (272 with an image) | `prompts/opencode.yaml`, baked at prepare time by `prepare_opencode_legacy.py` | `opencode_hle_tools` over the full set on the same agent session: the comparable denominator for the published with-tools column; image rows reach the model through OpenCode's file attachment (Image questions through OpenCode); needs a vision-capable policy model and the OpenSandbox provider |
| `hle_diamond/pi_hle_tools` | 728 | `prompts/opencode.yaml` | `opencode_hle_tools` on Pi: the same `web_tools` server, enforced egress, judge settings and environment note, with `pi_agent` in the Pi target of the reference image; needs the OpenSandbox provider (see Upstream web tools on Pi) |
| `hle_diamond/hermes_hle_tools` | 728 | `prompts/opencode.yaml` | `opencode_hle_tools` on Hermes: the same `web_tools` server, enforced egress and judge settings, with `hermes_agent` in the harness-free target of the reference image; needs the OpenSandbox provider (see Upstream web tools on Hermes) |
| `hle_diamond/codex_hle_tools` | 728 | `prompts/opencode.yaml` | `opencode_hle_tools` on Codex: the same `web_tools` server, enforced egress and judge settings, with `codex_agent` at Codex CLI 0.144.4 in the Codex target of the reference image; needs the OpenSandbox provider (see Upstream web tools on Codex) |
| `hle_diamond/openclaw_hle_tools` | 728 | `prompts/opencode.yaml` | `opencode_hle_tools` on OpenClaw: the same `web_tools` server, enforced egress and judge settings, with `openclaw_agent` in the harness-free target of the reference image; needs the OpenSandbox provider (see Upstream web tools on OpenClaw) |
| `hle_diamond/opencode2_hle_tools` | 728 | `prompts/opencode.yaml` | `opencode_hle_tools` on OpenCode 2: the same agent, `web_tools` server, enforced egress, judge settings and environment note, with OpenCode 2.3.2 in the OpenCode 2 target of the reference image; needs the OpenSandbox provider; selectable with `--benchmark`, not listed (see Upstream web tools on OpenCode 2) |
| `hle_diamond/opencode_legacy_agent`, `hle_diamond/opencode_search_legacy_agent`, `hle_diamond/pi_legacy_agent`, `hle_diamond/pi_search_legacy_agent`, `hle_diamond/opencode_reference_legacy_agent` | 728 | `prompts/opencode.yaml` | deprecated: the text presets above as they ran before agent sessions, on `opencode_sandboxed_agent` / `pi_sandboxed_agent` |

Three composable overrides live next to the presets and are not benchmarks (no dataset, not listed by
`gym list benchmarks`): [`judge_openai.yaml`](judge_openai.yaml) (dedicated judge, see Scoring),
[`judge_openai_no_reasoning.yaml`](judge_openai_no_reasoning.yaml) (removes the reasoning parameter from
that judge's request, see Scoring > Dedicated judge) and
[`sandbox_docker_local.yaml`](sandbox_docker_local.yaml) (sandboxed presets on a local Docker host,
see Quickstart).

**Why the default inverts `hle`'s convention.** `benchmarks/hle` defaults to the text subset and
exposes images as the `hle/vision` variant, because HLE's headline figures are text-only.
HLE-Diamond's published numbers are over all 1000 questions, images included, so here the full set is
the default and the text subset is the variant. A `hle_diamond/text` run covers 728/1000 questions
(347 reasoning, 381 knowledge) and is not comparable with the published table; report that coverage.

**Text and full sandboxed presets.** `opencode`, `opencode_search`, `opencode_hle_tools`, `pi` and
`pi_search` run the 728 text rows, as `benchmarks/hle`'s presets do, so with-tools numbers from them
cover 728/1000 questions. They run `opencode_agent` and `pi_agent` in agent sessions (Sandboxed agents
(with tools) > Agent sessions) with the shared settings of `benchmarks/hle`'s presets.
`pi_hle_tools`, `opencode2_hle_tools`, `hermes_hle_tools`, `codex_hle_tools` and `openclaw_hle_tools` run the
same 728 text rows in agent sessions of `pi_agent`, `opencode_agent`, `hermes_agent`, `codex_agent` and
`openclaw_agent`; none of the five has a full-set variant.
`opencode_hle_tools_full` runs `opencode_hle_tools` over all 1000 rows on the same agent session: the
`opencode_agent` session accepts the user turn's `input_image` parts, stages each decoded image into the
sandbox and attaches it with `opencode run --file`, so the image reaches the model call as an `image_url`
part (Sandboxed agents (with tools) > Image questions through OpenCode). `opencode_full` and
`opencode_search_full` run all 1000 the same way on the deprecated `opencode_sandboxed_agent`. The
deprecated Pi adapter accepts `input_text` parts only, so no Pi preset covers the image rows. Every preset
is selectable with `--benchmark hle_diamond/<preset>`. The sandboxed presets carry their own taskset (Catalog
entries and tasksets below), so `gym list benchmarks` lists them too: `opencode`, `opencode_search`,
`opencode_hle_tools` and `opencode_hle_tools_full` under the catalog entry whose config each is, the others
under `hle_diamond/<preset>`. The exception is `opencode2_hle_tools`, which extends `opencode_hle_tools` without
redeclaring the dataset: it runs that dataset, taskset included, and is not listed.

**Catalog entries and tasksets.** Rollout collection stamps a preset's taskset on every result, and results
under one taskset are compared as one measurement: the same rows, the same tools for the model, the same limits and
the same scoring method (the verifier and the judge prompt). The policy model, the harness with what it brings (its
system prompt, built-in tools and budget) and the judge model are run settings: the run's resolved config and
provenance file record them, and a comparison must also match the judge model (see Taskset in
[Key Terminology](../../fern/versions/latest/pages/about/concepts/key-terminology.mdx)). HLE-Diamond gives the model
no tools, so a preset whose harness lets the model run code in its sandbox (OpenCode or Pi) measures something else,
and so does one that adds search; each runs its own catalog entry, nested under the one it extends. Harnesses share
an entry although their built-in tools differ: OpenCode and Pi in each entry they run, and OpenCode 2, Hermes, Codex
and OpenClaw in `hle_diamond/text/with_tools`. A budget HLE-Diamond does not set, such as the sandboxed
presets' 14,400 s, goes with the harness and never splits a taskset on its own:

| Catalog entry (taskset) | Rows | Tools the model gets | Presets |
| --- | --- | --- | --- |
| `hle_diamond` | 1000 | none | `config.yaml` |
| `hle_diamond/text` | 728 | none | `text.yaml` |
| `hle_diamond/text/code_execution` | 728 | the harness's offline sandbox, where it can run code | `opencode` (the entry's config), `pi` |
| `hle_diamond/text/tavily_search` | 728 | the sandbox and Tavily search and page tools | `opencode_search` (the entry's config), `pi_search`, `opencode_reference` |
| `hle_diamond/text/with_tools` | 728 | the sandbox and upstream's `web_search` and `web_fetch` (`hle_web_tools`) | `opencode_hle_tools` (the entry's config), `opencode2_hle_tools`, `pi_hle_tools`, `hermes_hle_tools`, `codex_hle_tools`, `openclaw_hle_tools` |
| `hle_diamond/code_execution` | 1000 | the harness's offline sandbox, where it can run code | `opencode_full` |
| `hle_diamond/tavily_search` | 1000 | the sandbox and Tavily search and page tools | `opencode_search_full` |
| `hle_diamond/with_tools` | 1000 | the sandbox and upstream's `web_search` and `web_fetch` (`hle_web_tools`) | `opencode_hle_tools_full` |

Each deprecated `*_legacy_agent` preset takes the taskset of the session preset it copies: `opencode` and `pi`'s
copies run `hle_diamond/text/code_execution`, and the `opencode_search`, `pi_search` and `opencode_reference`
copies run `hle_diamond/text/tavily_search`. The deprecated relay presets `opencode_full` and `opencode_search_full`
are the configs of `hle_diamond/code_execution` and `hle_diamond/tavily_search`; neither entry has an agent-session
preset yet.

**Deprecated relay presets.** A preset named `*_legacy_agent` runs a deprecated sandboxed agent
(`opencode_sandboxed_agent` or `pi_sandboxed_agent`) behind the `legacy_agent` relay and goes away
with the relay. `opencode_legacy_agent`, `opencode_search_legacy_agent`, `pi_legacy_agent`,
`pi_search_legacy_agent` and `opencode_reference_legacy_agent` are the text presets as they ran
before agent sessions, kept under the agent names of the presets that replace them; the two harnesses
are configured differently, so do not compare their scores as one measurement (Agent sessions lists
what changed). `opencode_full` and `opencode_search_full` keep their names and run the same deprecated
`opencode_sandboxed_agent` behind the relay over the full set; the session preset over the full set is
`opencode_hle_tools_full`, and the two relay presets go away with the relay too.

Dropped at prepare time: `rationale`, `author_name`, `canary`, `image_preview`, `rationale_image`.
The `image` data URI appears only inside the materialized `input_image` block of the default set and
of the OpenCode full set (`prepare_opencode_legacy.py`).

## Prompting

The prompt files live in [`prompts/`](prompts/) and carry the HLE authors' `SYSTEM_PROMPT` from
`hle_eval/run_model_predictions.py` in
[`centerforaisafety/hle`](https://github.com/centerforaisafety/hle) (MIT; each file names the
commit) byte for byte:

```text
Your response should be in the following format:
Explanation: {your explanation for your answer choice}
Answer: {your chosen answer}
Confidence: {your confidence score between 0% and 100% for your answer}
```

This is a deliberate departure from `benchmarks/hle` and `benchmarks/hle_verified`, whose
`prompts/default.yaml` files (identical copies, one per benchmark) carry Gym's paraphrase
(`{your explanation for your final answer}`, `{your succinct, final answer}`). The sole purpose of
this benchmark is comparison with the published table, so the measured prompt has to be upstream's;
keeping the Gym paraphrase for consistency with the other HLE benchmarks loses to fidelity. Do not
"fix" the wording back to it.

- `prompts/default.yaml`: the verbatim text as the system message with the bare question as the user
  message, the placement upstream uses (upstream moves the instruction into the user role only for
  `o1` models; this benchmark always sends it as the system message). The braces are doubled in the
  file because `nemo_gym.data.prompt` fills `{placeholders}` with `str.format_map`; the rendered message
  carries the single braces, and `resources_servers/equivalence_llm_judge/tests/test_hle_diamond.py` asserts that the rendered
  string and the prepared rows equal the upstream text. The default set bakes it into
  `responses_create_params.input` at prepare time (`nemo_gym.data.vision_input.build_image_input`); the
  text variant applies the same file at rollout time.
- `prompts/opencode.yaml`: the same verbatim instruction folded after the question into the single
  user message the OpenCode and Pi adapters accept; the harnesses' native system prompts stay intact.
  The text presets apply it at rollout time; `prepare_opencode_legacy.py` bakes it into the full set for
  `opencode_hle_tools_full`, `opencode_full` and `opencode_search_full` (the default set's file cannot
  serve them: it carries the instruction as a system message, which the relay adapter does not forward
  and the session agent folds into OpenCode's instructions rather than the user turn). Two departures from
  upstream's placement are inherent to these harnesses and belong next to every with-tools number:
  the instruction arrives as user text rather than as the system message, and the harness's own
  system prompt (several thousand tokens for OpenCode) precedes it.
- Judge: `benchmarks/hle/prompts/judge.txt`, the HLE judge prompt adapted for the
  `equivalence_llm_judge` label parser, is reused unchanged. Upstream's `run_judge_results.py` parses
  a structured object (`extracted_final_answer, reasoning, correct: yes|no, confidence, strict`);
  Gym's file renames the fields to `Reasoning:` / `Judgement:` / `Confidence:` and the verdict is the
  `Judgement: yes|no` string found in free text. A judge reply that holds neither label, or that was cut
  off, gives no grade and masks the row (`failure_kind: judge_unparseable`); conflicting or repeated
  verdicts are counted by `judgement_parsing_issue_rate` (Scoring). The grading criteria are the same.

Image questions: upstream attaches the image as `image_url` with no `detail` setting (the provider
default); Gym's shared builder requests `detail: high`, which changes image tiling and token counts
on the 272 image rows for OpenAI-family models on the default set. Making `detail` configurable would
be a change to `nemo_gym.data.vision_input`, not to this benchmark. On `opencode_hle_tools_full`,
`opencode_full` and `opencode_search_full` the `detail` field never reaches the model: the session agent
(`nemo_gym.core.media.split_text_and_media` reads only the part's data URI) or the relay adapter writes
the decoded image into the sandbox and OpenCode builds its own chat-completions request, whose `image_url` part
carries only the URL, as upstream's does (Sandboxed agents (with tools) > Image questions through
OpenCode).

Upstream calls the chat-completions API directly (`client.chat.completions.create`); this benchmark
sends a Responses API request through the gateway, which translates it per provider (system-role
handling, the `reasoning` object, what the response echoes; see Reasoning effort for what survives).
Upstream sends no temperature and, by default, no output-token cap (`--max_completion_tokens`
defaults to `None`; the value used for the published table is not stated). When comparing with the
published table, send `++responses_create_params.reasoning.effort=high` and nothing else; on this
gateway a `temperature` is dropped by some models and rejected by others.

### Reasoning effort

The published no-tools table was collected at "reasoning high". What that means through this gateway
was probed per model (Responses API, `reasoning.effort` low against high on the same items):

1. GPT-6 Astra, GPT-6.1 Sol and Gemini 4 Argon honour `reasoning.effort`: reasoning tokens rise
   several-fold from low to high, and the GPT models echo the effort in the response. Label such a
   run "reasoning high".
2. Claude Opus 5.5, Claude Sonnet 5.5 and Claude Opus 5 show no measurable effect of the parameter
   through this gateway: adaptive thinking is always on and Anthropic's `output_config` is dropped by
   the gateway. Label such a run "effort not controllable via this gateway (adaptive default)" and
   never call a Claude run "reasoning high".
3. Every model is still run with the one request shape (`++responses_create_params.reasoning.effort=high`,
   no temperature, top-p or output cap), so runs differ only in what the gateway does with it. Apply
   the label by model family from the probe, not from token counts: `reasoning_tokens > 0` is not
   evidence that the effort was honoured (the Claude models report thousands of reasoning tokens at
   every setting), and only the GPT models echo the effort (`response.reasoning.effort`; Gemini and
   Claude echo `reasoning: null`). Record `response.usage.output_tokens_details.reasoning_tokens` on
   the pilot rows for the mean-output-token comparison only.

On the no-tools path the effort travels on Gym's Responses request. On the sandboxed path it does
not: `++responses_create_params.reasoning.effort` decorates only Gym's run request, while each
harness (OpenCode, Pi, Hermes, Codex, OpenClaw) builds its own model calls inside the sandbox (a
model-call capture of the stock preset showed no `reasoning_effort`, so the gateway default, medium,
applied). How each preset requests high effort:

- The agent-session presets (`opencode`, `opencode_search`, `opencode_hle_tools`,
  `opencode_hle_tools_full`, `opencode_reference`, `opencode2_hle_tools`, `pi`, `pi_search`,
  `pi_hle_tools`, `hermes_hle_tools`, `codex_hle_tools`, `openclaw_hle_tools`): through the model
  server, not the preset. No preset puts an effort on its harness's calls (the table below names each
  harness's own setting and what the presets do with it), and all five session agents refuse a
  request `reasoning` field with 422, so `++responses_create_params.reasoning.effort` must not be
  passed to them. Add the effort to every body the policy model server sends with its `extra_body`,
  for example
  `++policy_model.responses_api_models.vllm_model.extra_body.reasoning_effort=high` or
  `++policy_model.responses_api_models.litellm_model.extra_body.reasoning_effort=high` (the key follows
  `--model-type`). A value the harness sends itself would win over `extra_body`; none of the captured
  calls in the table below carried a `reasoning_effort`.
  The override covers every call through that model server, so compose `judge_openai.yaml` (as the
  documented commands do): with the default judge, which is the policy model, the judge calls would
  run at high effort too.
- `opencode_full.yaml` (inherited by `opencode_search_full.yaml`), on
  `opencode_sandboxed_agent`, and the text `*_legacy_agent` presets on the same agent:
  `opencode_config.provider.nemo_gym.models.dummy_model.options.reasoningEffort: high`, which
  OpenCode 1.17.11 maps to `reasoning_effort: high` in its chat-completions body (verified in a
  capture). Override per run with
  `++<agent>.responses_api_agents.opencode_sandboxed_agent.opencode_config.provider.nemo_gym.models.dummy_model.options.reasoningEffort=<level>`,
  where `<agent>` is the preset's agent instance: `hle_diamond_opencode_full_agent` on the full
  presets, `hle_diamond_opencode_reference_agent` on `opencode_reference_legacy_agent.yaml`, and
  `hle_diamond_opencode_agent` on `opencode_legacy_agent.yaml` and `opencode_search_legacy_agent.yaml`.
  Under any other name the override adds an agent block that nothing uses, and the effort stays
  `high`.
- `pi_legacy_agent.yaml` (inherited by `pi_search_legacy_agent.yaml`), on the deprecated
  `pi_sandboxed_agent`: `thinking: high`, which that agent passes as `--thinking high`. Pi's
  `openai-completions` path emits `reasoning_effort` only when its provider declares support, and the
  generated provider does not, so the level is not transmitted.

**What the saved captures confirm on the session presets.** The model-call capture records each
request as the harness sent it, before the model server adds `extra_body`, so a capture never shows
the effort the server added. Only a response that reports the effort can confirm it. Every run in the
table put `extra_body.reasoning_effort=high` on the policy model server (`litellm_model`, GPT-6
Astra), which its resolved configuration records. The counts are policy calls: each capture file also
holds the row's judge call, which is not counted.

| Harness | Its own effort setting, and what the presets do with it | Captured policy calls read | Request the harness sent | Effort that reached the model |
| --- | --- | --- | --- | --- |
| OpenCode 1 | `opencode_agent`'s `reasoning_effort`, left unset; a session's `opencode_config` takes no model options | 5,087 (the 728 text rows of the 2026-11-18 pilot of `opencode_hle_tools`) and 5 (long-reply row, 2026-12-01) | chat completions, no `reasoning_effort` or `reasoning` field | not shown: the responses report no effort |
| OpenCode 2 | none: an OpenCode 2 session refuses `reasoning_effort` | 8 (2-row run, 2026-11-26) and 7 (long-reply row, 2026-12-01) | chat completions, no `reasoning_effort` or `reasoning` field | not shown: the responses report no effort |
| Pi | `pi_agent`'s `thinking`, left unset; the generated provider declares no `reasoning_effort` support unless `provider_compat` turns it on, which no preset does | 9 (2-row run, 2026-11-26) and 5 (long-reply row, 2026-12-01) | chat completions, no `reasoning_effort` or `reasoning` field | not shown: the responses report no effort |
| Hermes | none: `hermes_agent` has no effort setting | 12 (2-row run, 2026-11-26) and 7 (long-reply row, 2026-12-01) | chat completions, no `reasoning_effort` or `reasoning` field | not shown: the responses report no effort |
| OpenClaw | `openclaw_agent`'s `thinking`, left at its default, `off` | 5 (1-row run, 2026-11-30) and 7 (long-reply row, 2026-12-01) | chat completions, no `reasoning_effort` or `reasoning` field | not shown: the responses report no effort |
| Codex | `codex_agent`'s `reasoning_effort`, left unset; a sandbox session refuses it unless `model_server_forwards_reasoning_effort` is set | 12 (2-row run, 2026-11-30) and 4 (long-reply row, 2026-12-01) | Responses API, `reasoning: null` | `high`: every response reports `reasoning.effort: high` |

So the captures confirm high effort for Codex only, and there it did not come from Codex, whose own
requests carried `reasoning: null`; the only effort setting of those runs was the model server's
`extra_body`. For the five chat-completions harnesses the captures neither confirm nor refute that
the effort reached the model. The one recorded look at the model server's outgoing bodies is the
2026-11-10 logging-proxy smoke on OpenCode and Pi sessions (Reading sandboxed results > Confirm
effort). That smoke predates `opencode2_hle_tools`, and no such check is recorded for Hermes or
OpenClaw; their requests take the same path through the model server. No run of this benchmark
with one of the harness-side settings in the table is recorded here.

## Dataset format

Every prepared row carries:

| Field | Meaning |
| --- | --- |
| `question` | question text, templated into the prompt |
| `expected_answer` | reference answer; read by the judge |
| `answer_type` | `exactMatch` or `multipleChoice`; carried for analysis, never read by the judge |
| `uuid` | upstream `id` |
| `partition` | `reasoning` or `knowledge`; read by the accuracy slices |
| `category`, `raw_subject` | upstream subject labels; carried for analysis, never read |
| `has_image` | whether the question has an image |
| `responses_create_params` | default and OpenCode full sets only: the materialized `input` messages; image rows carry an `input_image` block with `detail: high` (upstream sends no `detail`; see Prompting). The default set has a system and a user message, the OpenCode full set a single user message |

`prepare.py` loads the whole split, validates it (1000 rows, 500 + 500 partitions, 272 image rows,
1000 unique ids) and only then writes, so an incomplete download never leaves a file behind.
`--limit N` (positive integers only; rejected at parse time otherwise) is the one supported way to
prepare a subset, and it says loudly that the completeness check was skipped; the limit applies after
the text filter and the summary line says `limited to N`. `prepare_text.py` is a thin wrapper for
`prepare(text_only=True)`; its script form accepts `--limit N` and nothing else, and
`gym eval prepare --benchmark hle_diamond/text ++prepare_script_args.limit=N` reaches the same
function. `prepare_opencode_legacy.py` is the same wrapper for `prepare(prompt="opencode")`, which writes
all 1000 rows with `prompts/opencode.yaml` to `hle_diamond_benchmark_opencode_full.jsonl`.

## Scoring

`reward` is 1.0 when the judge answers `Judgement: yes` and 0.0 when it answers `Judgement: no`:
`equivalence_llm_judge` with the HLE labels, no swap check, no regex extraction and no per-record regex,
the same judge settings as `benchmarks/hle/config.yaml` except for the case rule below (see Prompting for
how the judge prompt differs from upstream's structured output). A judge reply that holds neither label,
or that was cut off, is no grade: the row is masked, not scored 0 (Judge replies without a grade, below).
An empty final answer scores 0 without a judge call (`failure_reason: empty_final_answer`). The judge
defaults to the policy model, as in
`benchmarks/hle`, so the model under test grades itself unless `judge_openai.yaml` is composed in;
self-judged numbers are not comparable with the published table (see Quickstart).

The verdict labels are matched case-insensitively: `judge_labels_case_insensitive: true` on the single
judge server instance every preset shares (`str.casefold` on the judge text and on the labels, with bold,
italic and code marks and the spacing around colons ignored, so `Judgement: **no**` reads as
`Judgement: no`; the recorded `verdict_label` is always the configured spelling). Upstream reads a structured
`correct: yes|no` field whose case cannot vary, whereas Gym finds the label in free text, and on the
gold sweep (Harness validation) o3-mini wrote `Judgement: Yes` on 1 of 1000 rows, which the byte-exact
default scored 0 as `no_verdict` (a reply without a verdict masks the row now, see below). The knob is off
by default; `hle` and `hle_verified` turn it on as well.
When it is on, labels that differ only in case or markup are rejected at config time.

Judge request: the presets' own judge call carries no `max_output_tokens` and no reasoning parameter
(`judge_responses_create_params: {input: []}`), so Gym sets no cap that could cut the verdict off. The
dedicated judge override adds `reasoning.effort` (medium by default) or, with
`judge_openai_no_reasoning.yaml`, no reasoning parameter (see Dedicated judge); without that override the
judge model runs at its default effort. Upstream caps the judge at `max_completion_tokens=4096`. The
divergence is deliberate: a long reasoning trace must not cut the verdict off, because a judge reply that
is cut off gives no grade (next paragraph). The six `*_hle_tools` presets
(`opencode_hle_tools`, `opencode2_hle_tools`, `pi_hle_tools`, `hermes_hle_tools`, `codex_hle_tools`,
`openclaw_hle_tools`) and the full-set `opencode_hle_tools_full`, which this README always names
separately, do cap the judge: it runs as upstream's,
`max_output_tokens: 4096` and a `question_extract_regex` that hands the judge the bare question rather than
the question plus the folded answer-format instruction; on the full set's image rows the judge joins the
text parts of the multimodal user turn before the regex applies (Sandboxed agents (with tools) > Upstream
web tools). The judge's reasoning tokens count against that cap. With the default judge at medium effort
no reply was cut in 1,250 capped calls on 2026-12-03 (1,000 gold rows, 100 wrong-reference rows and the 150
real-rollout judge prompts whose earlier replies were longest). The largest reply was 3,254 output tokens,
79 % of the cap, and reply length varies between calls on the same prompt, so a cut on a rare contested
answer is not excluded (Harness validation > Judge agreement on gold).

Judge replies without a grade: a judge reply that was cut off (`status: incomplete`, or
`incomplete_details` set) or that holds neither label is not scored 0. `/verify` answers HTTP 200 with the
row masked: `mask_sample: true`, `failure_kind: judge_unparseable`, failure class `judge_failed`, `reward`
0.0 as a placeholder, a `failure_reason` that quotes the end of the judge text, and no `judge_evaluations`.
A label written before the cut is not used, and the reply is not retried within the call (the judge call
retries only HTTP 408, 429 and 5xx, timeouts and lost connections). `gym eval aggregate` leaves a masked
row out of `mean/reward` and counts it under `coverage/masked_rollouts`, next to
`coverage/measured_rollouts`, the number of rows the mean is over. The row does not appear in
`judgement_parsing_issue_rate`, which reads `judge_evaluations`. One reply of this kind still scores 0
without masking: a stop at `max_output_tokens` with zero output tokens. Under `gym eval run` the collector
puts a row masked this way in the failures sidecar as `judge_failed` and judges it again from the saved
answer when the run ends; `gym eval reverify --judge-failed-only` does the same later
(`resources_servers/equivalence_llm_judge/README.md`). This is the behaviour since
[#6673](https://github.com/NVIDIA-NeMo/Gym/pull/6673) (commit `11c6f883d7`, 2026-12-02); every run
recorded in this README with judge o3-mini predates it and scored such a reply 0. The masked row and its
place in the aggregate were observed on 2026-12-03 on three rows judged with the cap lowered to 16 output
tokens (Harness validation > Judge agreement on gold). The sidecar routing and the re-judge at the end of
a run are read from the code, not run here: that check posted to `/verify` directly.

Headline metric: `mean/reward`, accuracy over every evaluated row that is not masked. Additional metrics:

- `slices/partition/reasoning/mean/reward` and `slices/partition/knowledge/mean/reward`: accuracy per
  partition, also promoted to `key_metrics`, with `question_count` and `rollout_count` next to each
  and `slices/partition/missing_label_rollouts` counting rows without a label (never assumed). They
  come from the judge server's `report_slice_fields: [partition]` knob, which is off by default
  everywhere else. The hook reads the label from the saved rollout row, so `LLMJudgeVerifyResponse`
  now echoes the request's extra row fields (`uuid`, `partition`, `category`, `raw_subject`,
  `has_image`); before this change the judge's `/verify` reply dropped them and every slice would
  have reported `missing_label_rollouts` only. Open PR
  [#4658](https://github.com/NVIDIA-NeMo/Gym/pull/4658) adds `category`, `raw_subject` and modality
  slices under `domains/...` for HLE; the two hooks are additive, the fields this benchmark carries
  are the ones that PR reads, and that PR needs the same echo to see them in a real run.
- `judgement_parsing_issue_rate` and its per-kind rates: the fraction of judged rollouts (rows that carry
  `judge_evaluations`) whose judge output had conflicting or repeated verdicts. A reply with no verdict
  and a cut reply mask the row instead, so they are not in this rate: count the rows masked as
  `judge_unparseable` next to it. Two exceptions still show here as `no_verdict` or
  `truncated_judge_output`: the zero-token stop above, and rollouts saved before #6673.
- Coverage: the upstream harness divides by all 1000 questions and counts a failed API call or a
  missing judge verdict as incorrect, whereas `mean/reward` is over the rows present in the rollouts
  file and not masked (a failed `/run` ends the run by default, or is dropped from the score with
  `++route_failures_to_sidecar=true`; a row masked as `judge_unparseable` is left out until it is judged
  again). `++count_missing_rollouts_as_zero=true` counts a rollout that left
  no row as wrong and reports the count as `coverage/imputed`; a failed rollout recorded in the failures
  sidecar stays out of `mean/reward` (`coverage/failed/<class>`) unless its class is named in
  `count_failure_classes_as_zero`. The upstream denominator is reached only when every row is scored:
  resume until `coverage/scored` equals 1000 (728 for the text configs), and otherwise report rows
  evaluated / 1000 next to every accuracy.

Upstream also reports a calibration error from the model's stated confidence; it is not computed here.

### Dedicated judge

`judge_openai.yaml` is a composable override, not a benchmark: it declares no dataset and does not
appear in `gym list benchmarks`. It defines `hle_diamond_judge_model`, an `openai_model` on the
policy gateway (`policy_base_url` / `policy_api_key` from `env.yaml`) serving
`HLE_DIAMOND_JUDGE_MODEL` at reasoning effort `HLE_DIAMOND_JUDGE_EFFORT` (defaults
`openai/openai/gpt-5.6-luna` and `medium`; the GPT route returns well-formed
reasoning items, so the judge needs none of the repair the policy server does, Quickstart > Model
server), and repoints the single
`hle_diamond_equivalence_llm_judge_resources_server` that every preset shares:

```bash
gym eval run --benchmark hle_diamond --split benchmark '+config_paths=[benchmarks/hle_diamond/judge_openai.yaml]' ...
```

The override merges `reasoning.effort` into the preset's judge request, so every judge call carries a
reasoning parameter and `HLE_DIAMOND_JUDGE_EFFORT` can only choose its level. For a judge model that
rejects a reasoning parameter, add `judge_openai_no_reasoning.yaml` (a second override, also not a
benchmark) to the same token. It removes the `reasoning` block with Gym's `_delete_key` directive, the
judge request keeps only the preset's own keys (`input`, and `max_output_tokens` where the preset sets
it), and `HLE_DIAMOND_JUDGE_EFFORT` is not read:

```bash
export HLE_DIAMOND_JUDGE_MODEL=<gateway model id>
gym eval run --benchmark hle_diamond --split benchmark \
    '+config_paths=[benchmarks/hle_diamond/judge_openai.yaml,benchmarks/hle_diamond/judge_openai_no_reasoning.yaml]' ...
```

Under `gym env start` (Running the full set) pass it as one more `--config` next to `judge_openai.yaml`;
the directive is applied after every file is merged, so its position in the list does not matter. Hydra's
own key deletion (`~<key>` on the command line) cannot do this: Hydra applies it before Gym loads
`config_paths`, finds no such key and stops with "Could not delete from config". This mode is checked on
the resolved config only (`resources_servers/equivalence_llm_judge/tests/test_hle_diamond.py`); no judge
call has been made with it.

Judge identity is a documented divergence, next to the `judge.txt` format adaptation and the uncapped
judge call: upstream pins the judge to the snapshot `o3-mini-2025-01-31`, which this gateway no longer
serves. Until 2026-11-27 the default was the alias `azure/openai/o3-mini`; from 2026-11-28 that alias and
`us/azure/openai/o3-mini` answer HTTP 410 ("The model associated with the deployment is deprecated and no
longer available for use"). The default is now GPT-5.6 Luna at medium effort, the answer matcher
Artificial Analysis uses for HLE-Diamond with the unchanged official judge prompt
([Intelligence Index v5.0.2 methodology](https://artificialanalysis.ai/methodology/intelligence-benchmarking),
read 2026-11-30; their runs are without tools, so only the judge is shared with theirs). Every run
recorded in this README with judge o3-mini predates the change, and its numbers are o3-mini's verdicts.
The two judges have been compared on the same rows. On 2026-10-27, 6,799 stored judge prompts from real
rollouts (4,643 HLE-Diamond, 2,156 HLE) were replayed to GPT-5.6 Luna at medium effort, and its verdict
matched the recorded o3-mini verdict on 6,678 of them (98.2 %); 50 rows went from no to yes and 71 from
yes to no, and the direction differs by setting: GPT-5.6 Luna was the more lenient judge on the 1,714
with-tools rows (29 and 13) and the stricter one on the other 5,085 (21 and 58; Harness validation > Judge
agreement on gold). (An earlier count of 6,871 judge calls for that replay included 72 rows that had no stored
judge evaluation and were not judged.) That replay used the `azure/openai/gpt-5.6-luna` route; the default
is the `openai/openai/gpt-5.6-luna` route, on which the gold sweep and one negative control were rerun on
2026-12-03 and scored 1000/1000 and 0/100 (Harness validation > Judge agreement on gold). The verdicts
differ on 121 of 6,799 rows (1.8 %), so numbers from the two judges are not interchangeable: label every
number with its judge. `openai/openai/gpt-5.6-luna` is a gateway alias
whose served snapshot is not pinned and cannot be read from `judge_evaluations[*].response.model` (the
gateway echoes the requested id). Record the alias, the effort and the run date next to every number.

Composition order is load-bearing. The presets set `judge_model_server` directly and a later entry in
`config_paths` overrides an earlier one (`GlobalConfigDictParser.load_extra_config_paths`), so the
override has to merge after the preset. The raw Hydra token above does: the CLI appends raw tokens
after every translated flag (`--benchmark`, `--model-type`), wherever the token stands on the command
line. `--config <file>` does not: in this Gym version the CLI translates `--config` before
`--benchmark`, so a `--config` override merges first and silently loses every key the preset sets
(`judge_model_server`; for the search presets also `network_access` and the environment note). A key no
preset sets survives that order: passed with `--config`, `judge_openai.yaml` loses the judge model and
keeps its `reasoning` block, so the policy model grades itself and each of its judge requests also carries
`reasoning.effort` (read from the resolved config, not seen in a run). Never
pass `judge_openai.yaml` or `sandbox_docker_local.yaml` with `--config`;
`resources_servers/equivalence_llm_judge/tests/test_hle_diamond.py` composes the commands in this README through the CLI's own flag
translation to keep that true.

## Harness validation

Model-free checks that have been run (commands below, from the repository root):

- `resources_servers/equivalence_llm_judge/tests/test_hle_diamond.py`: preparation against an in-memory arrow fixture (field set,
  the `input_image` block, the text filter, fail-closed on a wrong row count / partition split /
  image count / duplicated id, `--limit` truncation after the text filter and above the corpus size,
  the `prepare_text.py` script form, no download on invalid arguments); the shipped prompt files
  rendering exactly the upstream `SYSTEM_PROMPT` and `prepare.py` baking exactly it; config
  discovery and composition, the judge prompt path, manifests, the reasoning-effort knobs of the
  relay presets and the absence of one on the session presets, `sandbox_docker_local.yaml` resolving to
  exactly the Docker provider with inherited networking while the unused harness's block stays inert;
  the run commands of this README
  parsed from the file and composed through the CLI's own flag translation (the judge and Docker
  overrides merge after the preset and win, the `--config` form merges first and loses, every
  documented command carries `--split benchmark`); the partition slices through
  `compute_aggregate_metrics`; and the production row shape (`/verify` reply through
  `SimpleAgentVerifyResponse` into the slices). Mutation-checked: changing one word of the prompt,
  lowering either effort knob to `medium`, breaking the count check, the limit truncation, the
  response field echo or the slice hook, switching a README command to `--config` or dropping its
  `--split benchmark` each makes tests fail. The `gym env start` / `--no-serve` pair of Running the
  full set is composed through the same CLI translation: the three `--config` files land in
  command-line order so the judge override wins, and the collection command carries the
  sidecar routing, `reasoning.effort=high`, one repeat and no sampling flag.
- `resources_servers/equivalence_llm_judge/tests/test_app.py`, the case rule: `Judgement: Yes` is read
  as the equal verdict with `judge_labels_case_insensitive` and as no verdict (`no_verdict`) without; in
  the same file, a reply with no verdict and a cut reply, even with a label before the cut, mask the row
  as `judge_unparseable`, and a zero-token stop at the output limit scores 0; a text holding both
  `Judgement: yes` and `JUDGEMENT: No` still follows the last-verdict rule with `conflicting_verdicts`;
  matches return the configured labels; legacy rollouts are re-parsed with the same setting; labels
  differing only in case are rejected when the knob is on. Mutation-checked: removing the folding,
  either call-site pass-through, the validator or the knob in `config.yaml` each fails a test.
- `tests/unit_tests/test_hle_diamond_search_exclusions.py`: the generator's normalisation, dedup and
  audit trail; the rendered and the committed list loading through the real Tavily parser and
  blocking load-bearing hosts; the committed list being at least as strict as `benchmarks/hle`'s;
  and the upstream pin being a full 40-character revision (the `--download` URL depends on it).
- Real preparation printed `Wrote 1000 problems ... (272 with an image)` and
  `Wrote 728 problems ... (skipped 272 image questions)`; the written rows were re-counted
  (500 / 500 partitions, 272 `input_image` blocks, 1000 and 728 unique ids, no dropped field leaked)
  and every one of the 1000 materialized system messages equals the upstream text byte for byte.
- Both manifests validate against the prepared files:

  ```bash
  gym env validate --manifest benchmarks/hle_diamond/manifest.yaml        # hle_diamond: 1000 rows (benchmark)
  gym env validate --manifest benchmarks/hle_diamond/text/manifest.yaml   # hle_diamond_text: 728 rows (benchmark)
  ```

### Gold-as-prediction sweep and negative controls (model-free)

Run on 2026-10-16 over the real HTTP `/verify` path (`gym env start` with `config.yaml`, then a
`--no-serve` collection and `gym eval aggregate`), with every row's `expected_answer` fed back as the
model's `Answer:` line. No policy model is involved: these are properties of the harness. The judge
was an oracle stub (a local `/v1/responses` server that grades the filled HLE judge prompt by
normalised exact match of the final `Answer:` line against `[correct_answer]`), so only Gym's plumbing
is measured:

| Input fed back as the answer | Rows scored 1.0 |
| --- | --- |
| the reference answer | 1000/1000 (reasoning 500/500, knowledge 500/500; exactMatch 796/796, multipleChoice 204/204) |
| empty final answer | 0/1000 (`failure_reason: empty_final_answer`, no judge call) |
| `Answer: None` | 0/1000 |
| a wrong answer (`<gold>_wrong` on exactMatch rows, another letter on multiple-choice rows) | 0/1000 |
| the reference followed by a contradicting second `Answer:` line | 0/1000 |

The last two rows show plumbing only: the oracle grades the last `Answer:` line, so the 0/1000 on
the double-answer control proves that both lines reach the judge intact and the verdict flows back,
not how a real judge treats a contradicting second answer (not measured with o3-mini); and the
oracle's "wrong answer" is the same `_wrong` decoration whose weakness against a real judge is
stated under Judge agreement on gold.

On the gold file `slices/partition/reasoning/mean/reward` and `slices/partition/knowledge/mean/reward`
were 1.0 and 1.0 with `question_count` 500 each; a mixed file (gold on the reasoning rows, wrong on
the knowledge rows) gave `mean/reward` 0.5 with slices 1.0 / 0.0; `uuid` and `partition` were echoed
on every saved row.

### Judge agreement on gold (a judge property, not a model score)

The same gold sweep through the dedicated judge (`judge_openai.yaml`), once with each default judge. The
judge prompts are byte-identical between the two dates on 1000/1000 rows.

| | `azure/openai/o3-mini` (default until 2026-11-27) | `openai/openai/gpt-5.6-luna`, `reasoning.effort: medium` (default now) |
| --- | --- | --- |
| Run | 2026-10-16, default effort, no output cap | 2026-12-03, Gym `0d3904dc1d`, two runs: one with no output cap, one with the judge as the `*_hle_tools` presets send it (`max_output_tokens: 4096` and their `question_extract_regex`) |
| Rows scored 1.0 | 997/1000 (reasoning 497/500, knowledge 500/500) | 1000/1000 in both runs (reasoning 500/500, knowledge 500/500; exactMatch 796/796, multipleChoice 204/204) |
| `judgement_parsing_issue_rate` | 0.001 (one `no_verdict`) | 0.0 in both runs |
| Replies cut off or left incomplete | 0 | 0 in both runs; no row masked |
| Judge output tokens, reasoning included | mean 180, median 183, p95 314, max 684 | no cap: mean 57, median 45, p95 101, max 592; capped: mean 56, median 45, p95 96, max 415 |
| Of which reasoning tokens | mean 116, median 128, max 576 | no cap: mean 10, median 0, max 413, in 343 of 1000 replies; capped: mean 10, median 0, max 347, in 339 of 1000 |
| Mean latency per request | 3.1 s | 2.7 s and 2.6 s |
| Wall time at concurrency 32 | 100 s | 88 s and 84 s |

The 2026-12-03 runs posted each row to the real HTTP `/verify` path of servers started with `gym env start`
and then ran `gym eval aggregate`; the collector was not used. Every judge request carried
`reasoning: {effort: medium}` and every reply echoed the model `openai/openai/gpt-5.6-luna`. The capped
run did not compose a `*_hle_tools` preset, which would have started its agent and tool server: the judge
block of `opencode_hle_tools.yaml` was passed as an override between `config.yaml` and `judge_openai.yaml`,
over the rows of `hle_diamond_benchmark_opencode_full.jsonl` so that the regex was exercised. Its judge
prompts are byte-identical to the uncapped run's on 1000/1000 rows, so the two runs are two passes over
the same prompts, without and with the cap. One pass each; the judge is not deterministic.

The three rows o3-mini missed, and what GPT-5.6 Luna did with them:

1. `675f556ede1b5c57f5efbf6a`: o3-mini wrote `Judgement: Yes`; the byte-exact label match returned
   `no_verdict` and reward 0 (the row would be masked now). A verifier-side false negative, since removed
   by `judge_labels_case_insensitive` (Scoring). GPT-5.6 Luna wrote `Judgement: yes` or `Judgement: no` in
   lower case in all 2,100 replies of the two gold runs and the control below.
2. `671360871b12bd5183fec91a`: o3-mini dropped a parenthesis while extracting a lambda-calculus
   answer and judged its own extraction wrong. A judge-model error. GPT-5.6 Luna extracted the answer
   whole and scored it 1.0 in both runs.
3. `67c0f062afa64ff0bf4ecf55`: rubric-style reference ("Any five 5-letter words that are headwords
   ...") that even the reference text fed back verbatim failed with o3-mini. A dataset property (Known
   limitations). GPT-5.6 Luna scored it 1.0 in both runs, with its longest reply of each run (592 and 415
   output tokens).

Every row o3-mini scored 1.0 was also scored 1.0 by GPT-5.6 Luna in both runs.

Negative controls on a stratified 100-row sample (80 exactMatch, 20 multipleChoice). Only the second has
been rerun with GPT-5.6 Luna; the other three have not, and their numbers are o3-mini's.

- `Answer: None` (o3-mini): 2/100 scored 1.0, both multiple-choice items whose correct option begins with
  "None" / "none" (Known limitations); the control is confounded on such items and clean on the
  rest.
- another sampled row's reference of the same answer type (rows grouped by `answer_type`, the donor
  being the next row by `uuid` whose reference differs from the row's own). This is the judge's
  false-positive rate on genuinely wrong answers for this sample.
  - o3-mini, 2026-10-16: 0/100 scored 1.0 (exactMatch 0/80, multipleChoice 0/20; reasoning 0/50,
    knowledge 0/50), 100 judge calls with `judge_labels_case_insensitive` on, 0 parsing issues, mean judge
    output 241 tokens, 22 s wall at concurrency 16.
  - GPT-5.6 Luna at medium effort, 2026-12-03, the same rows and donors with byte-identical judge prompts
    on 100/100 rows, the judge capped at 4096 output tokens: 0/100 scored 1.0 (exactMatch 0/80,
    multipleChoice 0/20; reasoning 0/50, knowledge 0/50), 0 parsing issues, no reply cut off, no row
    masked, mean judge output 91 tokens (median 86.5, p95 143, max 260), 23 s wall at concurrency 16.
- the reference with a `_wrong` suffix (o3-mini): 14/100 scored 1.0, all on exactMatch rows (14/80);
  o3-mini treats the suffix as an annotation of the right answer. A weak control, kept because 14/80 bounds
  the judge's leniency towards decorated right answers from above; it is not a wrong-answer rate.
- a different option letter on the multiple-choice rows (o3-mini): 0/20 scored 1.0.

Reply length against the 4096-token cap of the `*_hle_tools` presets, on real model answers. Gold replies
are too short to test the cap (the longest was 592 output tokens), and reasoning tokens count against it.

- 6,799 stored judge prompts from real rollouts (4,643 HLE-Diamond, 2,156 HLE), replayed on 2026-10-27 to
  `azure/openai/gpt-5.6-luna` at medium effort with no cap: judge output median 84 tokens, p95 223, p99 458,
  max 2,243. No reply exceeded 4096 tokens, 2 exceeded 2048 and 9 exceeded 1024; the visible text never
  exceeded 324 tokens, so the long replies are long in reasoning. All 6,799 replies completed with a
  parsed verdict, which agreed with the recorded o3-mini verdict on 6,678 rows (98.2 %); 50 rows went from
  no to yes and 71 from yes to no. The pooled counts hide a split by setting. On the 1,714 with-tools rows
  (three runs) GPT-5.6 Luna was the more lenient judge: 29 rows went from no to yes and 13 from yes to no,
  agreement 1,672 of 1,714 (97.5 %), a net 16 rows (0.9 points) more scored correct than by o3-mini. On
  the other 5,085 rows it was the stricter one: 21 rows went from no to yes and 58 from yes to no, agreement
  5,006 of 5,085 (98.4 %), a net 37 rows (0.7 points) fewer; of these, the 2,929 no-tools HLE-Diamond rows
  gave 12 and 26 and the 2,156 HLE rows 9 and 32. Those with-tools rows come from the with-tools runs of
  2026-10-17, 2026-10-19 and 2026-10-26, whose judge request held the question with the answer-format
  instruction folded after it and had no output cap, where the `*_hle_tools` presets send the bare question
  under the 4096-token cap. The size of the shift on those presets is therefore not measured. The
  with-tools pilot's 827/1000 (Sandboxed agents (with tools) > Upstream web tools) is o3-mini's number, so
  a rerun under the default judge can differ from it through the judge alone. This replay used the
  `azure/` route, not the default `openai/openai/` route; both are gateway aliases and neither reports its
  snapshot.
- The 150 HLE-Diamond rows with the longest judge replies in that replay (259 output tokens or more),
  judged again on 2026-12-03 from the stored model answers by the default `openai/openai/gpt-5.6-luna`
  with the cap: no reply cut off, no row masked, 0 parsing issues; median 315 tokens, p95 1,136, max 3,254
  (3,106 of them reasoning), 9 replies above 1024 and one above 2048. Reply length is not stable between
  calls: the row that took 3,254 tokens took 1,542 on 2026-10-27 with a byte-identical prompt, and another
  went from 303 to 1,490. These rows were selected for long replies, so they are the contested ones and not
  a sample of the benchmark: on the 96 whose prompt was byte-identical (the no-tools rows; the 54
  with-tools rows were judged on the bare question this time), the verdict matched the judge's own
  2026-10-27 verdict on 84 and o3-mini's on 76.

No judge reply was cut off in the 1,250 capped calls above (1,000 gold, 100 control, 150 real-rollout
prompts). The largest reply is 79 % of the cap, so a cut on a rare contested answer is not excluded; its
measured rate is 0 in 1,250.

What a cut reply does was observed on three gold rows judged with the cap lowered to 16 output tokens,
which is not a preset setting. Each came back from `/verify` with HTTP 200 and masked: `mask_sample: true`,
`failure_kind: judge_unparseable`, failure class `judge_failed`, placeholder `reward` 0.0, no
`judge_evaluations`, and a `failure_reason` such as "equivalence judge reply was cut off
(max_output_tokens), parsing issues ['truncated_judge_output', 'no_verdict']" followed by the end of the
judge text. `gym eval aggregate` over those three rows and five scored gold rows gave `mean/reward` 1.0
over the five measured rows (0.625 if the masked rows counted as 0), `coverage/measured_rollouts` 5,
`coverage/masked_rollouts` 3 and `judgement_parsing_issue_rate` 0.0. A cut reply therefore lowers the
number of measured rows, not `mean/reward`, and does not show in the parsing-issue rate (Scoring). Not
run: the collector's routing of such a row to the failures sidecar, and
`gym eval reverify --judge-failed-only`.

## Known limitations

- `67c0f062afa64ff0bf4ecf55` carries a rubric-style reference ("Any five 5-letter words that are
  headwords ..."): the judge prompt asks whether the extracted answer matches `[correct_answer]`, so
  even the reference fed back verbatim scored 0 with o3-mini (2026-10-16), which could reach at most
  999/1000 on gold. GPT-5.6 Luna, the default judge now, scored the row 1.0 in both gold runs of
  2026-12-03 (Judge agreement on gold); two passes do not show that it accepts the row every time. The row
  is kept because upstream keeps it.
- The `*_hle_tools` presets and `opencode_hle_tools_full` cap the judge at 4096 output tokens, reasoning
  included, as upstream does. No
  reply was cut in 1,250 capped calls with the default judge, but the largest took 3,254 tokens and reply
  length varies between calls on the same prompt (Judge agreement on gold). A cut reply masks the row
  (Scoring), so it lowers the number of measured rows and not `mean/reward`, where upstream counts the
  unjudged row as wrong until its judge is rerun: check `coverage/masked_rollouts` and the failures sidecar
  for `judge_unparseable` rows before comparing with upstream's denominator.
- The gold sweep and the negative controls measure the judge on reference answers and on decorated or
  swapped references, not on model answers. With GPT-5.6 Luna only the gold sweep and the wrong-reference
  control have been run on the default route; the `Answer: None`, `_wrong` suffix and option-letter
  controls are o3-mini's, and the 6,799-row comparison with o3-mini on real rollouts used the `azure/`
  route (Judge agreement on gold).
- At least 11 of the 204 multiple-choice rows have a correct option that begins with "None",
  matched case-insensitively (read from the prepared rows: the option line of the reference letter
  starts with "None" on ten rows and with "none" on `66ebefa090db075818df99a9`; the judge treats
  both alike; 9 reasoning, 2 knowledge: `6736c2e82db9d8cc7cd8e607`, `69a738a50a19a2f7b803ca97`,
  `66fb75ded83ed7a299fdd136`, `67c133211c3841e3c6b8d938`, `66fde2de0b21f205c121aca7`,
  `672422631fac8550679c4bd6`, `66e8e1056c0b8ace336996ea`, `67253c33ad98e94b47ea3477`,
  `66ebefa090db075818df99a9`, `670d122102e9032e4a224628`, `67cbde9e89f4b433f1de1ada`). A model
  answering "None" on them is right, so an `Answer: None` control over the whole set has a floor of
  about 11/1000, and the two false positives of the 100-row control (o3-mini; not rerun with GPT-5.6
  Luna) were two of these rows. The
  carried `answer_type` and `uuid` let you separate them.
- On the relay presets (`*_legacy_agent`, `opencode_full`, `opencode_search_full`), which go
  through the `legacy_agent` relay, the aggregate carries
  neither the partition slices nor `judgement_parsing_issue_rate`: the sandboxed adapter's inherited
  `aggregate_metrics` never calls the judge resources server's `compute_metrics`. The rollouts carry
  `partition` and `judge_evaluations`, so compute both post hoc (Reading sandboxed results). The
  agent-session presets aggregate through the Environment Server, which forwards to the judge
  resources server.
- Output budget on the OpenCode session presets: 32,768 tokens per model call within a 229,376-token
  context (the shared profile, as in `benchmarks/hle`). OpenCode asks for its output cap on every
  call, so the sandboxed presets' `remaining_context` policy, which left the cap to the model server,
  has no equivalent in `opencode_agent`, and asking for the whole 262,144-token window makes vLLM
  refuse the call. The Pi session presets keep `remaining_context`.
- Step cap and compaction on the OpenCode session presets: the shared profile leaves unset two
  settings of the sandboxed benchmark profile, the build agent's 400-step cap and
  `compaction.auto: false`, so compaction, the step limit and session titles follow OpenCode's
  defaults, and the run budget (`timeout`, 14,400 s) bounds the episode. `opencode_agent` accepts
  both in a session's `opencode_config`, so a run can restore them with
  `++hle_diamond_opencode_agent.responses_api_agents.opencode_agent.opencode_config.compaction.auto=false`
  and
  `++hle_diamond_opencode_agent.responses_api_agents.opencode_agent.opencode_config.agent.build.steps=400`
  (`hle_diamond_opencode_reference_agent` on `opencode_reference`, `opencode_hle_tools` and
  `opencode_hle_tools_full`). Either can move scores. The profile keeps these presets and
  `benchmarks/hle`'s alike, so a change there belongs in the profile.
- Failed runs: a session run that stops at its output, context or time limit is graded on what it
  produced, as in `benchmarks/hle`. A harness crash (a nonzero exit, no result) is retried and then
  reported as a failed rollout, so it leaves the denominator; the relay presets'
  `execution_failure_reward_zero` scored it 0. The crash leaves the agent route as an error (HTTP
  502 from OpenCode, an exception from Pi), so the Environment Server handles it as a dependency
  failure before `agent_outcome_policy` runs, and no `by_failure_kind` setting makes it gradable. A
  failed response that carries an agent outcome does reach the policy. Report the failed-rollout
  count next to every score.
- The OpenCode session presets start without network access to npm. With any plugin configured
  (the adapter always loads its own), OpenCode 1.17.11 installs `@opencode-ai/plugin` into each
  session's fresh config directory at every start unless the bundle is staged
  (`sandbox_plugin_dependencies_path`, opencode_agent README, Owner extensions); offline, the start
  stalls about 70 s before that install fails. Neither science image ships the bundle yet, so expect
  that delay on every row of `opencode`, `opencode_search`, `opencode_hle_tools`, `opencode_hle_tools_full`
  and `opencode_reference`.
- OpenCode's permissions on the session presets are opencode_agent's `permissions/default.yaml`:
  everything is allowed except listed bash commands (process killing, `rm -rf` of system paths, raw
  disk writes, git network commands and others). The sandboxed presets allowed every command and
  denied only web fetch, web search and subagents.
- Web fetch and subagents in the OpenCode session presets: the shared profile denies `task` under
  `permission`, and opencode_agent's `permissions/default.yaml` denies `webfetch`, `websearch` and
  `skill`, all after its `"*": allow`. A two-row probe on a public image with open egress (2026-11-10)
  told the model to fetch `https://example.com` with `webfetch` and to run a `task` subagent: every
  OpenCode request offered only `bash`, `edit`, `glob`, `grep`, `read`, `todowrite` and `write`, and the
  one `task` call the model made anyway came back as "Model tried to call unavailable tool 'task'".
  Before opencode_agent.yaml's `tools` map was removed, the same probe fetched the page and ran the
  subagent.
- `skill` and `question` on `opencode2_hle_tools`: `opencode_agent` gives OpenCode 2.3.2 the same permission
  rules as OpenCode 1 and appends `execute: deny`, yet every captured policy call of that preset (8 in the
  2-row run of 2026-11-26, 7 in the long-reply row of 2026-12-01) offered `skill` and `question` next to
  `edit`, `glob`, `grep`, `read`, `shell`, `write` and the two `web_tools_*` tools; `webfetch`, `websearch`
  and `subagent` were not offered. No captured call used `skill` or `question`, and no message listed a
  skill. Read from OpenCode's source at tag `v2.3.2`, not run: OpenCode withholds a tool only when the last
  rule naming it denies every resource, and its browser plugin appends a rule for its own `browser` skill
  after the configured ones, so `skill: deny` no longer hides the tool; a `skill` call is still checked
  against all rules, under which `skill: deny` refuses every skill. What a `skill` or `question` call returns
  in a run has not been observed.
- The `*_hle_tools` presets on Pi, OpenCode 2, Hermes, Codex and OpenClaw have run one or two rows each
  (their sections and OpenSandbox cell runs): no score, no image row, and none at the committed 14,400 s
  run budget. What the model is sent for a long `web_fetch` reply differs by harness, and Codex cut every
  web tool reply of its 2026-11-30 and 2026-12-01 local runs, `web_search` results included, to about
  12,000 characters (Long `web_fetch` replies). `codex_hle_tools` runs Codex CLI 0.144.4 where upstream
  ran 0.155.1 (harness mapping).
- A session's sandbox is created at seed, before the agent's own concurrency limit (`concurrency:
  512`) applies. `pi_agent` waits for a slot only when the activation starts, outside the run
  budget, while the sandbox idles and its TTL runs, so a long wait can use up the 1,800 s of TTL
  headroom and lose the sandbox before the deadline. `opencode_agent` does the same: a first
  activation's budget starts once it holds a slot. The sandboxed Pi agent took the slot before
  creating the sandbox. Keep `--concurrency` at or below 512 on these presets so that no session
  queues.
- The search presets' leakage policy binds only the Tavily tools: under the Docker provider (open
  egress) the agent can search and fetch from bash around it, and Tavily pre-filters at most 150 of
  the 221 excluded domains, the rest being enforced locally (Sandboxed agents (with tools), Search
  exclusions). A reproduction-grade with-tools run needs the OpenSandbox provider with
  `network_access: model_and_tools`; `opencode_reference.yaml` requests exactly that and refuses the
  Docker override unless the run is acknowledged as egress-unrestricted (Reference preset). The only
  OpenSandbox runs so far are single rows of the six `*_hle_tools` presets (OpenSandbox cell runs); none of
  `opencode_hle_tools_full` or `opencode_reference.yaml` and no full set.
- Gateway timeout: the LiteLLM gateway used for the pilot enforces a 360 s per-attempt limit
  (HTTP 408, `litellm.Timeout ... Timeout passed=360.0`) and the model server (`litellm_model`
  inherits `openai_model`'s retry layer) retries a 408 with a fresh generation, so an answer that
  needs more than six minutes is lost rather than slow (Running the full set says how to report the
  loss). Not fixable from Gym configuration; ownership of the limit sits with the gateway operators.
- `litellm_model` refuses to start unless the proxy's `/health/readiness/details` reports
  `litellm_version >= 1.83.0` (the guard added after the March 2026 LiteLLM supply-chain incident;
  `_check_proxy_version` in its `app.py`). A key scoped to the model routes gets HTTP 403 on that
  route, so the server fails before the first request (`Could not verify LiteLLM proxy version at
  <base>/health/readiness/details`). The runs recorded here did not meet the guard because they ran
  `openai_model` with an equivalent normaliser (Quickstart > Model server). A follow-up change
  (branch `rshahbazyan/litellm-model-version-header-fallback`) reads it from the
  `x-litellm-version` header of a one-token chat-completion probe when the health route answers 403
  (the `/v1/models` route carries no such header on real deployments), keeping the minimum-version
  check; until it lands, a scoped key needs the gateway operators to open the health route to it. `openai_model` is not a workaround for the Claude and Gemini routes:
  it does not repair their reasoning items, so every such rollout fails validation.

## Quickstart

Commands that were run from the repository root with `hf_token`, `policy_base_url`,
`policy_api_key` and `policy_model_name` in `env.yaml`:

```bash
gym eval prepare --benchmark hle_diamond        # Wrote 1000 problems to benchmarks/hle_diamond/data/hle_diamond_benchmark.jsonl (272 with an image)
gym eval prepare --benchmark hle_diamond/text   # Wrote 728 problems to benchmarks/hle_diamond/data/hle_diamond_benchmark_text.jsonl (skipped 272 image questions)
gym eval prepare --benchmark hle_diamond/opencode_full  # Wrote 1000 problems to benchmarks/hle_diamond/data/hle_diamond_benchmark_opencode_full.jsonl (272 with an image)
gym list benchmarks | grep hle_diamond          # the eight catalog entries (hle_diamond, hle_diamond/text, hle_diamond/text/code_execution, hle_diamond/text/tavily_search, hle_diamond/text/with_tools, hle_diamond/code_execution, hle_diamond/tavily_search, hle_diamond/with_tools), hle_diamond/pi, hle_diamond/pi_search, hle_diamond/opencode_reference, hle_diamond/pi_hle_tools, hle_diamond/hermes_hle_tools, hle_diamond/codex_hle_tools, hle_diamond/openclaw_hle_tools, and the five *_legacy_agent presets
```

Those 20 names are the whole list (rerun 2026-12-16). `opencode2_hle_tools` is selectable with `--benchmark` and
not listed (Scope).

`gym eval prepare --benchmark hle_diamond/opencode_hle_tools_full` prepares the same
`hle_diamond_benchmark_opencode_full.jsonl` (same `prepare_script`); the 2026-11-18 pilot below ran the
same composition through a dataset override before this file existed (Upstream web tools > Acknowledged Docker
pilot, 2026-11-18).

`cais/hle-diamond` is gated: request access on the dataset page and put the token in `env.yaml` as
`hf_token`. When that key is absent, `prepare.py` passes `token=None` and `datasets` falls back to the
cached `huggingface-cli login` / `HF_TOKEN` credentials (verified: the gated parquet resolves with
`token=None` and fails with `401` for `token=False`).

**Model server.** The commands below pass `--model-type litellm_model`, the server for LiteLLM-proxy
gateways such as the one these runs went through: the Claude and Gemini routes return reasoning
items whose `summary` is null or absent and whose parts are `output_text`, which `NeMoGymResponse`
rejects, and `litellm_model` repairs exactly that shape before validation (`_normalize_to_response`
in `responses_api_models/litellm_model/app.py` sets a missing or null `summary` to `[]` and renames
`output_text` parts of reasoning items to `reasoning_text`; it extends `openai_model`, so the retry
layer and the server knobs are shared, and its config file wires `openai_base_url`, `openai_api_key`
and `openai_model` from the same `policy_*` keys of `env.yaml`). Use `--model-type openai_model` for a native
OpenAI-compatible server (OpenAI itself, a vLLM Responses endpoint), which emits well-formed items
and needs no repair; it has none. `litellm_model` also checks the proxy's version at start through
`/health/readiness/details` (Known limitations). The runs recorded in this README were made with
`openai_model` plus a normaliser equivalent to `litellm_model`'s repair, which an earlier revision
of this branch carried as `normalize_reasoning_items` and which was dropped in favour of the
existing `litellm_model` path; both change the same two fields and nothing else, so the numbers
stand.

### No-tools runs

**Not run as written**: the pilot and the full-set collection used the two-command shape of Running
the full set, where `gym env start --config` composes the judge override. This one-process form is
kept as the shortest path to a `--benchmark` run; every part of it is load-bearing:

- `--split benchmark` is required: the dataset is `type: benchmark` and the CLI has no default split
  (without it: `gym eval run: error: missing required configuration: split`).
- `'+config_paths=[benchmarks/hle_diamond/judge_openai.yaml]'` makes the dedicated judge grade; without it
  the policy grades itself and the number must be labelled self-judged. It has to be the raw Hydra
  token, which the CLI appends after the `--benchmark` and `--model-type` configs so the override
  merges last and wins; `--config <file>` merges before the preset and loses (see Scoring >
  Dedicated judge).
- `++responses_create_params.reasoning.effort=high` is the one sampling setting; no `--temperature`,
  `--top-p` or `--max-output-tokens` (see Prompting > Reasoning effort for how to label the run).
- `--num-repeats 1`; `--limit 20` for the pilot, then the full set.

```bash
gym eval run --benchmark hle_diamond --split benchmark --model-type litellm_model \
    '+config_paths=[benchmarks/hle_diamond/judge_openai.yaml]' \
    --num-repeats 1 --limit 20 \
    ++policy_model_name=<gateway model id> \
    ++responses_create_params.reasoning.effort=high \
    --output results/hle_diamond_pilot.jsonl
```

Use `--benchmark hle_diamond/text` with the same flags for a text-only policy model; its 728/1000
coverage is not comparable with the published table.

Before treating a run as comparable, check on the pilot rows:

- The effort label, by model family (Prompting > Reasoning effort): GPT-6 Astra, GPT-6.1 Sol and
  Gemini 4 Argon are "reasoning high" (for the GPT models also confirm the echoed
  `response.reasoning.effort == "high"`); Claude Opus 5.5, Claude Sonnet 5.5 and Claude Opus 5 are
  "effort not controllable via this gateway (adaptive default)". `reasoning_tokens > 0` is not
  evidence either way.
- The judge is the dedicated one: `judge_evaluations[*].response.model` echoes the requested alias
  (`openai/openai/gpt-5.6-luna` by default; the served snapshot is not verifiable, so record the alias,
  the effort and the run date), `judgement_parsing_issue_rate` is near zero, and no more than a few rows
  are masked with `failure_kind: judge_unparseable`. Those are judge replies that were cut off or hold no
  verdict; they are absent from that rate and from `mean/reward`, and show as `coverage/masked_rollouts`
  or as `judge_failed` rows in the failures sidecar (Scoring). Report their count.
- Coverage: rows evaluated / 1000 (`coverage/scored`), with `coverage/imputed` and `coverage/failed/<class>`
  when not every row is scored (see Scoring).

### Sandboxed presets on a local Docker host

The runs recorded in this section and under Reference preset predate the move of the text presets
to agent sessions: they ran `opencode_sandboxed_agent` through the `legacy_agent` relay (the presets
now named `*_legacy_agent`), and their rows carry that adapter's fields (`opencode_finished` and so on).

**Run on 2026-10-16 for `hle_diamond/opencode`** with this recipe plus a third composed file that
uncommented `network: host` and pointed the dataset at 5 text rows (GPT-6 Astra, judge o3-mini,
exit 0, 187 s wall; 5/5 rows scored, 3/5 made real tool calls, all 15 OpenCode requests carried
`reasoning_effort: high`, and `urlopen("https://example.com")` from inside the image returned HTTP
200, hence the label below). The bridge-networking default and the 20-row form are **not run as
written**: on the verifying workstation bridge networking timed out (ufw drops docker0 to host
traffic and the hostname resolves to `127.0.1.1`). The committed override keeps bridge networking
as the default because it exposes the least, but that form is unverified; if the first rollout
hangs on the model call, uncomment `network: host`. Every run through this recipe is **comparison
infrastructure only: egress is unrestricted**, and its results must carry the label "local Docker;
egress not restricted".

**Run on 2026-10-26 for `hle_diamond/opencode_full`, image rows only**, with this recipe
plus a third composed file that uncommented `network: host` and pointed the dataset at 5 image rows of the
prepared OpenCode full set (3 PNG, 1 JPEG, 1 WebP; `uuid`s `6729b153b7eb78fd8315f689`,
`67c158c8f98cdae328e0ff70`, `67a67d05a563d51fa3d38b3e`, `671f2870e38f776acdad8a93`,
`67a55a7242db6a9442ed34a2`), `--model-type openai_model` with GPT-6 Astra, judge o3-mini,
`++default_host=<host IP>` (the workstation's hostname resolves to `127.0.1.1`) and concurrency 5:
exit 0, about 14 min wall, 5/5 rows scored with reward 1.0, `opencode_attachment_count` 1 and
`opencode_failed` 0 on every row, no adapter or model error, 2/5 rows made real tool calls (21 and
62, bash with a few `read`/`glob`), all requests carried `reasoning_effort: high`, and the first
model call of every row carried one `image_url` part whose data URI equals the dataset's byte for
byte (no `detail` key) after the two synthetic Read-tool text parts. None of the five is among the
26 image rows larger than 2000 px, so that run says nothing about OpenCode's resizer; the one-row
smokes below do. A first attempt of the same
smoke, before the adapter declared the model's image modality, scored 0/5: OpenCode had replaced
each image with its "this model does not support image input" text and the model answered "unable
to determine" (Sandboxed agents (with tools) > Image questions through OpenCode). Label as for
every run through this recipe: "local Docker; egress not restricted; comparison infrastructure
only"; 5 rows say nothing about the full-set score.

**Run on 2026-10-26 for `hle_diamond/opencode_full`, one image row larger than 2000 px,
twice**, with this recipe plus a third composed file (`network: host`, dataset pointed at the single row
`66f1b940f8bb4425f74e4299`, a 14950x2780 PNG of 743,849 bytes), `--model-type openai_model` with
GPT-6 Astra, judge o3-mini, `++default_host=<host IP>`, `--limit 1 --concurrency 1`, each with a
model-call capture:

- Control, OpenCode's default image limits restored through
  `++...opencode_config.attachment.image.max_width=2000 ...max_height=2000 ...max_base64_bytes=5242880`:
  every captured `image_url` carried a 2000x372 PNG of 105,698 bytes, not the dataset's bytes, which
  shows the resizer loads and runs in the science image.
- As committed (limits lifted by the adapter): captured by the 272-image-row run of
  `hle_diamond/opencode_search_full` on 2026-10-26 (GPT-6 Astra, judge o3-mini, same
  recipe). The first policy call of every row carried exactly one `image_url` part whose data URI has the
  dataset's length and media type on 272/272 rows, with no `detail` key; for this row the
  991,822-character data URI reached the gateway unchanged on every call. The same run shows the cost
  of the lifted limits: the provider rejected this image on every call with HTTP 400
  `invalid_request_error` ("The image you provided requires 40716 patches after processing, exceeding
  the limit of 30000"), and OpenCode re-issued the identical request until the sandbox timeout
  (2,400 s in that run) killed the container, so the row scored 0 without a judge call. With the
  committed `sandbox_timeout` of 14,400 s the same row would retry for four hours before scoring 0.
  That run scored 73.2 % (199/272) over the image rows, with this row inside as a zero.

Both are labelled as every run through this recipe ("local Docker; egress not restricted; comparison
infrastructure only") and say nothing about the score.

```bash
# The presets always compose nemo_gym/sandbox/providers/opensandbox/configs/opensandbox.yaml, whose
# ${oc.env:...} values must resolve even though the Docker provider is used: placeholders suffice.
export OPENSANDBOX_API_KEY=unused-local-docker
export OPENSANDBOX_DOMAIN=unused.invalid
export OPENCODE_SANDBOX_IMAGE=gym-opencode-science:local      # PI_SANDBOX_IMAGE=gym-pi-science:local for the pi presets
export OPENCODE_ARTIFACTS_DIR=/abs/path/oc-artifacts          # full presets only: opencode_sandboxed_agent's native transcripts
mkdir -p /abs/path/model-calls

gym eval run --benchmark hle_diamond/opencode --split benchmark --model-type litellm_model \
    '+config_paths=[benchmarks/hle_diamond/judge_openai.yaml,benchmarks/hle_diamond/sandbox_docker_local.yaml]' \
    --num-repeats 1 --limit 20 \
    ++policy_model_name=<gateway model id> \
    ++policy_model.responses_api_models.litellm_model.extra_body.reasoning_effort=high \
    ++observability_enabled=true ++model_call_capture_dir=/abs/path/model-calls \
    --output results/hle_diamond_opencode_pilot.jsonl
```

- Both overrides travel in one raw `+config_paths` token so they merge after the preset (see
  Scoring > Dedicated judge); with `--config` the search presets' `network_access: model_and_tools`
  would win and fail closed on the Docker provider, and the model would be told internet is disabled.
- The effort travels on the model server's `extra_body`, not on `responses_create_params`: the
  session agents refuse a `reasoning` request field with 422, and their harnesses' own calls carry no
  effort (Prompting > Reasoning effort). The key follows `--model-type`.
- `sandbox_docker_local.yaml` defines a second provider block, `sandbox_docker` (the content of
  `nemo_gym/sandbox/providers/docker/configs/docker.yaml`), because the composed `sandbox:` block
  cannot be removed or re-typed by an override, and repoints `hle_diamond_opencode_agent`,
  `hle_diamond_pi_agent` and the full presets' `hle_diamond_opencode_full_agent` at it with
  `network_access: inherit` (restricted policies fail closed on any provider but OpenSandbox). Only
  the agent the preset defines is started; the other blocks stay partial, inert entries. The text
  `*_legacy_agent` presets keep those agent names on the relay agents, so the override refuses to
  compose with them (an almost-server error): run them on OpenSandbox. It also
  replaces the presets' environment note (the session agents' `system_prompt`, the full presets'
  `/tmp/nemo-gym-environment.txt`), which says internet is disabled, with the truth.
- Uncomment `network: host` (the verified form) in the override on hosts whose firewall drops
  bridge (docker0) to host traffic or whose hostname resolves to a loopback alias such as
  `127.0.1.1` under the presets' `use_absolute_ip: true`: the container must reach the Gym model
  server at the advertised address.
  Host networking also lets the container reach every service on the host; where the firewall allows
  it, prefer bridge networking with `++use_absolute_ip=false ++default_host=<routable host IP>`.
- The Docker provider ignores `sandbox_config.ttl_s` when an entrypoint is set, and the presets set
  `entrypoint: [sleep, infinity]`, so container lifetime relies on the agent's cleanup. Check
  `docker ps -a --filter label=nemo-gym.sandbox` after every run.
- The first run builds per-server `uv` virtual environments and needs PyPI access from the host.
- The search presets, every `*_hle_tools` preset and `opencode_hle_tools_full` additionally need `TAVILY_API_KEY`;
  `opencode_hle_tools_full` also needs a vision-capable policy model (`--benchmark hle_diamond/opencode_hle_tools_full`
  in the acknowledged command below, otherwise unchanged).
- `hle_diamond/opencode_reference`, `hle_diamond/opencode_hle_tools`, `hle_diamond/opencode_hle_tools_full` and
  `hle_diamond/opencode2_hle_tools` (all four on the reference agent, which the override addresses by name) are
  refused by this override until the run is acknowledged as egress-unrestricted: without `HLE_DIAMOND_ACK_UNRESTRICTED_EGRESS=egress-not-restricted` the
  agent's `network_access` resolves to a refusal string and the agent server stops at start with
  `Input should be 'inherit', 'model_only' or 'model_and_tools' [... input_value='refused - ...']`
  (verified 2026-10-26; no rollout was written). With it the reference agent runs on local Docker
  with `network_access: inherit`, the reference image and a note that says egress is not restricted,
  so the pilot is labelled by construction. Set `OPENCODE_REFERENCE_SANDBOX_IMAGE` (default
  `gym-opencode-hle-reference:local`), not `OPENCODE_SANDBOX_IMAGE`:

  ```bash
  export HLE_DIAMOND_ACK_UNRESTRICTED_EGRESS=egress-not-restricted
  export OPENCODE_REFERENCE_SANDBOX_IMAGE=gym-opencode-hle-reference:local
  gym eval run --benchmark hle_diamond/opencode_reference --split benchmark --model-type litellm_model \
      '+config_paths=[benchmarks/hle_diamond/judge_openai.yaml,benchmarks/hle_diamond/sandbox_docker_local.yaml]' \
      --num-repeats 1 --limit 5 --concurrency 5 \
      ++policy_model_name=<gateway model id> \
      ++policy_model.responses_api_models.litellm_model.extra_body.reasoning_effort=high \
      ++observability_enabled=true ++model_call_capture_dir=/abs/path/model-calls \
      ++route_failures_to_sidecar=true \
      ++use_absolute_ip=false ++sandbox_docker.docker.create.network=host \
      --output results/hle_diamond_opencode_reference_pilot.jsonl
  ```

  The last override pair is the host-networking form described above, written as overrides instead
  of editing the file (`use_absolute_ip=false` is correct only because the container shares the
  host's network namespace). Reference preset below records the run.
- `hle_diamond/pi_hle_tools`, `hle_diamond/hermes_hle_tools`, `hle_diamond/codex_hle_tools` and
  `hle_diamond/openclaw_hle_tools` each run their own reference agent, and the override has a block for each
  with the same refusal, acknowledgement and note. A test holds the refusal for each; the stop at server
  start was run for the OpenCode reference agent only. With the acknowledgement they run with the command
  above, the preset's `--benchmark` value, `TAVILY_API_KEY` and the preset's image variable:

  | Preset | Agent the override addresses | Image variable (default) |
  | --- | --- | --- |
  | `opencode_reference`, `opencode_hle_tools`, `opencode_hle_tools_full` | `hle_diamond_opencode_reference_agent` | `OPENCODE_REFERENCE_SANDBOX_IMAGE` (`gym-opencode-hle-reference:local`) |
  | `opencode2_hle_tools` | `hle_diamond_opencode_reference_agent` | `OPENCODE2_REFERENCE_SANDBOX_IMAGE` (`gym-opencode2-hle-reference:local`) |
  | `pi_hle_tools` | `hle_diamond_pi_reference_agent` | `PI_REFERENCE_SANDBOX_IMAGE` (`gym-pi-hle-reference:local`) |
  | `hermes_hle_tools` | `hle_diamond_hermes_reference_agent` | `HERMES_REFERENCE_SANDBOX_IMAGE` (`gym-hle-reference-bare:local`) |
  | `codex_hle_tools` | `hle_diamond_codex_reference_agent` | `CODEX_REFERENCE_SANDBOX_IMAGE` (`gym-codex-hle-reference:local`) |
  | `openclaw_hle_tools` | `hle_diamond_openclaw_reference_agent` | `OPENCLAW_REFERENCE_SANDBOX_IMAGE` (`gym-hle-reference-bare:local`) |

  The 1- and 2-row local runs recorded in the sections of `pi_hle_tools`, `opencode2_hle_tools`,
  `hermes_hle_tools`, `codex_hle_tools` and `openclaw_hle_tools` used this recipe with host networking,
  `++default_host=<host IP>` and a 1,800 s run budget in place of the presets' 14,400 s.

### Reading sandboxed results

- Agent-session rows (`opencode`, `opencode_search`, `opencode_hle_tools`, `opencode_hle_tools_full`, `pi`,
  `pi_search`, `opencode_reference` and the `*_hle_tools` presets on Pi, OpenCode 2, Hermes, Codex and
  OpenClaw) carry the agent's own `response.status` (`completed`, or `incomplete` at a limit), its observations in
  `ng_agent_observations`, and `failure_kind` / `failure_reason` on an episode the Environment Server
  could not grade. Their aggregate carries the partition slices and `judgement_parsing_issue_rate`.
  The rest of this list describes the sandboxed-agent rows of the relay presets (`*_legacy_agent`,
  `opencode_full`, `opencode_search_full`).
- `response.status` is `null` on sandboxed rows (the adapter synthesises the response) unless the
  output limit was hit, when the adapter sets `incomplete` with
  `incomplete_details.reason = max_output_tokens`. Read success or failure from
  `opencode_finished`, `opencode_failed`, `opencode_exit_code` and
  `opencode_export_found` (OpenCode) or `finished_naturally`, `pi_failed`, `pi_exit_code` and
  `pi_error_type` (Pi); the aggregate metrics carry `mean/opencode_failed` and `mean/opencode_finished`.
- The aggregate of a full-preset run carries neither `slices/partition/...` nor
  `judgement_parsing_issue_rate`, although every rollout row carries `partition` and
  `judge_evaluations`: the collector posts `/aggregate_metrics` to the agent server, and the
  OpenCode and Pi adapters inherit `BaseResponsesAPIAgent.aggregate_metrics`, which never calls
  the judge resources server's `compute_metrics` where both live (observed on the 5-row
  `hle_diamond/opencode` pilot: no `slices/*` and no parsing key in its aggregate). Compute them
  post hoc from the rollouts with the slice hook's rule (rewards grouped by `partition` with their
  counts; rows with `judgement_parsing_issues`) until the adapters proxy aggregation to their
  resources server (Known limitations).
- `ng_trajectory`, `ng_perf` and `ng_model_call_capture` are attached only with
  `++observability_enabled=true ++model_call_capture_dir=<absolute dir>`; without them every
  trajectory health check reports "unobserved". Use a distinct capture directory per run.
- Confirm tool use: at least one pilot row must show `ng_perf.num_tool_calls > 0` (or, on the full
  presets, a `tool` part in the harness transcript under the artifacts directory; session presets
  write none there). Otherwise the sandbox was never
  exercised and the run is a no-tools run through a different prompt path, not a with-tools result.
- Confirm effort. On the full presets the captured OpenCode request bodies carry `reasoning_effort:
  high` (all 15 requests of the 5-row `hle_diamond/opencode` pilot capture on
  `opencode_sandboxed_agent`). On the agent-session presets the model-call capture records the
  harness's request before the model server adds its `extra_body`, so it shows no effort; check the
  resolved config (`rollouts_resolved_config.yaml`, the policy model's `extra_body`) instead. A smoke
  over synthetic questions with a logging proxy in front of the endpoint (2026-11-10) saw
  `reasoning_effort: high` on every body the model server sent: 3 of 3 OpenCode calls, 7 of 7 Pi
  calls, and the 5 judge calls, which went to the same model server there. Check it on every pilot
  (Prompting > Reasoning effort).
- Token and latency figures are not comparable with the announcement's mean output tokens: the
  harness's system prompt and tool schema dominate the input, and the call is chat-completions.

## Running the full set

The comparable run is split into servers and collection, so that one process holds the model servers
for the whole run and the judge override composes with `--config`: under `gym env start` every
`--config` lands in `config_paths` in command-line order, so `judge_openai.yaml` merges after
`config.yaml` and wins, whereas the `--benchmark ... --split benchmark` form of the Quickstart needs
the raw `+config_paths=[...]` token (Scoring > Dedicated judge). Under `--no-serve` the dataset is
named by `--input`, `--split` is not read, and the servers must already be up. Run as written on
2026-10-16 for the Claude Opus 5.5 and Gemini 4 Argon 20-row pilot collections (`--input` pointing
at the sample, `--concurrency 20`); the GPT-6 Astra pilot ran the same shape without
`++route_failures_to_sidecar=true`, which is why one gateway timeout ended it and why the flag is
part of the shape. The GPT-6 Astra full-set collection ran to completion with exactly this shape
(946 of 1000 rows scored, 54 routed to the sidecar) from Gym commit `6421f1457` of the
pre-rewrite branch (`c99ffe134` in the current history), before `judge_labels_case_insensitive`
existed and with `openai_model` as the policy server (the GPT route needs no repair): servers load
code and configuration once at start, so that run's verdicts are byte-exact (Reporting a full run):

```bash
RUN=/abs/path/hle-diamond-runs/<model-slug>/<UTC timestamp>   # outside the repository
mkdir -p "$RUN/model-calls"

# 1. Servers: policy, hle_diamond judge resources server, agent, dedicated judge. Blocks until stopped.
gym env start \
    --config responses_api_models/litellm_model/configs/litellm_model.yaml \
    --config benchmarks/hle_diamond/config.yaml \
    --config benchmarks/hle_diamond/judge_openai.yaml \
    ++policy_model_name=<gateway model id> \
    ++observability_enabled=true ++model_call_capture_dir="$RUN/model-calls"

# 2. Collection, from a second shell. No --split, no temperature, top-p or output cap.
gym eval run --no-serve \
    --agent hle_diamond_equivalence_llm_judge_simple_agent \
    --input benchmarks/hle_diamond/data/hle_diamond_benchmark.jsonl \
    --output "$RUN/rollouts.jsonl" \
    --num-repeats 1 --concurrency 32 \
    ++responses_create_params.reasoning.effort=high \
    ++route_failures_to_sidecar=true \
    ++observability_enabled=true ++model_call_capture_dir="$RUN/model-calls"

# 3. Stop: SIGINT the `gym env start` process; its KeyboardInterrupt path shuts every server down.
```

For the 728-row text variant (not run as written) pass `text.yaml` in place of `config.yaml`,
`--agent hle_diamond_text_equivalence_llm_judge_simple_agent` and the text file as `--input`.

Claude and Gemini models through LiteLLM-style gateways return reasoning items whose `summary` is
null or absent (the pilot's wire error was `output.0.reasoning.summary Field required`; the `openai`
client's dump of the same bodies shows `summary: null`) with `output_text` parts, which
`NeMoGymResponse` rejects; `litellm_model` repairs exactly that shape before validation
(Quickstart > Model server), which is why the server command above loads `litellm_model.yaml`.
Without the repair every such rollout that reached Gym was lost to a validation error (pilot:
Claude 20/20 and Gemini 16/20 rows rejected; Gemini's other 4 were gateway timeouts, Known
limitations). The Claude Opus 5.5, Gemini 4 Argon and Nemotron 3.5 Super VL collections recorded
here ran `openai_model` with the equivalent normaliser of an earlier branch revision, so their
numbers stand; a new run of those families needs `litellm_model`, and so a key that passes its
version check (Known limitations).

### Reporting a full run

Every full run passes `++route_failures_to_sidecar=true`, so a row whose model call fails (the
gateway timeout, an HTTP 500) goes to the failure sidecar instead of ending the run. Report, next to
every number:

- Coverage: scored rows / 1000, and lost rows by failure kind from the sidecar (the 408
  `litellm.Timeout` rows are the gateway's 360 s per-attempt limit).
- Two accuracies: `mean/reward` over the scored rows, and accuracy with the lost rows counted as
  wrong, which is upstream's denominator (all 1000 questions). Lost rows are the longest generations,
  so the over-scored accuracy is biased upward and the mean output tokens downward; say so beside
  each figure.
- The judge alias and run date (Scoring > Dedicated judge), the effort label by model family
  (Prompting > Reasoning effort), and the partition slices with their `question_count` (from the
  aggregate on the no-tools path; computed post hoc from the rollouts on the sandboxed presets, see
  Reading sandboxed results).
- The Gym commit the servers loaded, because servers read code and configuration once at start: it
  decides whether `judge_labels_case_insensitive` (verdicts matched case-insensitively, otherwise
  byte-exact) was in effect; name the policy model server next to it (`litellm_model`, or
  `openai_model` with the earlier normaliser). The GPT-6 Astra full run launched on 2026-10-16 from
  `6421f1457` (pre-rewrite id; `c99ffe134` now) matched verdicts byte-exact and ran `openai_model`
  without any normaliser.
- When rows lost to the gateway timeout are rescued outside the collector (the identical request
  from `rollouts_materialized_inputs.jsonl` sent with `background: true` and polled, then scored
  through the same `/verify` endpoint and merged before `gym eval aggregate`), report a third view
  next to the two above: accuracy over all 1000 with the rescued rows included, stating that a
  rescued row differs only in transport; a row still `incomplete` or `failed` after two background
  attempts stays lost and is listed.

## Sandboxed agents (with tools)

`hle_diamond/opencode` and `hle_diamond/pi` give the model sandboxed Python tools without search;
`hle_diamond/opencode_search` and `hle_diamond/pi_search` add Tavily search and page tools;
`hle_diamond/opencode_hle_tools` adds upstream's own two web tools behind its blocklist (Upstream web
tools below). These five run the 728 text rows with the verbatim HLE
instructions in a single user message and one repeat; `hle_diamond/opencode_hle_tools_full` runs
`opencode_hle_tools` over all 1000 rows, image rows included (Upstream web tools). Keep collection repeats
at one. The published
with-tools column was produced under upstream's
`docs/evaluation-with-tools.md` protocol, from which these presets depart in concrete ways, so they
support a **comparison, not a reproduction**, of that column:

- Harness: OpenCode or Pi inside Gym's sandbox instead of each vendor's own agent (Claude Code,
  Codex CLI, Gemini CLI, Muse Code), with the harness's own system prompt ahead of the instruction.
- Sandbox: the `gym-*-science` images carry Python 3.13 with SageMath and Lean/Mathlib preinstalled,
  and the environment note tells the model so; upstream requires Python 3.11.16 with pinned
  requirements and forbids specialist solvers, chess engines, OCR and other task libraries.
  `opencode_reference.yaml`, `opencode_hle_tools.yaml` and `opencode_hle_tools_full.yaml` close this departure
  with the reference image (Reference preset).
- Web tools (Tavily search presets): Tavily search and page tools with up to 200,000 cached page
  characters and 2,000-word scrolling, instead of exactly `web_search` (at most 20 results) and
  `web_fetch` (Markdown capped at 60,000 characters, no media). `opencode_hle_tools` serves exactly
  those two tools, with the residual differences listed under Upstream web tools.
- Leakage policy (Tavily search presets): two of upstream's seven blocklist families are enforced in
  full and the search-engine result-page family approximately; the search provider pre-filters at
  most 150 of the 221 excluded domains and the rest are enforced locally (see Search exclusions).
  `opencode_hle_tools` enforces all seven (Upstream web tools).
- Rows: 728/1000 text rows on `opencode`, `opencode_search`, `opencode_hle_tools`, `pi` and
  `pi_search`; all 1000 on `opencode_hle_tools_full` (agent session) and on `opencode_full` and
  `opencode_search_full` (relay), whose image rows go through OpenCode's file-attachment path rather
  than as a direct `image_url` input (see Image questions through OpenCode below). Both harnesses lift
  OpenCode's image limits so that all 272 images, the 26
  larger than 2000 px on a side included, are sent as the dataset's bytes, as upstream sends them; an
  endpoint with an image-size limit can still reject one (GPT-6 Astra rejects the 14950x2780 PNG of
  `66f1b940f8bb4425f74e4299`, which then scores 0, see Image questions through OpenCode). The
  deprecated Pi adapter accepts text parts only.
- Reasoning effort: requested through the model server's `extra_body` on the session presets
  (`opencode_hle_tools` included) and through OpenCode's own option on the full presets (see
  Prompting > Reasoning effort).

State these departures next to every number collected with these presets. `opencode_hle_tools` closes
every departure Gym can close; its fidelity table (Upstream web tools) states, requirement by requirement,
what it matches and what still cannot be matched.

### Agent sessions

The text presets (`opencode`, `opencode_search`, `opencode_hle_tools`, `pi`, `pi_search`,
`opencode_reference`) and the full-set `opencode_hle_tools_full` run `opencode_agent` or `pi_agent` through
the benchmark's own Environment Server,
`hle_diamond_equivalence_llm_judge_environment_server` (`single_agent_turn_legacy`), instead of the
deprecated sandboxed agents behind a `legacy_agent` relay. Each episode seeds the judge resources
server, opens an agent session, runs one activation with the prepared prompt, closes the session and
verifies. The presets compose the agents' shared offline science profiles
([`opencode_agent`](../../responses_api_agents/opencode_agent/configs/profiles/offline_science.yaml),
[`pi_agent`](../../responses_api_agents/pi_agent/configs/profiles/offline_science.yaml)), the same as
`benchmarks/hle`'s presets, and add only the HLE-Diamond judge and dataset; a test holds the agents
equal to `hle`'s apart from those two keys:

- Sandbox: the judge lends none, so every session creates its own through the `sandbox` (OpenSandbox)
  provider, with the image, resources and entrypoint of the sandboxed presets, and destroys it on
  close. Its lifetime (`ttl_s`) is 16,200 s: it starts when the seed creates the sandbox, while the
  14,400 s run budget starts only after the seed. The 1,800 s between the two is 1,200 s for the
  wait until the sandbox is ready (`ready_timeout_s`) plus 600 s for setup in the started sandbox
  (`sandbox_install_timeout_seconds`, which limits each setup command). Known limit: the
  OpenSandbox provider can wait longer than 1,200 s. It gives one create attempt up to 2,430 s (the
  create request, which stays open while the sandbox is placed, for up to 1,200 s; then the
  readiness wait of up to 1,200 s; then 30 s of slack), then probes the new sandbox for up to 180 s
  (`probe.deadline_s`) and creates its working directory within up to 600 s (`setup.timeout_s`): up to
  3,210 s in all for a create that succeeds. The lifetime runs from the create request. When create
  and setup together take longer than what a preset leaves between its lifetime and its run budget,
  a run that uses its full budget outlives its sandbox. That is the 1,800 s on the presets with a
  16,200 s lifetime and 3,000 s on the three that set `ttl_s` themselves (`hermes_hle_tools`,
  `codex_hle_tools`, `openclaw_hle_tools`); the limit has not been seen in a run. On every preset
  except `codex_hle_tools` that sum is nominal: it does not hold every setup command at its full
  timeout, and it leaves nothing for stopping the harness and collecting the transcript after a run
  that uses its full budget. On `codex_hle_tools` the 3,000 s hold every setup step `codex_agent`
  sets a timeout on, each at its full timeout, and the time a full-budget run needs afterwards (its
  section). A create that takes the provider longer than 1,200 s is not reserved on any preset.
- Egress: `network_access: model_only` (code-only) or `model_and_tools` (search), as before; the
  policy allows the model server's host and, for `model_and_tools`, each granted tool server's host.
  Such a sandbox cannot download a runtime, so OpenCode runs the science image's
  `/usr/local/bin/opencode` at the digest its Dockerfile checks (`sandbox_executable_path`,
  `sandbox_executable_sha256`) and Pi the image's `/opt/node` and `/opt/pi` (`sandbox_runtime_dir: /opt`,
  `pi_version: 1.5.2`).
- Search: the agent's `tool_servers` lists the Tavily server (`opencode_hle_tools`: the `web_tools`
  instance of `hle_web_tools`); the Environment Server seeds a session on that server for every
  episode and grants its MCP tools to the agent. The judge serves no tools, so it grants none of its
  own.
- Environment note: the session agents carry it as `system_prompt`, which OpenCode reads as its
  instructions file and Pi appends to its system prompt.
- Token limits: OpenCode asks for at most 32,768 output tokens per call within a 229,376-token
  context; Pi has the 262,144-token window with `output_token_policy: remaining_context`, which drops
  each request's output cap so the model server sizes it from the context the request leaves.
- Failed runs: a run that stops at its output, context or time limit is graded on what it produced; a
  harness crash is retried and then reported as a failed rollout (Known limitations).

What changes against the sandboxed presets is listed under Known limitations (OpenCode's output
budget, step cap, compaction setting, permissions and offline plugin install, failed runs, when a
session's sandbox is created, and web fetch and subagents). The `*_legacy_agent` presets,
`opencode_full` and `opencode_search_full` still run the sandboxed agents, so their text-question scores
come from a different harness than `opencode` and are not comparable with it.

**First run of the search presets.** A 10-row `hle_diamond/opencode_search` pilot on 2026-10-16
(GPT-6 Astra, judge o3-mini, local Docker with host networking, egress unrestricted) was the first
execution of either search preset. With the code of that day every `web_search` failed on Tavily's
150-domain limit (Search exclusions > Provider-side cap on excluded domains), so its 9 scored rows
(8 correct) measure a search tool that returned nothing plus unrestricted bash egress, not a
with-tools result; the same run exposed the search-engine result-page gap that the SERP rules now
close. No search-preset number from the committed code exists yet. Before reading any statistic from
the next pilot, confirm in the Tavily server log that `web_search` returns results: one cap warning
at start and no `Tavily HTTP 400`.

### Reference preset

`opencode_reference.yaml` is `opencode_search.yaml` with two of the departures above removed, so
that the remaining ones can be measured one at a time:

- Sandbox: the
  [reference image](../../responses_api_agents/opencode_sandboxed_agent/hle_reference_image/README.md)
  (`OPENCODE_REFERENCE_SANDBOX_IMAGE`, default `gym-opencode-hle-reference:local`) carries upstream's
  Python 3.11.16, a shell, the twelve packages of upstream's `docs/requirements-tools.txt` (copied
  verbatim, SHA-256 pinned in `tests/test_hle_reference_image.py`) and the same OpenCode 1.17.11 install
  as the science image, nothing else; the environment note names exactly those packages and no
  SageMath, Lean or `/opt/science/README.md`.
- Egress: `network_access: model_and_tools`, upstream's "no direct internet access" (section 1 of
  `docs/evaluation-with-tools.md`). Only the OpenSandbox provider enforces it, and the agent fails
  closed on any other; the preset renames the agent (`hle_diamond_opencode_reference_agent`) so that
  `sandbox_docker_local.yaml` cannot lift the policy silently and refuses unless the run is
  acknowledged with `HLE_DIAMOND_ACK_UNRESTRICTED_EGRESS=egress-not-restricted` (Sandboxed presets on
  a local Docker host).

What stays, and belongs next to every number: the OpenCode harness and its system prompt, the Tavily
search and page tools in place of exactly `web_search` and `web_fetch` (the note names neither;
`opencode_hle_tools` extends this preset and swaps the Tavily tools for the `hle_web_tools` server that
provides exactly those two tools, keeping this agent, image and egress policy (Upstream web tools)), the
weaker leakage policy (Search exclusions), 728/1000 text rows, and the judge alias. The preset restates the dataset block
because Gym's `_inherit_from` is a single-step rename (a chained `_inherit_from` leaves the agent
without an entrypoint), and its results go under `opencode_search`'s taskset, `hle_diamond/text/tavily_search`; a test holds its agent
equal to `opencode_search`'s apart from the image and the note.

**OpenSandbox gate: open for this preset.** No OpenSandbox run of this preset or of
`opencode_hle_tools_full` exists; its only run is the acknowledged local Docker pilot below, whose egress
was not restricted. The reference image itself has run under the provider network policy, one row for
each of the six `*_hle_tools` presets (OpenSandbox cell runs).

**Acknowledged Docker pilot, 2026-10-26** (the command of Sandboxed presets on a local Docker host
with `--model-type openai_model`, GPT-6 Astra `azure/openai/gpt-6-astra`, judge `azure/openai/o3-mini`,
5 text rows, concurrency 5, host networking; label: "local Docker; egress not restricted; comparison
infrastructure only"). Exit 0, 242 s wall, 0 sidecar rows, 0 containers left. OpenCode started inside
the 785 MB reference image and finished on 5/5 rows (`opencode_finished` 5/5, `opencode_failed` 0/5,
exit code 0, export found); 5/5 scored 1.0 (all five rows were `reasoning` rows). Tool use: 29 calls
in all (per row 2, 2, 9, 2, 14): 10 `bash` calls, every one running `python` against the pinned stack
(SymPy, NumPy, SciPy), plus `tavily_web_search` and `tavily_find_in_page`; the Tavily log carried the
one 70-domain cap warning and no `Tavily HTTP 400`. Every captured OpenCode request carried
`reasoning_effort: high` (5/5 capture files). No image-related failure: no missing binary, no
`ModuleNotFoundError`, no download attempt by OpenCode's own tools. The same run shows why the gate
matters: with egress unrestricted, one row fetched SageMath source from `raw.githubusercontent.com`
and called `sagecell.sagemath.org` from `bash` with `requests` (3 such commands), reaching a host the
exclusion list blocks for the Tavily tools and a service the reference sandbox must not have; under
`network_access: model_and_tools` on OpenSandbox those calls fail. The same command without
`HLE_DIAMOND_ACK_UNRESTRICTED_EGRESS` stopped at agent start with the refusal (no rollout written).

See the shared
[OpenCode and Pi setup guide](../../responses_api_agents/opencode_sandboxed_agent/README.md#offline-scientific-evaluation-with-opencode-or-pi)
for images, credentials, network policies, token limits and failure handling. Gates specific to
these presets:

- Sandbox images: `OPENCODE_SANDBOX_IMAGE` and `PI_SANDBOX_IMAGE` must point at images with the
  scientific stack described in the guide. The agent-session presets also need the OpenCode binary
  and the Pi runtime those images install (Agent sessions).
- Search credentials: the search presets read `TAVILY_API_KEY`; without it the Tavily resource does
  not start.
- Egress: the presets request `network_access: model_only` (code-only) or `model_and_tools`
  (search). Only the OpenSandbox provider enforces those policies; the Docker provider has no
  network policy, so a local Docker run goes through `sandbox_docker_local.yaml`, which switches to
  `network_access: inherit`, and its egress is **not** blocked (verified: an HTTPS request to a
  public site succeeds inside such a sandbox). Label any such run accordingly. With open egress the
  exclusion policy binds only the Tavily tools: in the first `opencode_search` pilot the agent, once
  `web_search` failed, queried `google.com/search`, `bing.com/search`, `html.duckduckgo.com` and
  `search.yahoo.com/search` from bash with `python -c "import requests ..."`, downloaded PDFs and
  images from arbitrary hosts, and used `tavily_scroll_page` on DuckDuckGo result pages as a search
  engine (one row: 198 `scroll_page` calls, 154 of them on result pages). None of those fetches
  passes through the policy. A reproduction-grade with-tools run therefore needs the OpenSandbox
  provider with `network_access: model_and_tools`, under which the sandbox reaches only the model and
  tool servers, so every fetch goes through the Tavily resource and its policy.
- Answer exposure: the search presets supply the HLE-Diamond
  [exclusion list](search_exclusions.json), derived from the upstream `docs/blocklist.json` domains
  and URL prefixes by `build_search_exclusions.py` (see Search exclusions below for what is and is
  not enforced). Deployments requiring an additional policy must supply their combined policy file
  through the Tavily resource's `exclude_domains_file_path`; keep private policies outside the public
  repository. The list reduces answer exposure but cannot guarantee that every answer-bearing page is
  excluded.

### Image questions through OpenCode

`opencode_hle_tools_full` (agent session), `opencode_full` and `opencode_search_full` (relay) are the
sandboxed presets that cover the 272 image rows; both harnesses hand the image to OpenCode as a file.
The session agent (`responses_api_agents/opencode_agent`, PR #4922) splits the one user message into
text and media with `nemo_gym.core.media.split_text_and_media`, which decodes each `input_image` part's
base64 data URI and reads nothing else of the part, writes the bytes to
`/tmp/nemo-gym-media/<sha256>.<ext>` in the sandbox (`nemo_gym.sandbox.stage_media`) and passes each
path with `--file` to `opencode run`; it declares image input on the Gym model and lifts OpenCode's
image limits for the session (its README > session path). The relay adapter
(`responses_api_agents/opencode_sandboxed_agent/app.py`) reads the same parts, uploads the bytes to
`/tmp/nemo-gym-attachments/image-<n>.<ext>` and passes each path with `-f`; its rows report the
number of attached images in `opencode_attachment_count`. In both the `input_text` part stays the
query. How OpenCode 1.17.11 then carries the image, by inspection of its source
at tag `v1.17.11` (`packages/opencode/src/cli/cmd/run.ts`, `session/prompt.ts`, `tool/read.ts`,
`session/message-v2.ts`, `image/image.ts`) and confirmed by the 5-row capture smoke below:

- `opencode run -f <path>` in local mode labels the file `text/plain` and routes it through OpenCode's
  Read tool, which sniffs the bytes (PNG, JPEG, GIF, WebP) and attaches a `data:` file part; the
  model's first message therefore holds two synthetic text parts (`Called the Read tool with the
  following input: {"filePath": ...}` and `Image read successfully`) and the image part ahead of the
  question text, a placement upstream's direct `[text, image_url]` content does not have.
- OpenCode forwards an image only to a model whose config declares `modalities.input` with `image`
  (`unsupportedParts` in `provider/transform.ts` otherwise substitutes `ERROR: Cannot read "image-1.png"
  (this model does not support image input)`, which the first 5-row smoke hit: every row answered
  "unable to determine"). The adapter adds that declaration to the generated config whenever the
  turn carries images and never otherwise, so a text-only run's config is unchanged.
- The `@ai-sdk/openai-compatible` provider sends the image as an `image_url` part with only the URL;
  the dataset's `detail: high` is not transmitted, which matches upstream's request.
- OpenCode's `image/image.ts` downscales any image larger than 2000 px on a side or 5 MiB of base64
  with its bundled photon resizer and re-encodes it (PNG first, else JPEG at quality 80 down to 40);
  `auto_resize: false` fails the turn on such an image instead of sending it, and only a resizer that
  fails to load leaves it untouched. The resizer is active in `gym-opencode-science:local`: with
  OpenCode's default limits, the one-row control smoke below sent the 14950x2780 PNG of
  `66f1b940f8bb4425f74e4299` (743,849 bytes) as a 2000x372 PNG of 105,698 bytes. 26 of the 272 image
  rows (12 PNG, 14 JPEG; sides from 2042 to 14950 px; none over 5 MiB of base64, none with a declared
  type that differs from its bytes) exceed that threshold. The adapter therefore sets
  `attachment.image.max_width`, `max_height` and `max_base64_bytes` to 2^31 - 1 in the generated
  config whenever the turn carries images, so every image is sent as the dataset's bytes, which is
  what upstream's `run_model_predictions.py` sends; override those keys through `opencode_config` to
  restore a limit. The cost: an endpoint with its own image-size limit rejects an oversized image
  outright, and OpenCode retries the rejected request until `sandbox_timeout`, so that row scores 0
  (one row on GPT-6 Astra in the 272-row run; see Sandboxed presets on a local Docker host).
  Restoring OpenCode's limits for a run trades that loss for downscaled images and changes the label.
- Formats: PNG (186 rows), JPEG (81), WebP (4) and GIF (1) are all sniffable. Any other media type, a
  remote `image_url` (the sandbox has no internet) or a `file_id` input fails the row before anything
  runs, with the reason in the error.
- The reconstructed `response.output` of such a row drops the file part (the adapter's export reader
  keeps text parts only) and the harness transcript under the artifacts directory keeps the synthetic
  Read-tool text; the model-call capture is where the `image_url` part is visible.

### Upstream web tools (`opencode_hle_tools`)

`hle_diamond/opencode_hle_tools` is `opencode_reference` with the Tavily search and page tools replaced
by [`resources_servers/hle_web_tools`](../../resources_servers/hle_web_tools/README.md), a tool server
that implements section 3 of upstream's `docs/evaluation-with-tools.md` (commit
`22ed3074b1e7b134bcbc09028d0ba320839b0655` <!-- pragma: allowlist secret -->) and is the only tool server of the preset. It is the preset that
follows upstream's protocol on every point Gym controls: the reference image (section 2), the enforced
egress policy (section 1) and the two tools behind the blocklist (section 3). What it cannot match is in
the fidelity table below. It runs the 728 text rows; `hle_diamond/opencode_hle_tools_full` is the same
preset with only the dataset swapped for the full set, all 1000 questions with the 272 image rows, which is
the denominator of the published with-tools column (Coverage below).

- Exactly two tools over MCP, `web_search(query)` (URL, title and snippet of at most 20 results per call before
  filtering) and `web_fetch(url)` (main content as Markdown, capped at 60,000 characters with a
  truncation indicator, no image, audio or video payloads; PDF rendering is Tavily's and unverified live). OpenCode
  names them `web_tools_web_search` and `web_tools_web_fetch`; its own `webfetch` and `websearch` stay denied.
- The upstream `docs/blocklist.json`, byte-exact (digest pinned in the server and checked at start),
  with **all seven rule families** enforced with the semantics the protocol describes, plus its query
  refusals (a blocked `site:` domain, a verbatim span of the question: 8 consecutive words, the
  server's choice where upstream states no length; a search from a session not seeded with the
  question, such as a plain-HTTP call from the sandbox carrying no session, is refused outright rather
  than served without the span rule; a session the sandbox seeds itself is not covered, see below),
  its fetch-URL checks after percent-decoding
  archive and proxy wrappers, its title-and-Markdown re-check of fetched and cached pages, and a log
  line per blocked call and dropped result naming the family and rule. This closes the four unenforced
  and one approximated families of the `opencode_search` preset (Search exclusions below), which stays
  as the Tavily-native comparison.
- The environment note (the agent's `system_prompt`) is the reference preset's: internet disabled, no
  downloads and no package installation, external information only through the two tools (named as the
  model sees them), Python 3.11 with the twelve packages and nothing else. A test holds it to exactly
  the pinned package list and to none of SageMath, Lean, `/opt/science` or Tavily.

**Agent session.** The preset extends `opencode_reference.yaml`, so its agent is the reference agent
(`hle_diamond_opencode_reference_agent`, Reference preset): an `opencode_agent` session on the
reference image (`OPENCODE_REFERENCE_SANDBOX_IMAGE`, default `gym-opencode-hle-reference:local`) under
`network_access: model_and_tools`, with the Tavily resource removed (`tavily: null`) and `web_tools`
granted instead. The Environment Server seeds the `web_tools` server for every episode with the row
(`/seed_session` reads the question from `task_data`) and grants its MCP tools from the agent's
`tool_servers`; the sandbox reaches the tool server by address (`absolute_ip_server_types` adds the
Resources servers) while the judge resources server (`config.yaml`, every preset), the judge model
(`judge_openai.yaml`) and the Environment Server (this preset) pin `host: 127.0.0.1`, so the sandbox
reaches exactly the model server's host and the tool server's, with or without an explicit `default_host`;
`web_fetch` of a long page or PDF gets `mcp_tool_timeout_seconds: 300`; the effort travels on the model
server's `extra_body` (Prompting > Reasoning effort); and the rows and aggregate are the session presets'
(Reading sandboxed results). The judge, on this preset, `opencode_hle_tools_full` and the other
`*_hle_tools` presets only, runs as upstream's: `[question]` is the bare
question (`question_extract_regex` cuts the folded instruction off) and the call is capped at
`max_output_tokens: 4096` (Scoring). Run it with `TAVILY_API_KEY` exported in the shell that starts the
servers; the `++count_missing_rollouts_as_zero=true` flag counts a rollout that left no row as wrong and
`coverage/imputed` says how many it imputed. A failed session rollout is a failures-sidecar row instead
(`environment_server_failed` or the agent's failure kind), stays out of `mean/reward` and shows under
`coverage/failed/<class>`, so resume the run until `coverage/scored` equals the row count before comparing
with upstream's denominator:

```bash
export TAVILY_API_KEY=...   # the web_tools server's search and extraction backend
export OPENCODE_REFERENCE_SANDBOX_IMAGE=gym-opencode-hle-reference:local   # the default
gym eval run --benchmark hle_diamond/opencode_hle_tools --split benchmark --model-type litellm_model \
    '+config_paths=[benchmarks/hle_diamond/judge_openai.yaml]' \
    --num-repeats 1 \
    ++policy_model_name=<gateway model id> \
    ++policy_model.responses_api_models.litellm_model.extra_body.reasoning_effort=high \
    ++count_missing_rollouts_as_zero=true \
    ++observability_enabled=true ++model_call_capture_dir=/abs/path/model-calls \
    --output results/hle_diamond_opencode_hle_tools.jsonl
```

**Coverage: 1000 against 728.** The published numbers (lastexam.ai/blog/hle-diamond, "1,000 questions,
reasoning high"; GPT-6 Astra 82.9 % with tools) divide by all 1000 questions, so a number from
`opencode_hle_tools` covers 728/1000 and is not comparable with them. `hle_diamond/opencode_hle_tools_full`
([`opencode_hle_tools_full.yaml`](opencode_hle_tools_full.yaml)) composes this preset and swaps only the
reference agent's dataset for the full set that `prepare_opencode_legacy.py` writes
(`hle_diamond_benchmark_opencode_full.jsonl`, `prompt_config: null`): one user message per row with the
question and the folded instruction, plus an `input_image` block on the 272 image rows. Same agent,
image, egress policy, tool server, note and judge (a test holds the two compositions equal apart from the
dataset); it needs a vision-capable policy model, and the same command as above runs it with
`--benchmark hle_diamond/opencode_hle_tools_full`. The image travels as described under Image questions
through OpenCode: the session agent stages the decoded bytes and attaches them with `opencode run --file`,
the dataset's `detail: high` is never read (upstream's `run_model_predictions.py` sends `image_url` with no
`detail` either), and the judge sees the bare question because `question_extract_regex` applies to the
joined text parts of the multimodal turn. The placement is not upstream's: OpenCode's Read tool puts two
synthetic text parts, the image and the staged `/tmp/nemo-gym-media/<sha256>.<ext>` path ahead of the
question text, where upstream sends one `[text, image_url]` user message (fidelity table, harness analogue). The 2026-11-18
acknowledged Docker pilot below ran this composition over the 272 image rows and confirmed in every one of
the 272 model-call captures that the first policy call carries one `image_url` part with the dataset's
bytes and no `detail` key, as the 2026-10-26 relay run had for 272/272 rows (Sandboxed presets on a local
Docker host). Report rows evaluated / 1000 next to the number as for every full run (Reporting a full run).

A reproduction-grade run needs the OpenSandbox provider, which enforces the egress policy, in egress
mode `dns+nft` (preflight: confirm the deployment's mode, and inside a sandbox that
`python -c 'import requests; requests.get("https://example.com")'` fails while the `web_tools` MCP
endpoint answers); keep `head_server_serve_credentials` unset. Like `opencode_reference`, this preset is
refused by `sandbox_docker_local.yaml` unless `HLE_DIAMOND_ACK_UNRESTRICTED_EGRESS=egress-not-restricted`
is exported, and such a run is comparison infrastructure only (Quickstart > Sandboxed presets on a local
Docker host).

**Fidelity table.** One row per requirement of upstream's protocol and harness, sections 1 to 4 of
`docs/evaluation-with-tools.md` and then everything else in `hle_eval/` that moves a with-tools number,
all at upstream commit `22ed3074b1e7b134bcbc09028d0ba320839b0655`: <!-- pragma: allowlist secret -->

| Upstream requirement (`docs/evaluation-with-tools.md` at `22ed3074b1e7b134bcbc09028d0ba320839b0655` <!-- pragma: allowlist secret -->, and `hle_eval/` at the same commit) | Status | Where, and why |
| --- | --- | --- |
| §1 Disable internet access from the code sandbox, including downloads and package installation | matched (OpenSandbox) | `network_access: model_and_tools` becomes a deny-all OpenSandbox network policy that allows the model server's host and the `web_tools` host; any other provider fails closed (`sandbox_docker_local.yaml` lifts it only behind `HLE_DIAMOND_ACK_UNRESTRICTED_EGRESS`, label the run). The image has no `curl`, `git` or Node; `pip` is present and has no network. Gate: the OpenSandbox server must run egress mode `dns+nft` (in `dns` mode a hard-coded IP bypasses the policy); that is a deployment setting, not Gym config. The only OpenSandbox run of this preset is one row (OpenSandbox cell runs); on that cell a connection from the sandbox to a raw public IP address timed out, and the deployment's mode setting was not read. |
| §1 External information is available only through `web_search` and `web_fetch` | matched | `web_tools` is the only tool server; OpenCode's `webfetch`, `websearch` and `task` are denied. Residual: `/seed_session` is unauthenticated, so a sandbox can seed a fresh session and search without the span rule for the real question (NVIDIA-NeMo/Gym#5845); the blocklist families do not depend on the seed. |
| §1 Network access for the evaluated model is separate from task internet access | matched | The sandbox reaches the model server's host and the `web_tools` host, nothing else: the judge resources server and the judge model pin `host: 127.0.0.1`, which wins over `absolute_ip_server_types`. OpenSandbox's policy is per host, so every port of those two hosts is open. |
| §2 Python 3.11.16 with a shell | matched | The reference image: `python:3.11.16-slim-bookworm` at a pinned digest, `python --version` asserted at build, bash from the base image. |
| §2 Install the pinned requirements (`docs/requirements-tools.txt`, twelve packages) | matched | `hle_reference_image/requirements-tools.txt` is byte-identical (SHA-256 `c1c626be…7068`), installed from a hashed lock with `pip check`; the test pins every version. Transitive versions are Gym's lock (upstream resolves them at install time, so theirs are unknowable). |
| §2 No specialist solvers, chess engines, OCR tools or task libraries | matched | Only `ripgrep` is added; a test scans the Dockerfile and lock for forbidden tokens, and the offline verification found none. The OpenCode binary and its plugin files are harness-side, as upstream's vendor CLIs are. |
| §2 (implicit) The model is told nothing beyond what the harness says | cannot match exactly | A two-sentence environment note is appended to OpenCode's instructions: internet disabled, the two tools by the names OpenCode shows (`web_tools_web_search`, `web_tools_web_fetch`), Python 3.11 and the twelve packages. It names nothing the image lacks (tested); state it next to every number. |
| §3 Expose only `web_search(query)` and `web_fetch(url)` | matched | The MCP token lists exactly the two; the server refuses to start with any other set. OpenCode shows them as `<grant>_<tool>` (`web_tools_web_search`, `web_tools_web_fetch`); upstream states no naming requirement for its wrapper. |
| §3 `web_search`: URLs, titles, snippets; at most 20 results per call before filtering | matched (server) / harness analogue (what the model sees) | Tavily `/search` with `max_results` 20 (bounded `le=20`), no answer, no page bodies, no images; survivors at most 20. A reply over 50 KiB reaches the model as an empty preview and a saved-file path (the `web_fetch` row): 52 of 7,521 search replies, in 26 rows, in the 2026-11-18 pilot. |
| §3 `web_fetch`: main content of a page or PDF as Markdown, capped at 60,000 characters with a truncation indicator; no image, audio or video payloads | matched (server) / harness analogue (what the model sees) | Tavily `/extract` in Markdown; cut at 60,000 with `[Content truncated at 60,000 characters; N characters omitted]`; a page of any length is served cut (no size refusal); `data:` URIs removed, `include_images: false`; `max_fetch_chars` cannot exceed 60,000. Unverified: PDF rendering is Tavily's and no live PDF fetch is recorded. OpenCode 1.17.11 receives the reply as one line of JSON (MCP structured content) and keeps only whole lines up to 50 KiB, so any reply over 50 KiB (every cut page, and uncut pages above about 51,000 bytes) reaches the model as an empty preview plus the path of a saved file. Read and Grep show only the first 2,000 characters of that one-line file; the rest is reachable only through `bash`. In the 2026-11-18 pilot 356 of 2,115 fetch replies, in 210 rows, hit this. |
| §3 Load `docs/blocklist.json` | matched | Byte-exact copy (SHA-256 `3abaf35e…6575`), digest checked at start; all seven families present, unknown families rejected. |
| §3 `domains`: exact hostnames and all their subdomains | matched | Host or `.`-suffix match after UTS #46/IDNA normalisation, on requested, returned, redirected and wrapped URLs and `site:` operands. |
| §3 `url_prefixes`: URL prefixes, ignoring case, scheme and leading `www.` removed | matched | As written plus the canonical form; a prefix with a query also matches its `key=value` pairs in any order (a superset). |
| §3 `serp_url_patterns`: raw search-engine result URLs | matched | Case-insensitive regexes on the scheme-less URL and its canonical forms, on fetch and result URLs. |
| §3 `url_patterns`: case-insensitive regexes on queries, URLs, result titles/snippets, fetched titles/Markdown | matched | Applied to the query and its Unicode-folded readings, every URL candidate, result titles and snippets, the fetched title and the Markdown as served. |
| §3 `patterns_case_sensitive`: the same checks, case-sensitive | matched | Compiled without flags; same surfaces. |
| §3 `answer_title_patterns`: result titles only, also with trailing site names removed | matched | Only on search-result titles; the title and each cut before a trailing `\|`, `-`, `–`, `—`, `·`, `•`, `»`, `::` segment. |
| §3 `answer_title_allow_hosts`: exempt from `answer_title_patterns` only | matched | Host or subdomain short-circuits the answer-title check only; every other family still applies. |
| §3 `web_search`: check the query before the backend; filter every result by URL, title and snippet; refuse a blocked `site:` domain or a long verbatim span of the question | matched | Query check before the Tavily call; per-result filter; `site:` operands parsed to hostnames (a non-hostname operand is refused); span rule at 8 consecutive words (upstream states no length; the 8 is Gym's choice); a session without a seeded question fails closed. |
| §3 `web_fetch`: check the URL before fetching, including blocked URLs inside proxy/archive links after percent-decoding; after fetching check title and Markdown; apply to cached responses too | matched | Breadth-first expansion through percent-decoding, WHATWG normalisation and archive/proxy wrappers before any fetch; the final URL, title and Markdown as served are checked on fresh fetches and on cache hits (a blocklist change evicts a cached page). |
| §3 Log blocked calls and the matching rule for auditing | matched | Every refusal at WARNING with family, rule, where and a 200-character subject, emitted without `--verbose`. Dropped search results are logged with the same fields at INFO, shown only under `--verbose`. |
| §4 Run each model through its provider's harness (Claude Code 2.1.278/2.1.280, Codex CLI 0.155.1, Gemini CLI 0.60.0, Muse Code 1.3.0) | cannot match (this preset) / other release (`codex_hle_tools`) | This preset runs OpenCode 1.17.11 (binary digest checked in the sandbox and at image build) for every model, with OpenCode's own system prompt ahead of the instruction. Of the presets that run this setup on other harnesses, only `codex_hle_tools` runs one upstream used, at Codex CLI 0.144.4 where upstream ran 0.155.1. The harness mapping below lists both sides. |
| `run_model_predictions.py`: `SYSTEM_PROMPT` verbatim | matched (text) / cannot match (placement) | The text is byte-exact (tested). Upstream sends it as the system message with the bare question as the user message; here it follows the question in one user message behind OpenCode's native prompt. Upstream's with-tools runs went through vendor CLIs whose prompt delivery is undocumented, so no placement is provably theirs; this one is stated. |
| `run_judge_results.py`: `JUDGE_PROMPT`, structured `correct: yes\|no` | matched (criteria) / cannot match (parse) | `benchmarks/hle/prompts/judge.txt` carries the same criteria with three label renames (`Judgement:`, `Reasoning:`, `Confidence:`), upstream's `0\|\%\|` / `100\|\%\|` spelled `0%` / `100%`, and one blank line fewer; the verdict is the last `Judgement: yes\|no` label in free text, case-insensitive, not a schema-enforced field. |
| Judge model `o3-mini-2025-01-31` | cannot match (snapshot) | Compose `judge_openai.yaml` (every documented run line does); the gateway stopped serving o3-mini on 2026-11-28, so `HLE_DIAMOND_JUDGE_MODEL` defaults to the gateway alias `openai/openai/gpt-5.6-luna` at medium effort (the Artificial Analysis answer matcher), whose served snapshot is neither pinned nor echoed. Record alias, effort and run date. On 6,799 stored judge prompts from real rollouts its verdict matched o3-mini's on 98.2 % (2026-10-27, `azure/` route; Judge agreement on gold). Without the override the policy grades itself. |
| Judge call: `max_completion_tokens=4096`, one user message, no system message; `[question]` is `question['question']` | matched (this preset) | `judge_responses_create_params.max_output_tokens: 4096`, `judge_system_message: ""`, and `question_extract_regex` cuts the folded instruction so the judge sees the bare question. A reply cut off by the cap gives no grade, with or without a label before the cut: the row is masked as `judge_unparseable`, left out of `mean/reward` and judged again from the saved answer (Scoring); only a cut with zero output tokens scores 0. Upstream's structured parse raises on a length finish, so the row stays unjudged (wrong in that pass) until the judge is rerun. Until it is judged again, the row is out of Gym's denominator and counted wrong in upstream's. With the default judge no reply was cut in 1,250 capped calls, the largest at 3,254 tokens (Judge agreement on gold). |
| `[response]` is the model's whole completion | harness analogue | The last assistant message of the OpenCode session (upstream does not say what text was judged for the CLI harnesses). |
| Confidence extracted by the judge; calibration error reported | cannot match | Not computed; `reward` is the accuracy only. |
| Accuracy over every question (`n` = all rows; a failed call counts as wrong); Wald 95 % half-width | matched when every row is scored / own interval | Upstream reruns failed calls and divides by all questions; here resume the run until every row is scored and report `coverage/scored` / 1000. `++count_missing_rollouts_as_zero=true` imputes only rollouts that left no row: a failed session rollout is a failures-sidecar row (`environment_server_failed` or the agent's failure kind, not `agent_run_error`), stays out of `mean/reward` and shows under `coverage/failed/<class>`. Gym's reward profile emits its own confidence interval, not upstream's Wald half-width. |
| HLE-Diamond: 1,000 questions, 272 with an image | harness analogue (`opencode_hle_tools_full`, run 2026-11-18 on local Docker) / cannot match (`opencode_hle_tools`) | `opencode_hle_tools_full` runs all 1000 rows on this agent with the dataset's bytes and no `detail`, but not with upstream's `[text, image_url]` content: OpenCode routes the staged file through its Read tool, so the model's first message carries two synthetic text parts, the image and the staged path ahead of the question text (Image questions through OpenCode). A vision-capable policy model is required. `opencode_hle_tools` runs the 728 text rows: report 728/1000 next to every number from it. |
| No temperature sent | matched | The preset and its chain set none; OpenCode forwards one only when the request carries it. On `vllm_model`, confirm `sampling_overrides` carry none. |
| Output budget (no with-tools figure; `>= 8192` recommended for reasoning models) | matched where stated | 32,768 output tokens per call in a 229,376 context, 14,400 s run budget, OpenCode's default step cap and compaction. |
| "All models are evaluated with reasoning high" | matched (OpenAI-style) / cannot assert (Claude via gateway) | `++policy_model.responses_api_models.<model>.extra_body.reasoning_effort=high` on the run line; check it in the run's `*_resolved_config.yaml`, not in the model-call capture, which records OpenCode's request before the model server adds `extra_body` (Reading sandboxed results > Confirm effort); Claude models through this gateway ignore the parameter. |
| One prediction per question, no repeats | matched | `num_repeats: 1`, `--num-repeats 1`. |
| Single judge pass; correct iff `yes` | matched | `check_twice_swap: false`, `use_per_record_regex: false`; the last label decides. |

Harness mapping for §4, from the agents Gym has today:

| Upstream harness | Gym status |
| --- | --- |
| Claude Code 2.1.278 / 2.1.280 | `responses_api_agents/claude_code_agent` pins an exact version but rejects `network_access: model_and_tools` and remote MCP tool grants, so it cannot carry `web_tools`: adapter change needed before a preset. |
| Codex CLI 0.155.1 | `hle_diamond/codex_hle_tools` runs `responses_api_agents/codex_agent` with the `web_tools` grant under `model_and_tools`, at Codex CLI 0.144.4, the release `codex_agent` pins and tests, baked into the `codex` target of the reference image (a restricted sandbox cannot download it). The release is not upstream's: no run at 0.155.1 is recorded here, and that release is outside the adapter's tested version. |
| Gemini CLI 0.60.0 | no Gym agent. |
| Muse Code 1.3.0 | no Gym agent. |

The presets that run this setup, by harness. Only the Codex row is a harness upstream ran, and at another
release; a number from any other row is a number on a harness upstream did not use:

| Preset | Gym agent | Release run here | Release upstream ran | Reference image target |
| --- | --- | --- | --- | --- |
| `opencode_hle_tools`, `opencode_hle_tools_full` | `opencode_agent` | OpenCode 1.17.11 | not an upstream harness | default (`runtime`), binary in the image |
| `opencode2_hle_tools` | `opencode_agent` | OpenCode 2.3.2 | not an upstream harness | `opencode2`, binary in the image |
| `pi_hle_tools` | `pi_agent` | Pi 1.5.2 | not an upstream harness | `pi`, Pi and a private Node in the image |
| `hermes_hle_tools` | `hermes_agent` | Hermes v0.23.2 | not an upstream harness | `bare`; the Agent Server uploads Hermes's runtime |
| `codex_hle_tools` | `codex_agent` | Codex CLI 0.144.4 | Codex CLI 0.155.1 | `codex`, the CLI and a private Node in the image |
| `openclaw_hle_tools` | `openclaw_agent` | OpenClaw 2026.11.5 | not an upstream harness | `bare`; the Agent Server uploads OpenClaw's runtime |

Each release is the one the preset or its agent's configuration pins (`opencode_version`, `pi_version`,
`codex_version`, `openclaw_version`, and the Hermes source pinned in `hermes_agent`'s `pyproject.toml`).

Two residual differences from upstream's wrapper remain in every row of the fidelity table and on every
preset above, which all use the same `web_tools` server; a with-tools number from any of them should state
both:

- Backend: the protocol names no search or extraction provider, and this server uses Tavily (`/search`
  at `max_results: 20`, `search_depth: advanced`; `/extract` in Markdown). Which pages a query
  surfaces, their ranking and the page-to-Markdown rendering are therefore Tavily's, and a query longer
  than 400 characters (Tavily's limit) is refused ("The query is longer than 400 characters.") before the blocklist check, a refusal
  upstream's protocol does not have.
- Sandbox-seeded sessions: `/seed_session` is unauthenticated and `network_access: model_and_tools`
  admits the tool-server host, so a process in the sandbox can `POST /seed_session` for a fresh
  session with a question of its choice and search from it without the span rule applying to the
  real question. The server refuses re-seeding an existing session (HTTP 409), which does not cover a
  new one or one its session cap has forgotten, and the session and MCP-token signing key derives from
  public config. Closing it needs an
  authenticated seed channel; tracking issue: NVIDIA-NeMo/Gym#5845. Until then the span rule binds a
  cooperative harness, not the sandboxed model.

**Pilot evidence, relay harness only.** The one pilot of this preset (2026-10-26, 5 text rows, GPT-6
Astra, judge o3-mini, local Docker with host networking and `++use_absolute_ip=false`, egress
unrestricted; comparison infrastructure only) ran the preset as it then was, `opencode_sandboxed_agent`
behind the `legacy_agent` relay on the science image: exit 0, 5/5 rows scored (3 correct), 4/5 rows made
tool calls, among them two `web_search` calls that returned 20 and 16 results with no Tavily error; all 14
captured OpenCode requests carried `reasoning_effort: high` (OpenCode's own option on that harness) and
offered exactly `hle_tools_web_search` and `hle_tools_web_fetch` (the tool server was then named
`hle_tools`; it is `web_tools` now) as MCP tools next to OpenCode's native
file and shell tools. A manual `web_search` through the server's MCP endpoint, in a session seeded with a
real question and quoting ten consecutive words of it, was refused with the span message and logged
as `family=question_span rule='8 consecutive words of the question' where=query subject='8 words'`; a
manual `web_fetch` of a Hugging Face dataset page was refused as a blocked site. The server-side
checks hold on the session harness (the server's tests cover the episode seed and the MCP grant), but
that pilot ran another harness on another image with open egress, so its 3/5 says nothing about this
preset. The pilot below ran it on the session harness and the reference image, on local Docker with open
egress, and differed from the preset as committed in two ways: the model read the local-Docker note in
place of the preset's own, and each row had 2,400 s and 120 OpenCode steps (the preset: 14,400 s, no step
cap). The only OpenSandbox run is one row (OpenSandbox cell runs).

**Acknowledged Docker pilot, 2026-11-18** (the acknowledged command of Sandboxed presets on a local Docker
host with `--model-type litellm_model`, GPT-6 Astra `azure/openai/gpt-6-astra` with `reasoning_effort: high`
in the model server's `extra_body`, judge `azure/openai/o3-mini` through `judge_openai.yaml`, Docker
`network: host`, run timeout 2,400 s and 120 OpenCode steps per row, one repeat, concurrency 16; label:
local Docker; egress not restricted; comparison infrastructure only). `hle_diamond/opencode_hle_tools`
over the 728 text rows: **624/728 = 85.7 %** (knowledge 325/381, reasoning 299/347), 728/728 scored, two
rows at the timeout. The 272 image rows through the same composition with the dataset swapped for the
`has_image` rows of the full set (what `opencode_hle_tools_full` declares): **203/272 = 74.6 %**
(reasoning 125/153, knowledge 78/119), 272/272 scored after one `--resume` for a row whose OpenCode
process exited; every first policy call carried the image as described above. Composed over all 1,000
questions, two runs of one configuration: **827/1000 = 82.7 %** against the published 82.9 % for GPT-6
Astra with tools (knowledge 403/500 = 80.6 %, reasoning 424/500 = 84.8 %). Captured tool calls were
`hle_tools_web_search` and `hle_tools_web_fetch` plus OpenCode's native tools, `bash` among them. Every
agent turn (7,164 requests; the 130 context-compaction requests carry OpenCode's summarisation prompt and
no note) carried the local-Docker note, which tells the model "Direct internet access from this machine
is NOT restricted", in place of the preset's own; SageMath, Lean and `/opt/science` were in none. 48 of
the 1,000 rows end with the agent asking the user a question instead of an `Answer:` line, as an
interactive coding agent does when it cannot verify; upstream's protocol adds no nudge and neither does
this preset. One run, one repeat, no confidence interval, open egress: a comparison, not a reproduction
(Reference preset > OpenSandbox gate).

**What the open egress let through** (two independent audits of the pilot's saved tool calls, which agree
to within a few rows). The image ships `requests` and nothing stopped `bash` from reaching the web, so the
pilot is not a result of the two tools alone. 134 to 137 of the 1,000 rows attempted a network call from
`bash`. 102 rows fetched web content directly with `requests` or `urllib` (both audits; 109 in either), and
they scored 68/102 = 66.7 % against 759/898 = 84.5 % for the rest. 57 rows installed packages (56 with
`pip`, 12 with `apt`; the audits counted 51 and 55, each missing some quiet installs), which upstream's
protocol forbids. 10 rows fetched a chess engine (Stockfish or Fairy-Stockfish: 5 through GitHub's release
API, one of which downloaded and ran the release binary, and 8 as the Debian package), one GNU Go and one
a Lean 4.24.0 toolchain, which it forbids as chess engines and specialist solvers. At least 12 rows
reached hosts the blocklist refuses, all `github.com` or `githubusercontent.com` (engine releases, word
lists, fonts, one repository README, and the Lean toolchain through a redirect; redirects were not
otherwise tracked); no URL or command matched a benchmark-leak rule. Under OpenSandbox's deny-all policy
none of these calls leaves the sandbox. Separately, OpenCode hid long tool replies from the model (fidelity table, `web_fetch`
row): 356 of 2,115 `web_fetch` replies in 210 rows, and 52 of 7,521 `web_search` replies in 26 rows,
arrived as an empty preview and a saved-file path. That is every page the server cut at 60,000 characters
and at least 46 shorter ones; the model recovered more than the first 2,000 characters of 39 of the 356,
through `bash`. Rows with a hidden fetch scored 166/210 = 79.0 % against 661/790 = 83.7 % for the rest.

The pilot ran before the tool server was renamed from `hle_tools` to `web_tools`: the model saw the tools
as `hle_tools_web_search` and `hle_tools_web_fetch`, and a refusal began "Refused by the HLE web-tool
policy" (the local-Docker note names no tool). The names and the refusal text no longer mention the
benchmark; nothing else changed, and the pilot was not rerun under the new names. A one-row run after
the rename (2026-11-20, same composition) offered `web_tools_web_search` and `web_tools_web_fetch` in
every policy request, with no `hle` string in any of them.

**Judge settings, paired regrade, 2026-11-18** (`gym eval reverify` over the pilot's 1,000 saved rollouts:
same completions, same row ids, same judge `azure/openai/o3-mini`, no policy call). Two judge settings
differ from the ones this preset had on main before this change: `question_extract_regex` (the bare
question) and `max_output_tokens: 4096`. The earlier settings are applied here to all 1,000 rows; the
preset then covered the 728 text rows. Three passes:

| Judge settings | Correct of 1,000 | Text | Image | Knowledge | Reasoning | `no_verdict` | Largest judge output |
|---|---|---|---|---|---|---|---|
| this preset, the pilot's own verdicts | 827 | 624/728 | 203/272 | 403/500 | 424/500 | 0 | 1,914 tokens |
| this preset, regraded | 826 | 625/728 | 201/272 | 401/500 | 425/500 | 0 | 2,153 tokens |
| earlier: whole user message, no cap | 824 | 623/728 | 201/272 | 402/500 | 422/500 | 18 | 4,702 tokens |

Each pass made 999 judge calls; the remaining row has an empty final answer and scores 0 without one. The
two passes under this preset's settings saw identical judge inputs and disagree on 7 rows (3 correct only
in the regrade, 4 only in the pilot): one sample of o3-mini's run-to-run noise on this set, and the scale
for reading the third row. The earlier settings differ from the pilot's verdicts on 13 rows (8 that they
score 0 and the pilot 1, 5 the reverse) and from the regrade on 16 (9 and 7). Six of those 8, and of
those 9, are the same rows with one cause: the judge read the answer-format instruction folded after the
question (`prompts/opencode.yaml`; on the image rows, the prepared dataset) as part of `[question]`,
replied in that format (`Answer: yes`, no `Judgement:` line) and was scored 0 as `no_verdict` on an
answer it had called correct (such a reply masks the row now, Scoring). All 18 `no_verdict` calls are
that failure (6 `Answer: yes`, 9
`Answer: no`, 3 `Answer: None`; the 12 without a yes score 0 in every pass); the bare question removes
it, 0 of 999 in both passes. That leaves 7 and 10 differing rows, comparable to the 7 between the two
same-settings passes; 5 rows differ from both of those passes (2 down, 3 up), each a borderline
equivalence call under a normal `Judgement:` line, none decided on format. The cap changed no verdict:
no judge call under this preset's settings came within 1,900 tokens of it and none ended incomplete. One
uncapped call spent 4,702 tokens (4,480 of reasoning) on a row all three passes score correct, so a
cut-off reply is possible under the cap, as it is upstream, and was not observed (the handling differed
when this regrade ran: the reply was scored at once here, where upstream leaves the row unjudged until a
rerun; a cut reply masks the row now and it is judged again, Scoring). The earlier settings
have one pass, so the 2- to 3-row difference in the totals is not itself significant; the `no_verdict`
mechanism is. Every other OpenCode and Pi preset (session, full and legacy) leaves
`question_extract_regex` unset and sends the judge the same folded message as the third row.

### Upstream web tools on Pi (`pi_hle_tools`)

`hle_diamond/pi_hle_tools` runs the `opencode_hle_tools` setup on Pi, so one setup can be compared across two
harnesses. A test holds everything that is not the harness equal between the two presets:

- **Tool server:** the same `web_tools` instance of `resources_servers/hle_web_tools` (`web_search` and
  `web_fetch` behind upstream's blocklist), granted through the agent's `tool_servers`.
- **Egress:** `network_access: model_and_tools`, enforced only by the OpenSandbox provider.
- **Judge:** the bare question (`question_extract_regex`) and the 4096-token output cap.
- **Environment note:** the same text. Pi shows granted MCP tools as `<grant>_<tool>`, as OpenCode does, so
  the model sees `web_tools_web_search` and `web_tools_web_fetch` on both.

What differs:

- **Harness:** `pi_agent` at the release the `offline_science` profile pins, with Pi's own tools (`read`,
  `bash`, `edit`, `write`) and Pi's own system prompt ahead of the note.
- **Image:** the `pi` target of the reference image (`docker build --target pi`, selected with
  `PI_REFERENCE_SANDBOX_IMAGE`). It adds Pi and a private Node under `/opt` to upstream's Python environment.
  Node is not on `PATH`, but it is in the sandbox, which upstream's environment is not: state this next to
  every number.
- **Rows:** the 728 text rows. There is no full-set Pi variant yet.

Two limits are the same as on `opencode_hle_tools` but no test holds them equal:

- **Tool-call timeout:** 300 s for each call to a granted tool. `opencode_hle_tools` sets it
  (`mcp_tool_timeout_seconds: 300`); here it is `pi_agent`'s default for `sandbox_mcp_timeout_seconds`.
- **Sandbox lifetime:** `ttl_s: 16200` from the `offline_science` profile, which is the 1,200 s ready wait
  plus `pi_agent`'s default 600 s for setup plus the 14,400 s run budget.

The agent is `hle_diamond_pi_reference_agent`, renamed for the reason the reference preset gives:
`sandbox_docker_local.yaml` refuses it unless `HLE_DIAMOND_ACK_UNRESTRICTED_EGRESS=egress-not-restricted`
is exported.

**Evidence so far (2026-11-26):** a 2-row run on local Docker with open egress, host networking and a
1,800 s run budget in place of the preset's 14,400 s (GPT-6 Astra, `high` effort requested on the model
server, judge `azure/openai/o3-mini`). Both rows completed and were judged. Each of the 9 captured policy
calls offered exactly `read`, `bash`, `edit`, `write`, `web_tools_web_search` and `web_tools_web_fetch`
(the capture files also hold the 2 judge calls, which are not counted); the
rows made 1 and 4 `web_search` calls and no `web_fetch` call. This shows the preset runs; it is not a
score. The captures do not show whether the effort reached the model (Prompting > Reasoning effort).
One row has also run on an OpenSandbox cell
(OpenSandbox cell runs). A reply at the 60,000-character cap reaches the model whole
(Long `web_fetch` replies). Not yet shown: the image rows.

### Upstream web tools on Hermes (`hermes_hle_tools`)

`hle_diamond/hermes_hle_tools` runs the same setup on Hermes. A test holds the tool server, the judge
settings and the server hosts equal to `opencode_hle_tools`, and the note equal apart from the tool names.

What differs:

- **Harness:** `hermes_agent` at Hermes v0.23.2 (commit `ae2a81ccc00e`), the source its `pyproject.toml`
  pins; the preset sets no `hermes_version`. Only Hermes's `terminal` and `file` toolsets are enabled, so
  its own web, browser, code-execution and delegation tools are off and `web_tools` is the only route to
  the web.
- **Tool names:** Hermes shows granted MCP tools as `mcp__<grant>__<tool>`, so the note names
  `mcp__web_tools__web_search` and `mcp__web_tools__web_fetch`.
- **Image:** the `bare` target of the reference image (`docker build --target bare`, selected with
  `HERMES_REFERENCE_SANDBOX_IMAGE`): upstream's Python environment and no harness. The Agent Server builds
  Hermes's runtime on the Gym host and uploads it into each sandbox under `/tmp`. That runtime brings its
  own Python and dependencies, which upstream's environment does not have: state this next to every number.
- **Sampling:** the preset sets `temperature: null`, so Gym sends none, as on the other presets
  (`hermes_agent.yaml` defaults to 1.0).
- **Tool results:** Hermes wraps each MCP result in an `<untrusted_tool_result>` notice before the model
  reads it, and by its own rule moves a result above 50,000 characters to a file. A `web_fetch` page at the
  60,000-character cap is therefore not read inline, and neither is a shorter reply above 50,000
  characters; two runs showed it (Evidence so far, below; Long `web_fetch` replies).
- **Tool-call timeout:** `hermes_agent` has no setting for it and writes none into Hermes's configuration,
  so Hermes's own default applies: 300 s for each MCP tool call at the pinned commit
  (`_DEFAULT_TOOL_TIMEOUT` in `tools/mcp_tool_common.py`). That equals the 300 s `opencode_hle_tools`
  sets. It is read from Hermes's source, not measured in a run.
- **Sandbox lifetime:** the preset sets `ttl_s: 17400`, which is the 1,200 s ready wait plus the 1,800 s
  allowed for installing the runtime plus the 14,400 s run budget. Left unset, `hermes_agent` derives
  installation plus run budget plus 600 s (16,800 s here), which is 600 s short when the ready wait takes
  its full 1,200 s.
- **Rows:** the 728 text rows.

The agent is `hle_diamond_hermes_reference_agent`; `sandbox_docker_local.yaml` refuses it unless
`HLE_DIAMOND_ACK_UNRESTRICTED_EGRESS=egress-not-restricted` is exported.

**Evidence so far (2026-11-26):** a 2-row run on local Docker with open egress, host networking and a
1,800 s run budget in place of the preset's 14,400 s (GPT-6 Astra, `high` effort requested on the model
server, judge `azure/openai/o3-mini`). Both rows completed and were judged.
The 12 captured policy calls offered `terminal`, `process_manage`, `read_file`, `write_file`, `patch`,
`search_files` and the two
`mcp__web_tools__*` tools, and carried no temperature (the capture files also hold the 2 judge calls,
which are not counted). The rows made 5 `web_search` and 2 `web_fetch`
calls. Both fetch results were above Hermes's 50,000-character limit (51,936 and 60,546 characters), so
Hermes moved each to a file and sent the model a 2,559-character preview; the model read one of the two
files through `terminal` and never read the other. This shows the preset
runs; it is not a score. One row has also run on an OpenSandbox cell
(OpenSandbox cell runs). Not yet shown: the image rows.

**Reasoning effort is not confirmed for Hermes.** The preset sets none and `hermes_agent` has no setting
for one. The captured policy calls (12 in the 2026-11-26 run, 7 in the 2026-12-01 long-reply run) are
chat-completions requests with no `reasoning_effort` or `reasoning` field, so Hermes sent none. Both runs
put `extra_body.reasoning_effort=high` on the policy model server, which merges it into each body Hermes
sends, after the point the capture records. A chat-completions response does not echo the effort, so the
captures show neither that the effort reached the endpoint nor that it did not.

### Upstream web tools on Codex (`codex_hle_tools`)

`hle_diamond/codex_hle_tools` runs the same setup on Codex. A test holds the tool server, the judge
settings and the server hosts equal to `opencode_hle_tools`, and the note equal apart from the tool names.

What differs:

- **Harness:** `codex_agent` at Codex CLI 0.144.4. Upstream ran Codex CLI 0.155.1, so the harness release
  differs from upstream's: state this next to every number. 0.144.4 is the release `codex_agent` pins
  (`configs/codex_agent.yaml`) and names as tested (`TESTED_CODEX_VERSION`); a sandbox session on any
  other release logs it as untested, because error classification and transcript parsing are validated
  on 0.144.4. The image's `codex` target installs that release from a lockfile. Codex sends the note as
  developer instructions.
- **Tool names:** Codex offers the grant as one namespace tool, `mcp__web_tools`, holding `web_search` and
  `web_fetch`; the note names them `mcp__web_tools__web_search` and `mcp__web_tools__web_fetch`.
- **Image:** the `codex` target of the reference image (`docker build --target codex`, selected with
  `CODEX_REFERENCE_SANDBOX_IMAGE`): upstream's Python environment plus the Codex CLI and a private Node
  under `/opt/codex-runtime`, off `PATH`. A sandbox limited to the model and tool servers cannot download
  Codex, so the image carries it.
- **Codex's own tools:** the model is also offered `exec_command`, `write_stdin`, `update_plan`,
  `view_image`, goal tools, `request_user_input` and MCP resource tools, which upstream's setup does not
  have.
- **Tool-call timeout:** `mcp_tool_timeout_seconds: 300`, as on `opencode_hle_tools`. It is also the
  default of the pinned CLI.
- **Sandbox lifetime:** `ttl_s: 17400`. The lifetime starts when the seed asks for the sandbox, and every
  step `codex_agent` sets a timeout on is reserved at that timeout: 1,200 s for the ready wait, 30 s to
  create the workdir, and `codex_agent`'s default 600 s for a setup command twice, once to prepare the
  session directory and once to check the runtime's version (the runtime is in the image, so setup
  installs nothing). Then come the 14,400 s run budget and 270 s for what follows a run that uses all of
  it: 90 s for the supervisor to stop Codex and write its receipt, and 60 s each to confirm the stop, to
  confirm a rollout stop and to collect the transcript the row is graded on. That is 17,100 s. The other
  300 s are a margin, not a bound, for what the adapter sets no timeout on: its two uploads, the
  provider's poll for a finished command and the hop from the seed to the activation. A test runs the
  seed with every step at its timeout and holds the lifetime to the 17,100 s; no run at the full budget
  has checked it. Not reserved: a create that takes the provider longer than 1,200 s (Agent sessions >
  Sandbox, Known limit) and a wait for one of the agent's `concurrency` slots, which comes before the
  run budget starts.
- **Rows:** the 728 text rows.

The agent is `hle_diamond_codex_reference_agent`; `sandbox_docker_local.yaml` refuses it unless
`HLE_DIAMOND_ACK_UNRESTRICTED_EGRESS=egress-not-restricted` is exported.

**Evidence so far (2026-11-30):** a 2-row run on local Docker with open egress, host networking and a
1,800 s run budget in place of the preset's 14,400 s (GPT-6 Astra, `high` effort requested on the model
server and reported by every response, judge `openai/openai/gpt-5.6-luna` at `medium`). Both rows
completed and were judged. The rows
made 3 `web_search` and 1 `web_fetch` calls through the namespace tool, and 5 `exec_command` calls. The
capture files hold 12 policy calls and the 2 judge calls. This
shows the preset runs; it is not a score. One row has also run on an OpenSandbox cell
(OpenSandbox cell runs). Codex cut every web tool reply of this run, the 3 `web_search` results and the
fetched page, to between 11,383 and 11,673 characters, keeping the start and the end. It cuts a reply at
the 60,000-character cap the same way, to 12,020 characters (Long `web_fetch` replies). Not yet shown: the
image rows.

**Reasoning effort, confirmed in the captured calls.** The preset sets no `reasoning_effort`: `codex_agent`
refuses one in a sandbox session unless `model_server_forwards_reasoning_effort` is set. In the captured
policy calls (12 in the 2026-11-30 run, 4 in the 2026-12-01 long-reply run) Codex's own request carried
`reasoning: null`, and every response reported `reasoning.effort: high`. The effort therefore came from
`extra_body.reasoning_effort=high` on the policy model server, not from Codex. This is confirmed for
`litellm_model` with GPT-6 Astra only.

### Upstream web tools on OpenClaw (`openclaw_hle_tools`)

`hle_diamond/openclaw_hle_tools` runs the same setup on OpenClaw. The same test holds the tool server, the
judge settings and the server hosts equal to `opencode_hle_tools`, and the note equal apart from the tool
names.

What differs:

- **Harness:** `openclaw_agent` at OpenClaw 2026.11.5, the release `configs/openclaw_agent.yaml` pins.
  OpenClaw prepends the note to the user message instead of sending a system message.
- **Tool names:** OpenClaw shows granted MCP tools as `<grant>__<tool>`, so the note names
  `web_tools__web_search` and `web_tools__web_fetch`.
- **Image:** the `bare` target of the reference image, as on Hermes (selected with
  `OPENCLAW_REFERENCE_SANDBOX_IMAGE`). `sandbox_runtime_upload: true` makes the Agent Server prepare
  OpenClaw's runtime (a pinned Node and the `openclaw` package) on the Gym host and upload it into each
  sandbox under `/tmp`.
- **Model-call deadline:** `model_timeout_seconds` equals the run budget, because OpenClaw applies it to
  each model call and a long reasoning call can exceed the 600 s default.
- **Tool-call timeout, a workaround:** the preset leaves `mcp_tool_timeout_seconds` unset, so OpenClaw's
  own default applies: 60 s for each MCP request (`DEFAULT_REQUEST_TIMEOUT_MS` in the 2026.11.5 package).
  The other five `*_hle_tools` presets and `opencode_hle_tools_full` allow 300 s for each tool call. The
  tool server allows each of its
  backend requests 60 s (`http_timeout_s`), so a slow `web_search` or `web_fetch` can be cut on OpenClaw
  and not on the others; how often that happens was not measured.
  The cause is a defect in `openclaw_agent`, which this change does not fix. It is reported as
  [#7099](https://github.com/NVIDIA-NeMo/Gym/issues/7099), which reproduces the rejection with the OpenClaw
  binary.
  The adapter writes the setting as a `timeout` key, and the `mcp.servers` schema of OpenClaw 2026.11.5
  rejects that key (`Unrecognized key: "timeout"`); its key is `requestTimeoutMs`, in milliseconds. The
  rejection is confirmed in the package's config schema, read from the 2026.11.5 package and not run:
  `McpServerSchema` declares `requestTimeoutMs` and reports that issue for a `timeout` key. Two
  local runs on 2026-11-28 failed with "Required Gym MCP tools could not be initialized: web_tools: exit 1".
  Their logs do not record the setting, so that the rejected key caused those two failures is inferred; the
  next run, whose recorded configuration has no `mcp_tool_timeout_seconds`, got past tool start-up. A test
  keeps the setting unset. When the adapter is fixed, set 300 here and delete that assertion.
- **Sandbox lifetime:** `ttl_s: 17400`, which is the 1,200 s ready wait plus the 1,800 s allowed for
  uploading the runtime plus the 14,400 s run budget.
- **Rows:** the 728 text rows.

The agent is `hle_diamond_openclaw_reference_agent`; `sandbox_docker_local.yaml` refuses it unless
`HLE_DIAMOND_ACK_UNRESTRICTED_EGRESS=egress-not-restricted` is exported.

**Evidence so far (2026-11-30):** a 1-row run on local Docker with open egress, host networking and a
1,800 s run budget in place of the preset's 14,400 s, `model_timeout_seconds` lowered with it (GPT-6
Astra, `high` effort requested on the model server, judge `openai/openai/gpt-5.6-luna` at `medium`). The
row completed and was judged. The 5 captured policy calls offered `apply_patch`, `edit`, `exec`,
`process`, `read`, `write` and the two `web_tools__*`
tools (the capture file also holds the row's judge call, which is not counted); the row made 5
`web_search` and 3 `exec` calls and no `web_fetch` call. This shows the preset runs;
it is not a score. One row has also run on an OpenSandbox cell
(OpenSandbox cell runs). A reply at the 60,000-character cap reaches the model whole
(Long `web_fetch` replies). Not yet shown: the image rows.

**Reasoning effort is not confirmed for OpenClaw.** The preset leaves `thinking` at `openclaw_agent`'s
default, `off`. The 5 captured policy calls of the 2026-11-30 run are chat-completions requests with no
`reasoning_effort` or `reasoning` field, so OpenClaw sent none. The run put
`extra_body.reasoning_effort=high` on the policy model server, which merges it into each body OpenClaw
sends, after the point the capture records. A chat-completions response does not echo the effort, so the
captures show neither that the effort reached the endpoint nor that it did not. Whether `thinking: high`
would make OpenClaw send an effort to this provider was not tried.

### Upstream web tools on OpenCode 2 (`opencode2_hle_tools`)

`hle_diamond/opencode2_hle_tools` is `opencode_hle_tools` on the OpenCode 2 release that `opencode_agent`
pins (2.3.2), in the `opencode2` target of the reference image (`docker build --target opencode2`,
selected with `OPENCODE2_REFERENCE_SANDBOX_IMAGE`). A test holds every other setting equal to
`opencode_hle_tools`: the preset changes the release, the binary's path and digest, and the image. It
declares no dataset and runs `opencode_hle_tools`'s, taskset included (`hle_diamond/text/with_tools`), so it is
selectable with `--benchmark` and not listed, and it runs on the same agent, so `sandbox_docker_local.yaml` refuses it without the acknowledgement.

What differs for the model: OpenCode 2 names its shell tool `shell` and offers `question` and `skill`
tools that OpenCode 1 does not. The granted tools keep the names `web_tools_web_search` and
`web_tools_web_fetch`, so the note is unchanged.

The tool-call timeout (`mcp_tool_timeout_seconds: 300`) and the sandbox lifetime (`ttl_s: 16200`: the
1,200 s ready wait plus `opencode_agent`'s default 600 s for setup plus the 14,400 s run budget) are
`opencode_hle_tools`' own, inherited unchanged.

**Evidence so far (2026-11-26):** a 2-row run on local Docker with open egress, host networking and a
1,800 s run budget in place of the preset's 14,400 s (GPT-6 Astra, `high` effort requested on the model
server, judge `azure/openai/o3-mini`). Both rows completed and were judged. Each of the 8 captured policy
calls offered `edit`, `glob`, `grep`, `question`, `read`, `shell`, `skill`, `write` and the two
`web_tools_*` tools (the capture files also hold the 2 judge calls, which are not counted); one row made
a `web_search` call and neither a `web_fetch` call. This shows the preset runs; it
is not a score. The captures do not show whether the effort reached the model (Prompting > Reasoning
effort). One row has also run on an OpenSandbox cell
(OpenSandbox cell runs). OpenCode 2 shows the first 50 KiB of a reply at the
60,000-character cap and saves the rest to a file (Long `web_fetch` replies). Not yet shown: the image
rows, and what a call to the `skill` tool returns. Known limitations (`skill` and `question` on
`opencode2_hle_tools`) explains from OpenCode's source why the tool is offered despite `skill: deny`.

### OpenSandbox cell runs

One row of each of the six `*_hle_tools` presets has run on an OpenSandbox cell, where the provider
enforces `network_access: model_and_tools`; `opencode_hle_tools_full` has not run on one. These runs show
that each of the six starts, reaches the model and the web tools from inside the restricted sandbox, and
gets judged. They are not scores.

| Preset | Result | Tool calls in the row |
| --- | --- | --- |
| `pi_hle_tools` | completed, judged | 2 `web_search`, 3 `bash`, 1 `write` |
| `opencode_hle_tools` | completed, judged | 4 `web_search`, 1 `web_fetch`, 2 `bash`, 4 `todowrite` |
| `opencode2_hle_tools` | completed, judged | 4 `web_search`, 1 `web_fetch`, 2 `shell`, 1 `write` |
| `hermes_hle_tools` | completed, judged | 3 `web_search`, 2 `web_fetch`, 2 `terminal`, 1 `write_file` |
| `codex_hle_tools` | completed, judged | 3 `web_search`, 3 `exec_command`, 1 `update_plan` |
| `openclaw_hle_tools` | completed, judged | 4 `web_search`, 1 `web_fetch`, 3 `exec` |

All six rows ran on 2026-11-30 at one commit, `308acfacd3`. A rebase has since replaced that commit on
this branch with `9149f9ba21`, in which the six preset files are byte-identical. Since those rows, `ttl_s`
was set to 17,400 on Hermes (unset before) and OpenClaw (16,200 before), `mcp_tool_timeout_seconds` was
made an explicit `null` on OpenClaw, and the Codex preset dropped its 1,800 s install timeout
(`sandbox_install_timeout_seconds`, now `codex_agent`'s default 600 s). One row of each of those three
presets ran again on 2026-12-04 at commit `f5ec6efc73` with the same settings: each completed with no
failure row and was judged, the resolved lifetimes were 17,400 s (Hermes, OpenClaw) and 16,200 s (Codex),
and the Codex row ran on the image rebuilt that day for its package name. Codex's `ttl_s` was raised to
17,400 after those reruns (its section); no row has run with that value, and only a unit test covers it.
The table shows the 2026-11-30 rows. With a 1,800 s run budget these reruns show that the presets start
and finish with the values they had on 2026-12-04, not that a full-budget run fits inside the lifetime.
Common settings: GPT-6 Astra through `--model-type litellm_model` with `high` effort requested on the
model server (`extra_body.reasoning_effort=high`), `judge_openai.yaml` with its default judge
(`openai/openai/gpt-5.6-luna` at `medium`), `--limit 1`, each image pulled by digest from a private
registry, a 1,800 s run budget in place of the
preset's 14,400 s, and Gym launched from a cluster node the cell can reach (`++default_host=<node IP>`).
A cell cannot connect back to a workstation behind the corporate network, so a run launched from one
fails at the tool server with a connect timeout.

Reasoning effort on these rows: `high` is the configured effort, set the same way on all six by the one
launch script. The effort that reached the model was not read from these rows' captures. Going by the
local runs of the same presets (Prompting > Reasoning effort), a capture could show it on the Codex row
only, where each response reports the effort: the Pi, OpenCode 1, OpenCode 2, Hermes and OpenClaw
harnesses send chat-completions requests with no effort, and the responses report none.

Egress check, 2026-11-26, same cell: inside a sandbox created with `network_access: model_and_tools`, a
direct fetch of a public site failed at name resolution, a connection to a raw public IP address on
port 443 timed out, and `web_search` through `web_tools` returned results.

The Pi, OpenCode 1, OpenCode 2 and Hermes rows had first run on 2026-11-26 with judge
`azure/openai/o3-mini`, also completed and judged; the table shows the reruns.

Not shown by these runs: any score, more than one row per preset, the image rows, `opencode_reference`
and the full-set presets.

### Long `web_fetch` replies

`web_fetch` returns at most 60,000 characters of a page and ends a cut page with
`[Content truncated at 60,000 characters; N characters omitted]`. Each harness then applies its own limit on
tool output, so the same reply does not reach the model the same way. Measured on 2026-12-01, one row per
preset on local Docker with open egress, host networking and a 1,800 s run budget in place of the presets'
14,400 s: the note told the model to fetch one page of about 503,000
characters, so the tool's reply was 61,742 characters with its JSON wrapper, and the captured policy calls
show what the model was sent (each capture file also holds the row's judge call, which is not a policy
call).

| Preset | What the model was sent for that reply | Rest of the reply |
| --- | --- | --- |
| `pi_hle_tools` | all 61,742 characters | nothing withheld |
| `openclaw_hle_tools` | all of it (61,761 characters in OpenClaw's wrapper) | nothing withheld |
| `opencode2_hle_tools` | the first 50 KiB (51,386 characters with the notice) | saved to a file the notice names |
| `codex_hle_tools` | 12,020 characters: the start and the end, the middle replaced by a "chars truncated" mark. Codex cut every other web tool reply the same way (below) | not kept anywhere |
| `hermes_hle_tools` | a 2,559-character preview | saved to a file the notice names |
| `opencode_hle_tools` (OpenCode 1) | none of it: a 318-character notice | saved to a file the notice names |

Where the reply went to a file, the model could read it with the harness's own file tools, and did: on
Hermes and OpenCode 2 it read the end of the file and quoted the tool's truncation mark correctly. On
OpenCode 1 the saved reply is one long line and `read` cuts a line at 2,000 characters, so the model saw
only the start of the page in this run and did not reach the end. On Codex the middle of the page is lost.

So a long page is fully visible to the model only on Pi and OpenClaw. On the other four presets a page
near the cap is partly or wholly out of the model's direct view, which upstream's setup does not do: state
this next to every with-tools number from those presets. One page, one row per preset, one model: the
sizes are each harness's rule, but how well a model recovers the hidden part was not measured.

In the same runs `web_search` replies of 33,252 to 42,842 characters reached the model whole on Pi,
OpenCode 1, OpenCode 2, Hermes and OpenClaw. On Codex no web tool reply did. In that row the `web_search`
reply arrived as 11,429 characters and the second fetch, a PDF whose reply was 24,603 characters on Pi, as
11,703, each with the same mark; the four web tool replies of the 2026-11-30 run arrived as 11,383 to
11,673 characters (`codex_hle_tools`). All 7 web tool replies of those two local Codex runs were cut to
between 11,383 and 12,020 characters, so Codex cuts an ordinary `web_search` result too, not only a page
near the cap: state this next to every with-tools number from `codex_hle_tools`. The shortest reply known
to be cut is that 24,603-character one, so the length at which the cut starts was not measured. Whether
Codex CLI 0.155.1, the release upstream ran, cuts replies the same way was not checked.

### Search exclusions

`search_exclusions.json` is generated, never hand-edited: `build_search_exclusions.py` maps the
upstream `docs/blocklist.json` at the revision pinned in the script (`UPSTREAM_COMMIT`, with the
snapshot's SHA-256 in `UPSTREAM_BLOCKLIST_SHA256`) onto Gym's format and unions it with
`benchmarks/hle/search_exclusions.json`, so the Diamond list is at least as strict as Gym's HLE list.
Gym's Tavily resource (`URLExclusionPolicy`) expresses two rule types, so two of upstream's seven rule
families are enforced in full, one is approximated and four are not enforced; the file holds 221
`domain` and 121 `url_substring` rules:

| Upstream family | Rules | Gym rule | Enforced |
| --- | --- | --- | --- |
| `domains` | 220 | `domain`: exact hostname or any subdomain | yes |
| `url_prefixes` | 66 | `url_substring`: case-insensitive substring of the URL, scheme and leading `www.` removed; a prefix becomes a substring, so at least as strict | yes |
| `serp_url_patterns` | 12 | 14 `url_substring` rules naming each engine's host and search path (`SERP_PATTERN_SUBSTRINGS`) | approximately (below) |
| `url_patterns` | 22 | none | no |
| `patterns_case_sensitive` | 4 | none | no |
| `answer_title_patterns` | 5 | none | no |
| `answer_title_allow_hosts` | 7 | none | no |

The unrepresented families are recorded by name and count under `unrepresented_upstream_rules` and
the approximation under `approximated_upstream_rules`, keys the parser ignores. The consequences make
the search presets a **weaker leakage policy than upstream's protocol**
(`docs/evaluation-with-tools.md`), and a with-tools number from them must be labelled as such:

- Only hostnames and URL substrings are inspected. No search query is refused (upstream refuses
  queries with a blocked `site:` domain or a long verbatim span of the question), and no result title,
  snippet or fetched Markdown is matched against the regex families (upstream rejects pages whose
  text matches `url_patterns` or `patterns_case_sensitive`, e.g. "Humanity's Last Exam" in several
  languages, `cais/hle`, specific arXiv ids and answer-key phrasing).
- Answer-key style titles (`answer_title_patterns`) are not filtered.
- Upstream's `url_patterns` block HLE dataset pages on any host (`cais/hle`, `hle-verified`, ...), so
  mirrors of Hugging Face are covered there; here a mirror passes unless a rule names it. A with-tools
  canary on 2026-11-20 found `huggingface.tw` (a mirror) serving `skylenage-ai/HLE-Verified`, and an
  agent read a gold answer from it. Gym's HLE list therefore blocks `huggingface.tw` and the dataset
  paths `cais/hle`, `skylenage-ai/hle-verified` and `llmcompe-team-watanabe/hle` on any host.
- The parser percent-decodes a URL and re-checks it, so a `url_substring` embedded in a proxy or
  archive link is caught; a `domain` rule applies to the outer hostname only, so an archive or
  proxy page that wraps a blocked host in its path passes unless a substring rule matches.
- Upstream blocks GitHub wholesale (`github.com`, `githubusercontent.com`, `gist.github.com`,
  `api.github.com`, `github.io`), and so does this list: the agent cannot fetch any GitHub page.

#### Search-engine result pages

Upstream's `serp_url_patterns` are twelve regexes anchored at the start of the scheme-less URL
(`^([a-z0-9-]+\.)*bing\.com/search`, ...). The generator approximates each by the `url_substring`
rules in `SERP_PATTERN_SUBSTRINGS`, keyed by the exact upstream regex so that a changed or new pattern
is reported and dropped rather than approximated silently: `google.com/search`,
`scholar.google.com/scholar`, `bing.com/search`, `duckduckgo.com/html`, `duckduckgo.com/lite`,
`duckduckgo.com/?q=`, `html.duckduckgo.com`, `search.yahoo.com/search`, `baidu.com/s?`, `yandex.`,
`startpage.com`, `search.brave.com/search`, `ecosia.org/search`, `mojeek.com/search`. With them
`find_in_page` and `scroll_page` refuse a result page (the pilot's "scroll DuckDuckGo as a search
engine" pattern) and a result page returned by `web_search` is dropped. Remaining differences:

- Narrower than upstream: Google and Google Scholar are blocked on `.com` only, where upstream
  matches every Google top-level domain (`google.co.uk/search`, `scholar.google.de/scholar?`, ...).
- Wider than upstream: `yandex.` blocks every Yandex host and path and any URL containing that text
  (a page titled "Yandex.Taxi", say), and `startpage.com` blocks the whole host, because a substring
  cannot express "any path ending in `/search`"; `scholar.google.com/scholar` also covers the longer
  Scholar paths upstream leaves alone (`/scholar_lookup`, `/scholar_case`). Like every
  `url_substring` rule, each of these matches anywhere in the URL, so `mybing.com/search` and a
  result-page URL embedded in another URL (`example.com/?u=google.com/search`) are blocked too.
  Other non-result pages of the engines are left alone (`google.com/maps`, `duckduckgo.com/about`).
- Not covered: result pages of engines upstream does not list, and anything fetched outside the
  Tavily tools (the egress gate above).

#### Provider-side cap on excluded domains

Tavily's `/search` accepts at most 150 `exclude_domains` and answers HTTP 400 ("Max 150 domains are
allowed") beyond that; this list has 221. The first `opencode_search` pilot (2026-10-16) sent every
domain, so all 14 `web_search` calls failed with `Tavily HTTP 400 after 1 attempts` (11 in the 9
exported rows, 3 in the stopped row's model-call capture) while `find_in_page`/`scroll_page` (Tavily
`/extract`, which takes no domain list) worked; Gym's HLE list has 10 domains and never reached the
limit. The Tavily resource now sends a capped subset:

- `tavily_exclude_domains_limit` (default 150, also the largest value the config accepts, since a
  longer list fails every search) bounds the provider-side list; `0` or `null` sends no
  `exclude_domains` at all. Whatever it is set to, the full `domain` and `url_substring` policy is
  enforced locally on every URL the agent requests and on every URL the provider returns, so the cap
  changes which results Tavily withholds before ranking, never which pages the agent can see.
- The subset is deterministic: the domains matching `tavily_exclude_domains_priority` first (default
  `huggingface.co`, `hf.co`, `lastexam.ai`, `agi.safe.ai`, `safe.ai`, `scale.com`, `*.scale.com`,
  `github.com`, `githubusercontent.com`, `archive.*`, in that order; matched case-insensitively
  against the normalised hostnames), then the rest in file order, cut at the limit. On this list that
  sends the 15 priority hosts and the next 135 in file order. Every priority host already sits inside
  the first 150 entries, so here the priority block only reorders: the 71 not sent are upstream's
  last 70 `domains` entries and `huggingface.tw` from Gym's HLE list. Upstream's 70 are 38 unlabelled
  hostnames (`mistraltms.it` ... `autoklarheit.de`; upstream's list carries no annotation or reason
  for any entry), the social networks (`instagram.com`, `facebook.com`, `x.com`, `reddit.com`,
  `tiktok.com`, `linkedin.com`, ...), `quora.com`, the StackExchange family, `autobenchaudit.com` and
  the jsDelivr CDN. A result from one of those is dropped locally, which costs the query a result slot
  but never shows the page.
- The server logs one warning per start naming the number of domains not sent (71 here).

Two `url_substring` rules inherited from `benchmarks/hle/search_exclusions.json`
(`openreview.net/pdf/<40 hex characters>.pdf`) carry OpenReview document ids. They are not secrets,
they pass the repository's secrets scan unaltered, and they are kept rather than widened to the
`openreview.net/pdf/` prefix so the list does not block more than upstream does.

Refresh procedure when upstream changes its blocklist: update `UPSTREAM_COMMIT` and
`UPSTREAM_BLOCKLIST_SHA256` together in `build_search_exclusions.py`, run
`python benchmarks/hle_diamond/build_search_exclusions.py --download`, review the diff of
`search_exclusions.json` (a rule family new to the generator is reported as a warning; a changed or
new `serp_url_patterns` regex is reported as dropped until `SERP_PATTERN_SUBSTRINGS` maps it), and run
`pytest tests/unit_tests/test_hle_diamond_search_exclusions.py`.

## Tests

```bash
pytest resources_servers/equivalence_llm_judge/tests/test_hle_diamond.py \
    resources_servers/tavily_search/tests/test_hle_diamond_search_exclusions.py \
    resources_servers/equivalence_llm_judge/tests/test_app.py \
    resources_servers/tavily_search/tests/test_search_policy.py \
    responses_api_agents/opencode_sandboxed_agent/tests/test_hle_reference_image.py \
    resources_servers/hle_web_tools/tests/test_app.py \
    responses_api_agents/opencode_sandboxed_agent/tests/test_app.py   # the image-attachment path of the adapter
```

## Licensing

Code: Apache 2.0.

`cais/hle-diamond` data: MIT, with the dataset card's request not to publicly share, re-upload or
redistribute it; the data is downloaded at run time and never committed. The prompt files in
`prompts/` reproduce the HLE authors' `SYSTEM_PROMPT` from
[`centerforaisafety/hle`](https://github.com/centerforaisafety/hle) (MIT) verbatim; the judge prompt
is reused from `benchmarks/hle/prompts/judge.txt`, adapted from the same harness.
