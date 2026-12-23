# BTF-3 open

[BTF-3 open](https://evals.futuresearch.ai/btf3-open) ("Bench to the Future 3, open", FutureSearch) is a forecasting
benchmark of 216 yes/no questions, posed 2026-04-29 to 2026-05-29, that have all resolved (67 YES, 149 NO). Each
question can research a frozen corpus of 252,327 openly licensed web pages, but sees only the pages captured in its
window: from 28 days before it was posed to the end of that day (UTC). Research runs offline, and the Brier score is
known at once.

| Entry | What the model gets |
|---|---|
| `btf3_open` | The reference agent's research prompt and tools: `search` (BM25 over the window's pages), `read_page` and `submit_forecast` |
| `btf3_open/closed_book` | The reference agent's no-research prompt, with `submit_forecast` only |

Upstream asks that every research score be reported next to the same model's closed-book score.

> **Evaluation only.** The BTF Evaluation Licence 1.0 forbids using the questions, resolutions, explanations or run
> files to train, fine-tune or distil a model, "including as reinforcement-learning tasks, reward signals or seeds for
> synthetic data". It allows sharing only in an access-controlled copy that carries the licence and keeps the canary
> string.
>
> - No BTF-3 open data is in this repository. Prepared rows and rollouts hold the questions and resolutions; each row
>   carries the canary line (`verifier_metadata.canary`), so rollouts keep it.
> - The `btf_forecast` Environment Server refuses to start when the run would record the policy's tokens for training
>   (token capture of the policy agent, or `return_token_id_information` on its model server). This is a best-effort
>   check of the configuration, not a control.

## Setup

1. Accept the access forms for
   [futuresearch-ai/BTF-3-open](https://huggingface.co/datasets/futuresearch-ai/BTF-3-open) and
   [futuresearch-ai/BTF-3-open-corpus](https://huggingface.co/datasets/futuresearch-ai/BTF-3-open-corpus). Hugging
   Face shares your username and email with FutureSearch.
2. Log in with `hf auth login`, or set `HF_TOKEN`. A fine-grained token needs "Read access to contents of all public
   gated repos you can access".
3. Prepare:

   ```bash
   gym eval prepare --benchmark btf3_open/closed_book   # the questions, about 1 MB
   gym eval prepare --benchmark btf3_open               # adds the page map (14 MB) and the corpus (7.6 GB)
   ```

   The research entry also builds the search index: about 5 GB of disk, up to 4 GB of memory and about five minutes. The
   Resources Server then uses 1 to 3.5 GB of memory.

   The release goes in `benchmarks/btf3_open/data/release/`, which git ignores. For a shared copy elsewhere, set
   `++prepare_script_args.release_dir=<folder>`; preparation and the Resources Server both read it. Keep the release's
   `.cache` folders in any copy: they record the downloaded revisions, which the server checks.
4. Run with your own model server config:

   ```bash
   gym eval run --benchmark btf3_open --config <model.yaml> --model-type vllm_model --split benchmark \
       --output results/btf3_open/<run>/rollouts.jsonl
   ```

   The research entry runs 20 questions at a time (`num_samples_in_parallel` in `config.yaml`; `--concurrency`
   overrides it). Each turn resends the conversation, pages included: GLM-5.3-Flash used about 1.2M input tokens per
   question. 216 questions at once exceeded a 10M tokens-per-minute provider limit, and 20 at a time stayed under it.

## Provenance

| What | Source | Licence |
|---|---|---|
| Questions | `futuresearch-ai/BTF-3-open` at `74aa70821044b15d3fc54dddcea0b3dd53c05a00` ("revision 3") | BTF Evaluation Licence 1.0 |
| Corpus | `futuresearch-ai/BTF-3-open-corpus` at `f39198ef87ed8a2ffbd7fad03b59cae17a0c5332` | Each page's own licence |
| Prompts, tools, window rule | [`futuresearch-btf`](https://github.com/futuresearch/futuresearch-btf) 0.5.4 (`fa11d70`), toolset 3, installed in the Resources Server's project | Apache-2.0 |

Preparation fails when the questions do not match the pin (216 binary questions, all resolved, 67 YES), or when the
pinned corpus still holds a page listed in the corpus's latest `removals.csv`. The corpus card asks users to honour
removals; when one lands, move the corpus pin. The Resources Server refuses a row whose release records another
revision, or none.

When you publish a result, the licence asks you to cite "Bench to the Future 3, open (BTF-3 open), FutureSearch" and
the revision of each dataset.

## Task contract

- **Prompt and tools.** Preparation renders each row with `futuresearch-btf` itself: `Release.prompt` for the system
  and user messages (today's date is the question's present date) and `schemas("openai-responses", toolset=3)` for the
  tools. The model never sees the resolution, which only `verifier_metadata` holds.
- **Tool calls.** The `btf3_open` Resources Server answers each call through upstream's `Release.call_tool`, so the
  window rule, the refusals and the text the model reads are upstream's. A tool the benchmark does not offer gets
  upstream's "unknown tool" refusal.
- **Turn rule.** The `btf_forecast` Environment Server follows upstream's reference agent
  (`futuresearch_btf.agent.run_question`). The model gets up to 30 turns, where a turn is one model call and its tool
  calls. A turn without a tool call gets the reference agent's nudge. Before the 30th turn the model is told "This is
  your last turn. Call submit_forecast now.", research is refused from then on, and the model gets two more turns. The
  episode ends at the first accepted forecast. The configs copy upstream's two messages, and
  `resources_servers/btf3_open/tests/test_tools.py` checks them against the installed package.
- **Session integrity.** Both configs set `require_run_token: true`, so only the run's own servers can call the episode
  routes (`/seed_session`, `/verify`, `/episode/end_research`, ...). A model's tool call carries no run token, so it
  cannot open another session, such as a research one in a closed-book episode.
- **Evidence.** Only the window's pages and the model's own knowledge. The tools never touch the live web, and the
  model endpoint is the only network access an episode needs.
- **Bounds.** 32 model calls and the model server's output-token limit. There is no per-question deadline beyond the
  Environment Server's episode timeout (6 hours by default).

Departures from the reference agent:
- Tool arguments that are not valid JSON get the simple agent's error text, not upstream's "arguments are not valid
  JSON: ...". Empty arguments are such an error here, where upstream reads them as `{}`. JSON `null` arguments run as
  `{}`, where upstream refuses them. NaN or infinity in `max_results` or `page` is read as the default, where upstream
  refuses it.
- Upstream stops at an accepted forecast in the middle of a turn. Here the rest of that turn's calls run, and the
  server refuses them.
- The agent does not run the tool calls of a reply the model server cut off. Each gets upstream's message for
  arguments that are not JSON, or a "cut off" refusal when its arguments are whole; upstream would run the latter.
  Neither counts as a search or a read.
- Model calls go through Gym's model server, which may replay earlier turns differently from upstream's LiteLLM loop:
  Gym's `vllm_model` sends earlier reasoning back by default. A run with GLM-5.3-Flash matched upstream's agent all
  the same (see "Reference runs").

## Scoring

Grading is programmatic (path A: `observe_programmatic_grading`, no judge). A question's score is the Brier score of
its first accepted forecast, (p − outcome)², where lower is better and 0.5 scores 0.25. The reward is 1 − Brier.

A question with no accepted forecast is the model's failure: reward 0, unmasked (`forecast_status: none`). An episode the servers could not serve
in full is masked instead, unless a forecast was already accepted. That covers a corpus or index fault
(`environment_server_failed`) and a session lost to a Resources Server restart (`session_lost`).

Metrics, as upstream's scorer and the leaderboard compute them:
- `brier`: the mean over questions with an accepted forecast, the headline and `primary_metric`.
- `brier/ci95_low` and `brier/ci95_high`: a percentile bootstrap over questions in the release's order (5,000
  resamples, NumPy's generator seeded with 0).
- `brier/no_forecast_as_0.25`: the mean over all 216 questions, at 0.25 for each one without a forecast.
- `forecast/accepted_total`, `forecast/none_total` and `forecast/missing_total`: rollouts with an accepted forecast,
  without one, and missing or masked. They match upstream's scored, failed and missing.
- `searches_per_question`, `reads_per_question` and `turns_per_question`. Searches and reads count only calls that
  reached the tools, as upstream counts them.

With repeats, each question's repeats are averaged before the bootstrap, a repeat without a forecast counts 0.25 in
`brier/no_forecast_as_0.25`, and `brier/repeat_<k>` gives each repeat's mean.

A mean over fewer than 216 questions is not comparable with the leaderboard. Report the counts with it, and rerun
questions without a result: `--resume` resumes a run, and `--task-ids` reruns single questions by id.

## Reference runs

GLM-5.3-Flash through OpenRouter, pinned to BaseTen (fp8), on 2026-12-22; its training cutoff is June 2025 (the
leaderboard's estimate). One run per column:

| | Gym (BaseTen) | Upstream's reference agent (BaseTen) | Leaderboard (Z.ai, reference agent) |
|---|---|---|---|
| Closed-book Brier | 0.177 [0.154–0.201] | – | 0.181 |
| Research Brier | 0.146 [0.122–0.171] | 0.146 [0.123–0.172] | 0.159 [0.134–0.185] |
| Turns / searches / reads per question | 15.5 / 15.6 / 14.1 | 16.0 / 15.8 / 14.5 | 12.4 / 12.4 / 10.6 |
| Research runs that reached turn 30 | 10 of 216 | 9 of 216 | 0 of 216 |

Gym's harness is equivalent to upstream's reference agent. On the same model, host, corpus and questions, the mean
per-question difference in Brier (upstream − Gym) is −0.0001, with 90% interval [−0.0098, +0.0092], so a two one-sided
test shows equivalence at ±0.02 and within ±0.01. Their forecasts correlate at 0.93. Both research more than the leaderboard's run on Z.ai and score
inside its interval; that difference comes from the host, the corpus revision or 0.5.4's `search` description, which
were not separated.

## Reading a score

- **Leakage.** A model whose training data runs past a question's present date may know its outcome. Record each
  model's training cutoff; the questions were due to resolve by 2026-07-01.
- **The window's end.** The window runs to the end of the present day, so a question can see pages captured later that
  day than the moment it was posed. The leaderboard ran under the same rule.
- **The leaderboard.** Its runs used an earlier corpus revision and toolset 3 as 0.5.1 to 0.5.3 served it (0.5.4 changed
  one sentence of the `search` description). Compare a rerun with a row's 95% interval, not its point. Some questions
  turn on the same event, so the interval is slightly too narrow.
- **One configuration per result.** Picking the best of several runs overstates skill. Report every prompt or setting
  you tried on this release.
