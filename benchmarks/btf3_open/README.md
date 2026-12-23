# BTF-3 open

> **Evaluation only.** BTF-3 open's licence (the BTF Evaluation Licence 1.0) forbids using its questions,
> resolutions, explanations or run files to train, fine-tune or distil a model, "including as reinforcement-learning
> tasks, reward signals or seeds for synthetic data". It also forbids sharing them except in a copy that is
> access-controlled, carries the licence and keeps the release's canary string.
>
> - No BTF-3 open data is in this repository.
> - The prepared rows and the rollouts hold the questions and resolutions. Every row carries the canary line in
>   `verifier_metadata.canary`, so rollouts keep it. Share them only as the licence allows.
> - The `btf_forecast` Environment Server refuses to start when the run would record the policy's tokens for training:
>   token capture of the policy agent, or a policy model server with `return_token_id_information`. This is a
>   best-effort check of the configuration, not a control over what is done with the results.

[BTF-3 open](https://evals.futuresearch.ai/btf3-open) ("Bench to the Future 3, open", FutureSearch) is a pastcasting
benchmark: 216 yes/no questions, posed from 2026-04-29 to 2026-05-29, all of them resolved (67 YES, 149 NO). They were
due to resolve by 2026-07-01. Each question can be researched in a frozen corpus of 252,327 openly licensed web pages,
and sees only the pages captured in its window: from 28 days before the question was posed to the end of that day
(UTC). Research runs offline, and the forecasts can be scored at once.

| Entry | What the model gets |
|---|---|
| `btf3_open` | The reference agent's research prompt and its three tools: `search` (BM25 over the window's pages), `read_page` and `submit_forecast` |
| `btf3_open/closed_book` | The reference agent's no-research prompt, with `submit_forecast` as the only tool |

Upstream asks that every research score be reported next to the same model's closed-book score.

## Setup

1. Accept the access forms on both dataset pages,
   [futuresearch-ai/BTF-3-open](https://huggingface.co/datasets/futuresearch-ai/BTF-3-open) and
   [futuresearch-ai/BTF-3-open-corpus](https://huggingface.co/datasets/futuresearch-ai/BTF-3-open-corpus). Hugging
   Face shares your username and email with FutureSearch.
2. Log in: `hf auth login`, or set `HF_TOKEN`. A fine-grained token needs "Read access to contents of all public
   gated repos you can access" turned on.
3. Prepare:

   ```bash
   gym eval prepare --benchmark btf3_open/closed_book
   gym eval prepare --benchmark btf3_open
   ```

   - The closed-book entry downloads only the questions and the release's documents, about 1 MB.
   - The research entry also downloads the question-to-page map (14 MB) and the corpus (7.6 GB). It then builds the
     search index: about 5 GB of disk, up to 4 GB of memory, and about five minutes.
   - The release goes in `benchmarks/btf3_open/data/release/`, which git ignores. To keep one shared copy elsewhere,
     for example on a cluster filesystem, set `++prepare_script_args.release_dir=<folder>`. Preparation and the
     Resources Server both read that setting.
   - A shared copy must keep the release's `.cache` folders: they record the downloaded revisions, and the Resources
     Server refuses rows whose release records none.
   - While serving, the Resources Server uses 1 to 3.5 GB of memory.
4. Run, with a model server config of your own:

   ```bash
   gym eval run --benchmark btf3_open --config <model.yaml> --model-type vllm_model --split benchmark \
       --output results/btf3_open/<run>/rollouts.jsonl
   ```

   The research entry runs 20 questions at a time (`num_samples_in_parallel` in `config.yaml`; `--concurrency`
   overrides it). Each turn resends the whole conversation, pages read included: GLM-5.3-Flash used about 1.2M input
   tokens per question. 216 questions at once exceeded a 10M tokens-per-minute provider limit, and 20 at a time stayed
   under it.

## Provenance

| What | Source | Licence |
|---|---|---|
| Questions | `futuresearch-ai/BTF-3-open` at `74aa70821044b15d3fc54dddcea0b3dd53c05a00` ("revision 3") | BTF Evaluation Licence 1.0 |
| Corpus | `futuresearch-ai/BTF-3-open-corpus` at `f39198ef87ed8a2ffbd7fad03b59cae17a0c5332` | Each page's own licence |
| Prompts, tools, window rule | [`futuresearch-btf`](https://github.com/futuresearch/futuresearch-btf) 0.5.4 (`fa11d70`), toolset 3, installed in the Resources Server's project | Apache-2.0 |

Preparation fails when:
- the questions do not match the pin: 216 binary questions, all resolved, 67 YES;
- the pinned corpus still holds a page listed in the corpus's `removals.csv` at its latest revision. The corpus card
  asks users to honour removals; when one lands, move the corpus pin.

Each row records the revisions it was prepared from, and the Resources Server refuses a row whose release on disk
records another revision, or none.

When you publish a result, the licence asks you to cite "Bench to the Future 3, open (BTF-3 open), FutureSearch" and
the revision of each dataset.

## Task contract

- **Prompt and tools.** Preparation renders each row with `futuresearch-btf` itself: `Release.prompt` for the system
  and user messages (today's date is the question's present date) and `schemas("openai-responses", toolset=3)` for the
  tools. The model never sees the resolution, which only `verifier_metadata` holds.
- **Tool calls.** The `btf3_open` Resources Server answers each call through upstream's `Release.call_tool` for the
  episode's question. The window rule, the error messages and the text the model reads are therefore upstream's, and
  a call of a tool the benchmark does not offer gets upstream's "unknown tool" refusal.
- **Turn rule.** The `btf_forecast` Environment Server follows upstream's reference agent
  (`futuresearch_btf.agent.run_question`):
  - up to 30 turns, where a turn is one model call and the tool calls it makes;
  - a turn without a tool call is answered with the reference agent's nudge;
  - before the 30th turn the model is told "This is your last turn. Call submit_forecast now." The research tools then
    refuse with the reference agent's message, and the model gets two more turns;
  - the episode ends at the first accepted forecast.

  The two one-line messages are upstream's, copied into the configs with their source and checked against the
  installed package by `resources_servers/btf3_open/tests/test_tools.py`.
- **Session integrity.** Both configs set `require_run_token: true`, so the episode routes (`/seed_session`, `/verify`,
  `/episode/end_research`, ...) answer only the run's own servers. A model's tool call carries no run token, so it
  cannot open another session, for example a research one in a closed-book episode.
- **Evidence.** Only the window's pages and the model's own knowledge. The tools never touch the live web, and the
  model endpoint is the only network access an episode needs.
- **Bounds.** No per-question deadline beyond the Environment Server's episode timeout (6 hours by default). The
  bounds are 32 model calls and the model server's own output-token limit.

Departures from the reference agent, all in how malformed or unusual calls are answered:
- A tool call whose arguments are not valid JSON gets the simple agent's error text, not upstream's "arguments are not
  valid JSON: ...". Empty arguments are such an error here, where upstream reads them as `{}`. JSON `null` arguments
  run as `{}`, where upstream refuses them. NaN or infinity in `max_results` or `page` is read as the default, where
  upstream refuses it.
- The reference agent stops at an accepted forecast in the middle of a turn. Here the rest of that turn's calls run, and
  the server refuses them.
- A reply the model server cuts off is not run by the agent. Its tool calls get upstream's message for arguments that
  are not JSON, or a "cut off" refusal when the arguments are whole. Upstream would run the latter. Neither counts as
  a search or a read.
- The model call itself goes through Gym's model server, which may replay earlier turns differently from upstream's
  LiteLLM loop. For example, Gym's `vllm_model` sends earlier turns' reasoning back by default.

## Scoring

- Grading is programmatic (path A: `observe_programmatic_grading`, no judge). A question's score is the Brier score
  of its first accepted forecast, (p − outcome)². Lower is better, and 0.5 scores 0.25. The row's reward is
  1 − Brier, in [0, 1].
- A question with no accepted forecast is the model's failure: reward 0, unmasked, `forecast_status: none`. An
  episode the servers could not serve in full is masked instead, unless a forecast was already accepted: a corpus or
  index fault (`environment_server_failed`), or a session lost to a Resources Server restart (`session_lost`),
  whether a tool call or the Environment Server found it gone.
- Metrics, as upstream's scorer and the leaderboard compute them:
  - `brier`: the mean over questions with an accepted forecast. It is the headline and the manifest's
    `primary_metric`.
  - `brier/ci95_low` and `brier/ci95_high`: a percentile bootstrap over questions in the release's order, with 5,000
    resamples and NumPy's generator seeded with 0.
  - `brier/no_forecast_as_0.25`: the mean over all 216 questions, with 0.25 for each one that has no forecast.
  - `forecast/accepted_total`, `forecast/none_total` and `forecast/missing_total`: counts of rollouts. Upstream's
    statuses map onto them: scored is accepted, failed is none, missing is missing.
  - `searches_per_question`, `reads_per_question` and `turns_per_question`. Searches and reads count only calls that
    reached the tools, as upstream counts them.

  With repeats, each question's repeats are averaged before the bootstrap, a repeat with no forecast counts 0.25 in
  `brier/no_forecast_as_0.25`, and `brier/repeat_<k>` gives each repeat's mean. A masked rollout counts as missing,
  even in a repeat whose rollouts were all masked.

A mean over fewer than 216 questions is not comparable with the leaderboard. Report the counts with it, and rerun
questions without a result: a run resumes with `--resume`, and `--task-ids` reruns single questions by id.

## Reference runs

GLM-5.3-Flash through OpenRouter, pinned to BaseTen (fp8), on 2026-12-22. Its training cutoff is June 2025 (the
leaderboard's estimate), before the questions. One run per row:

| | Gym (BaseTen) | Upstream's reference agent (BaseTen) | Leaderboard (Z.ai, reference agent) |
|---|---|---|---|
| Closed-book Brier | 0.177 [0.154–0.201] | – | 0.181 |
| Research Brier | 0.146 [0.122–0.171] | 0.146 [0.123–0.172] | 0.159 [0.134–0.185] |
| Turns / searches / reads per question | 15.5 / 15.6 / 14.1 | 16.0 / 15.8 / 14.5 | 12.4 / 12.4 / 10.6 |
| Research runs that reached turn 30 | 10 of 216 | 9 of 216 | 0 of 216 |

- **Gym's harness is equivalent to upstream's reference agent.** On the same model, host, corpus and questions, the
  mean per-question difference in Brier (upstream − Gym) is −0.0001, with 90% interval [−0.0098, +0.0092]. A two
  one-sided test therefore shows equivalence at a margin of ±0.02, and in fact within ±0.01. The two forecasts
  correlate at 0.93 per question, and turns, searches and reads match.
- **The leaderboard row differs in host and data, not harness.** Both harnesses on BaseTen research more than the
  leaderboard's run on Z.ai, and score inside its interval. The difference comes from the host, the corpus revision
  or 0.5.4's `search` description; it was not isolated further.

## Reading a score

- **Leakage.** A model whose training data runs past a question's present date may know its outcome. Record each
  model's training cutoff. The questions were posed from 2026-04-29 and were due to resolve by 2026-07-01.
- **The window's end.** Upstream's rule runs to the end of the present day (UTC), so a question can see pages captured
  later on that day than the moment it was posed. The leaderboard ran under the same rule.
- **The leaderboard.** Its runs used an earlier corpus revision, and toolset 3 as 0.5.1 to 0.5.3 served it: one
  sentence of the `search` description changed in 0.5.4. Compare a rerun with a row's 95% interval, not its point.
  Upstream also notes that some questions turn on the same event, so the bootstrap interval is slightly too narrow.
- **One configuration per result.** Picking the best of several runs overstates skill. Report every prompt or setting
  you tried on this release.
