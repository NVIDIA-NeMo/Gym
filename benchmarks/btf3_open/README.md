# BTF-3 open

> **Evaluation only.** BTF-3 open's licence (the BTF Evaluation Licence 1.0) forbids using its questions,
> resolutions, explanations or run files to train, fine-tune or distil a model, "including as reinforcement-learning
> tasks, reward signals or seeds for synthetic data". It also forbids sharing them except in an access-controlled copy.
> The `btf_forecast` Environment Server refuses to start when token capture covers the policy, and no BTF-3 open data
> is in this repository. The licence covers run files too: rollouts hold the questions and resolutions, so share
> them only in an access-controlled copy that carries the licence.

[BTF-3 open](https://evals.futuresearch.ai/btf3-open) ("Bench to the Future 3, open", FutureSearch) is a pastcasting
benchmark: 216 yes/no questions, posed from 2026-04-29 to 2026-05-29, that have all resolved (67 YES, 149 NO). Each
question can be researched in a frozen corpus of 252,327 openly licensed web pages, and sees only the pages captured in
its window: 28 days before the question was posed, up to the end of that day. The research runs offline, and the
forecasts can be scored at once.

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
3. Prepare. The closed-book entry downloads only the questions (about 1 MB). The research entry also downloads the
   corpus (7.6 GB) and builds its search index (about 5 GB of disk, up to 4 GB of memory, about five minutes):

   ```bash
   gym eval prepare --benchmark btf3_open/closed_book
   gym eval prepare --benchmark btf3_open
   ```

   The release goes in `benchmarks/btf3_open/data/release/`, which git ignores. Set `BTF3_OPEN_RELEASE_DIR` to keep
   one shared copy elsewhere, for example on a cluster filesystem, for both preparation and the server. While serving,
   the Resources Server uses 1 to 3.5 GB of memory.
4. Set `--concurrency` on `gym eval run` for research runs. Each turn resends the conversation, pages read included:
   GLM-5.3-Flash used about 1.2M input tokens per question, so 216 questions at once exceed a 10M tokens-per-minute
   provider limit. 20 at a time stayed under it.

## Provenance

| What | Source | Licence |
|---|---|---|
| Questions | `futuresearch-ai/BTF-3-open` at `74aa70821044b15d3fc54dddcea0b3dd53c05a00` ("revision 3") | BTF Evaluation Licence 1.0 |
| Corpus | `futuresearch-ai/BTF-3-open-corpus` at the revision pinned in `prepare.py` | Each page's own licence |
| Prompts, tools, window rule | [`futuresearch-btf`](https://github.com/futuresearch/futuresearch-btf) 0.5.4 (`fa11d70`), toolset 3, installed in the Resources Server's project | Apache-2.0 |

Preparation fails if the questions do not match the pin (216 binary questions, all resolved, 67 YES), or if the corpus
still holds a page listed in its `removals.csv`. The corpus card asks users to honour removals; when one lands, move
the corpus pin.

When you publish a result, the licence asks you to cite "Bench to the Future 3, open (BTF-3 open), FutureSearch" and
the revision of each dataset.

## Task contract

- **Prompt and tools.** Preparation renders each row with `futuresearch-btf` itself: `Release.prompt` for the system
  and user messages (today's date is the question's present date) and `schemas("openai-responses", toolset=3)` for the
  tools. Gym copies no prompt or tool text. The rows hold no resolution and no explanation.
- **Tool calls.** The `btf3_open` Resources Server answers each call through upstream's `Release.call_tool` for the
  episode's question, so the window rule, the error messages and the text the model reads are upstream's.
  `resources_servers/btf3_open/tests/test_tools.py` checks that against a made-up release indexed by the package.
- **Turn rule.** The `btf_forecast` Environment Server follows upstream's reference agent
  (`futuresearch_btf.agent.run_question`):
  - up to 30 turns, where a turn is one model call and the tool calls it makes;
  - a turn without a tool call is answered with the reference agent's nudge;
  - before the 30th turn the model is told "This is your last turn. Call submit_forecast now.", the research tools
    refuse from then on with the reference agent's message, and the model gets two more turns;
  - the episode ends at the first accepted forecast.
- **Evidence.** Only the window's pages and the model's own knowledge. The tools never touch the live web. Run the
  model endpoint as the only network access the episode needs.

Two known departures from the reference agent:
- A tool call whose arguments are not valid JSON gets the simple agent's error message, not upstream's "arguments
  are not valid JSON: ...".
- The reference agent stops at an accepted forecast in the middle of a turn. Here the rest of that turn's calls run,
  and the server refuses them.

## Scoring

- A question's score is the Brier score of its first accepted forecast, (p − outcome)². Lower is better, and 0.5
  scores 0.25. The row's reward is 1 − Brier, in [0, 1].
- A question with no accepted forecast is the model's failure. It gets reward 0, unmasked, and status `failed`. A tool
  call the server could not serve (a corpus or index fault) masks the row as `environment_server_failed`.
- Metrics, as upstream's scorer and the leaderboard compute them:
  - `brier`: the mean over questions with a forecast (the headline, and the manifest's `primary_metric`);
  - `brier/ci95_low` and `brier/ci95_high`: a percentile bootstrap over questions in the release's order, with 5,000
    resamples and NumPy's generator seeded with 0;
  - `brier/failed_as_0.25`: the mean over all 216 questions, with each one that has no forecast at 0.25;
  - `scored`, `failed` and `missing`, against 216;
  - `searches_per_question`, `reads_per_question` and `turns_per_question`.

  With repeats, each question's repeats are averaged before the bootstrap, and `brier/repeat_<k>` gives each repeat's
  mean.

A mean over fewer than 216 questions is not comparable with the leaderboard. Report the counts with it.

## Reading a score

- **Leakage.** A model whose training data runs past a question's present date may know its outcome. Record each
  model's training cutoff. The questions were posed from 2026-04-29, and the last resolved by 2026-07-01.
- **The leaderboard.** Its runs used an earlier corpus revision, and toolset 3 as 0.5.1 to 0.5.3 served it: one
  sentence of the `search` description changed in 0.5.4. Compare a rerun with a row's 95% interval, not its point.
  Upstream also notes that some questions turn on the same event, so the bootstrap interval is slightly too narrow.
- **One configuration per result.** Picking the best of several runs overstates skill. Report every prompt or setting
  you tried on this release.
