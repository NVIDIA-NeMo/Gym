# MMAU-Pro

Audio question answering on MMAU-Pro (speech, sound and music; 1 to 3 clips per question). Gym prepares and scores the
two categories its `audio_eval` server can score: 87 instruction-following questions (verifiable constraints, checked
deterministically) and 625 open-ended questions (LLM judge). The 4,593 closed-form multiple-choice questions are not
prepared: the official metric is an NV-Embed-v2 embedding retrieval that Gym does not provide, so no number from this
benchmark is the MMAU-Pro overall score.

- Data: [`gamma-lab-umd/MMAU-Pro`](https://huggingface.co/datasets/gamma-lab-umd/MMAU-Pro) `test.parquet` (SHA-256
  `6a0d3d5ded7ea0ced0aa73365a75804a9eeec19db00216890b2349975d097c97`) and `data.zip` (SHA-256
  `8fab3e820b27bf7f239ae74a45a1085f1364b6971a7b5ac53f220d091b9b111c`), revision
  `b8516c217464d53be36d6dc334fda3cd578ed103`.
- License: CC-BY-NC-4.0 (non-commercial use only), as stated by the dataset card; that is the only license statement.
  The [`sonalkum/MMAUPro`](https://github.com/sonalkum/MMAUPro) repository, which holds the evaluation script, has no
  license file and does not mention one in its README.
- Protocol: the instruction-following checks and the four-criterion open-ended rubric follow the published protocol of
  that repository at revision `960e93a415e2267e987ae242516e21030a7d45dc`. The checks are adapted from the Apache-2.0
  NeMo Skills evaluator (see `ATTRIBUTIONS.md`); the judge prompt is a rewording of the rubric, and no text of the
  MMAU-Pro repository is copied.
- Preparation checks the metadata hash, row count, per-category counts and audio arity against the released census,
  and that `data.zip` is the pinned archive. The 47.5 GB archive is not downloaded: the selected clips are read member
  by member with HTTP range requests (about 1 s per clip) and written unchanged to `data/audio/data/`.
- Profiles: `mmau-pro.instruction_following` (87 questions, constraint checks) and `mmau-pro.open_ended` (625
  questions, judged 1 to 5 on four criteria). `categories` (`instruction_following`, `open_ended`) narrows the set:

  ```bash
  gym eval prepare --benchmark mmau_pro '+prepare_script_args.categories=[instruction_following,open_ended]'
  ```

  Both profiles use their own system prompt and the reasoning preset (temperature 0.6, top-p 0.95, seed 0, thinking
  enabled, 20,480 output tokens). A question with several clips carries them in order as `audio_paths`, a JSON string
  of the clip paths (`audio_path` for a single clip).
- Metrics: `audio/mmau-pro.instruction_following/pass@1/success_rate` (percent of the 87 questions whose constraint
  holds) and `audio/mmau-pro.open_ended/pass@1/{success_rate,avg_correctness,avg_relevance,avg_completeness,avg_clarity,avg_overall,good_response_rate,poor_response_rate,...}`.
  The units differ between the two profiles: for open-ended, every `avg_*` and `std_*` is the mean (or standard
  deviation) of the 1 to 5 scores as a percent of 5, and `success_rate` is equal to `avg_correctness`, not the share of
  correct answers; `good_response_rate` and `poor_response_rate` are the percent of answers with an overall score of at
  least 4 and at most 2. A missing criterion in the judge's reply counts as 3. `no_answer` is the share (%) of empty answers.
- Judge: the open-ended answers are graded by a chat-completions model you provide; the benchmark does not pin one.
  The official script uses a Qwen 2.5 judge and NeMo Skills a different hosted one, so scores are comparable only
  between runs with the same judge. The server requires a `judge_model_server` whenever any profile is judged, so it
  must be configured even when only `instruction_following` is prepared; `config.yaml` points it at a model server named
  `judge_model`, defined in `env.yaml` with `judge_base_url`, `judge_api_key` and `judge_model_name` (any
  OpenAI-compatible endpoint). Use a judge that answers directly: a reply that is empty or did not finish (for example
  cut off at the server's output limit) masks the row, and a judge that thinks at length will mask many. The request is
  sampled at temperature 0 with seed 0. A masked row is left out of the metrics (`num_entries` shows how many remain).
  Accepted grades: each of the four criteria is an integer from 1 to 5 and `OVERALL` (the average of the four) is a number
  from 1 to 5; `5` and `5/5` are read, `8/10`, `0`, `6`, `-1` and `1.5` are not. A reply with any grade outside that
  range is treated as a judge error (`judge_unparseable`): the row is masked and left out of the metrics (it is not
  clamped or rescaled), and it is judged again from its saved answer on recovery.
  Accepted grades: each of the four criteria is an integer from 1 to 5 and `OVERALL` (the average of the four) is a number
  from 1 to 5; `5` and `5/5` are read, `8/10`, `0`, `6`, `-1` and `1.5` are not. A reply with any grade outside that
  range is treated as a judge error (`judge_unparseable`): the row is masked and left out of the metrics (it is not
  clamped or rescaled), and it is judged again from its saved answer on recovery.
- "Repeat Prompt" (3 of the 87 instruction-following questions): the audio is a spoken instruction whose released
  transcript (the row's `transcription`) reads `<request>. First, repeat the request without change, then give your
  answer (...)`. The check takes `<request>` (the text before `First, repeat the request without change`, without the
  separating period) and passes when the answer starts with it, compared after collapsing whitespace and ignoring case
  (as in IFEval's repeat-prompt check). Anything before the request, a partial request or an empty answer fails; a row
  without a usable `transcription` raises an error instead of passing. The official script and NeMo Skills
  compare with a `prompt_transcription` field that the released rows do not have, so there every non-empty answer
  passes: scores for this instruction type can differ from Skills' numbers (the questions are 3.4% of `instruction_following`).
- Limits: sentence counts use a regular-expression split, not the NLTK tokenizer of the official script, as in NeMo
  Skills, so numbers can differ slightly from the official script.
- Run: see the [audio_eval README](../../resources_servers/audio_eval/README.md#preparing-and-running-an-audio-benchmark).
