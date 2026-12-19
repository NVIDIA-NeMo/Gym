# ASR Leaderboard

English recognition on the test sets of the Hugging Face [Open ASR Leaderboard](https://huggingface.co/datasets/hf-audio/open-asr-leaderboard),
scored with the [`asr_with_pc`](../../resources_servers/asr_with_pc/) server's `OpenASR` task type (the leaderboard's
text normalizer and compound-aware corpus WER). All eight subsets are prepared by default.

| Subset | Source | License |
| --- | --- | --- |
| `librispeech_clean`, `librispeech_other` | `hf-audio/open-asr-leaderboard` config `librispeech` | CC-BY-4.0 |
| `voxpopuli_aa` | config `voxpopuli_cleaned_aa` | CC0-1.0 |
| `gigaspeech` | config `gigaspeech_cleaned` | Apache-2.0 (see the note below) |
| `spgispeech` | config `spgispeech` | Kensho SPGISpeech user agreement |
| `ami` | config `ami_cleaned` | CC-BY-4.0 |
| `urgent2024` | config `urgent2024` (1,000 noisy rows, resampled to 16 kHz) | none stated |
| `earnings22_aa` | [`ArtificialAnalysis/Earnings22-Cleaned-AA-chunked`](https://huggingface.co/datasets/ArtificialAnalysis/Earnings22-Cleaned-AA-chunked) with references from `ArtificialAnalysis/Earnings22-Cleaned-AA` | Apache-2.0 (cleaned transcripts), CC-BY-SA-4.0 (Earnings-22 audio) |

- **Licenses.** Each subset's license is the one stated by its source: the Open ASR Leaderboard dataset card for
  LibriSpeech, VoxPopuli, AMI and SPGISpeech; the Earnings-22 repository (`revdotcom/speech-datasets`) and the
  Artificial Analysis cards for `earnings22_aa`. For GigaSpeech the source repository
  ([`SpeechColab/GigaSpeech`](https://github.com/SpeechColab/GigaSpeech)) carries the Apache-2.0 license, as does the
  leaderboard card; the gated `speechcolab/gigaspeech` Hugging Face mirror separately requires accepting its own terms
  of access, so check them before use. The URGENT 2024 rows come from the leaderboard's `urgent2024` config, which
  states no data license (the challenge repository's Apache-2.0 license covers its code). The manifest expresses
  these as an SPDX expression with `LicenseRef-` identifiers for the two terms that have no SPDX identifier;
  `manifest.yaml` (`licensing`) and `config.yaml` (the dataset `license`) carry the same expression, and the table
  above keeps the per-subset provenance.
- **Pinned revisions.** `hf-audio/open-asr-leaderboard` `de79e57adf9983993bcc72586d7313460825f5eb` (adds
  `urgent2024`), `Earnings22-Cleaned-AA-chunked` `27f7d0056d593231974a752ce03c1e965da69b3f`, `Earnings22-Cleaned-AA`
  `5999936ee3d8d3cde160e3c65a8cc6ff5b7c5276`. GigaSpeech and SPGISpeech are gated: accept their terms on Hugging Face
  and log in before preparing.
- **Earnings22** is transcribed as 341 VAD chunks but scored on its six parent calls: each chunk row carries
  `parent_id` and `chunk_index`, and the server concatenates a call's raw hypotheses in chunk order before normalizing
  and scoring once. Each chunk row carries the whole call's reference, so the per-row `reward` of a chunk row is not
  meaningful; use the aggregate metrics. `prepare()` always writes a call whole (it checks the chunk indices are
  contiguous and, for the full set, that all 341 chunks are present): `max_samples_per_subset` counts source rows for
  the other subsets but **complete calls** for `earnings22_aa` (a call has 44 to 66 chunks), because a call missing
  chunks would be scored against its whole transcript and charge the model for speech it never received.
- **Changes from the previous version** of this benchmark (eight ESB test subsets, Whisper-normalized `ASR` task
  type): the cleaned `ami`, `gigaspeech` and `voxpopuli_aa` configs, chunked Artificial Analysis Earnings22 with
  parent-level scoring, `urgent2024` in place of TED-LIUM, the `OpenASR` task type, the prompt stored in each prepared
  row (no `prompts/` file), the request settings in `config.yaml` (reasoning off, temperature 0, top-p 1, seed 0,
  16,384 output tokens). Scores are computed on the model's original output (`cleanup_generation_loops` is off):
  a repetition loop counts as insertions, as in the leaderboard.
- **Prompt.** A verbatim-transcription prompt with punctuation and capitalization; SPGISpeech uses the variant that
  omits fillers, because its references omit them.
- **Reference filter.** As in the leaderboard, rows whose reference is `ignore time segment in scoring` or normalizes
  to empty are dropped by `prepare()`.
- **Metrics.** The headline `wer` is the corpus-level WER in percent; per-subset values are namespaced as
  `wer::subset::<subset>`. The per-row `reward` is `1.0` when the row's WER is below 0.5 and `0.0` otherwise; it is
  not the leaderboard score. See the server README for the full metric list.
- **Reading data.** Rows are read from the pinned parquet shards (and the Earnings22 JSON Lines files) with
  `benchmarks/hf_parquet.py`, one row group at a time, so a capped smoke run fetches only the first row groups and the
  process exits cleanly (`datasets` streaming leaves reader threads that hang the interpreter at exit).
- **Request settings.** `config.yaml` sets reasoning off, seed 0, temperature 0, top-p 1 and 16,384 output tokens, and
  every prepared row also carries reasoning off and seed 0 in its metadata (`chat_template_kwargs`, `extra_body`), which
  the Model Server applies to the request. They therefore reach the model with `--model-type vllm_model` and no extra
  overrides.
- **Output location.** `prepare()` writes the FLAC files to `<work_dir>/<subset>/` (`work_dir` defaults to
  `benchmarks/asr_leaderboard/data/audio`; pass `+prepare_script_args.work_dir=/shared/audio` to materialize audio
  directly on a shared mount), and the rows reference them by absolute path. `audio_root` is the path of `work_dir`
  as the model server sees it, when that differs. The JSONL always goes to `benchmarks/asr_leaderboard/data`.
- **Limits.** `prepare()` downloads tens of gigabytes of audio for the full set and writes FLAC files under
  `data/audio` (or `work_dir`). The test suite checks `prepare()` offline against synthetic sources; it does not download data.

Run (`+prepare_script_args.work_dir=<dir>` writes the audio elsewhere; add
`+prepare_script_args.audio_root=<path>` when the model server sees that directory under another path):

```bash
gym eval prepare --benchmark asr_leaderboard
# smoke run: the first 2 rows of librispeech_clean and the first 2 complete Earnings22 calls (113 chunks)
gym eval prepare --benchmark asr_leaderboard \
    '+prepare_script_args.datasets=[librispeech_clean,earnings22_aa]' +prepare_script_args.max_samples_per_subset=2
gym eval run --benchmark asr_leaderboard --model-type vllm_model --split benchmark --num-repeats 1 \
    --output results/asr_leaderboard_rollouts.jsonl
```
