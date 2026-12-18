# FLEURS multilingual ASR

Transcription of the FLEURS test split in 13 languages, scored by the `audio_eval` resources server with the
`Multilingual-ASR` task type: word error rate, or character error rate for scripts without word boundaries.

- Data: [`google/fleurs`](https://huggingface.co/datasets/google/fleurs), revision
  `70bb2e84b976b7e960aa89f1c648e09c59f894dd`, split `test`. Origin: Conneau et al., "FLEURS: Few-shot Learning
  Evaluation of Universal Representations of Speech", 2022. License: CC-BY-4.0.
- Languages (ISO 639-1 code, FLEURS locale, test rows): en `en_us` 647, es `es_419` 908, fr `fr_fr` 676, it `it_it` 865,
  pt `pt_br` 919, ru `ru_ru` 775, de `de_de` 862, ar `ar_eg` 428, hi `hi_in` 418, zh `cmn_hans_cn` 945, ja `ja_jp` 650,
  ko `ko_kr` 382, vi `vi_vn` 857. Total 9,332 rows. `data/raw/` takes about 13 GB: 5.4 GB of archives and the
  extracted 16 kHz clips.
- Scoring follows NeMo Skills `fleurs.asr`: the reference is the normalized FLEURS `transcription`, the multilingual
  normalizer is used, and `cmn_hans_cn`, `ja_jp`, `ko_kr` and `vi_vn` are scored by CER (Skills' `CER_LOCALES`).
- One deliberate difference from Skills: FLEURS' normalized Mandarin reference separates every character with a space
  (`场 景 在 金 字 塔 ...`). Skills scores those spaces as characters, which roughly doubles the Mandarin CER (55% instead
  of 20% for the same transcripts). Mandarin rows set `cer_whitespace_mode: han_adjacent`, so spaces next to Han
  characters are ignored while spaces around Latin words still count.
- Metrics are published per language (`subset_for_metrics` is the FLEURS locale) and over the profile
  `fleurs-multilingual-asr`.
- Prompts: system `You are a helpful assistant. /no_think`, user `Transcribe the following audio.` (as in Skills), for
  audio LLMs served through `vllm_model`. Each row also carries `metadata.language` (ISO code), which
  `audio_transcription_model` sends to transcription endpoints to select the language.

## Prepare

```bash
gym eval prepare --benchmark fleurs_multilingual_asr
```

Downloads each language's `test.tsv` and `audio/test.tar.gz` into `data/raw/` and extracts the clips unchanged into
`data/raw/clips/<locale>/`. For a smoke run, `prepare()` accepts `languages` (comma-separated ISO codes) and
`max_samples_per_language`.

## Run

With a NeMo cache-aware streaming ASR model that Gym launches on a local GPU (see
`responses_api_models/local_nemo_asr_model/README.md`):

```bash
gym eval run --benchmark fleurs_multilingual_asr --model-type local_nemo_asr_model \
    --model nvidia/nemotron-3.5-asr-streaming-0.6b \
    --split benchmark --num-repeats 1 --output results/fleurs_multilingual_asr.jsonl
```

With a transcription endpoint you run (for example `vllm serve` of an ASR model):

```bash
gym eval run --benchmark fleurs_multilingual_asr --model-type audio_transcription_model \
    --model-url http://localhost:8000/v1 --model <served model name> --model-api-key dummy \
    --split benchmark --num-repeats 1 --output results/fleurs_multilingual_asr.jsonl
```

With an audio LLM served by vLLM, use `--model-type vllm_model` instead. `audio_eval` scores at corpus level, so keep
`--num-repeats 1`.

## Grading and time limits

- Grading path: the shared verifier record. `audio_eval` scores a transcript without a model request, so each scored
  rollout carries a `grading_record` (verifier `fleurs_multilingual_asr_resources_server`, verdict `scored`) bound to
  its response and reward. `reward` is a constant 0.0 placeholder; the scores are the corpus metrics below.
- An empty transcript is a measurement: it is scored as all deletions and stays in the metrics. A response that failed,
  was cancelled or is incomplete for another reason than the output limit is an infrastructure outcome: the row is
  masked (`mask_sample`, `failure_kind` `audio_eval:generation_failed`, `evaluation_completed` false) and leaves the
  metrics.
- Time: there is no episode deadline (`default_episode_timeout_seconds` is unset). A task is one model call
  (`simple_agent` `max_steps: 1`), bounded by the model server's `request_timeout_s` (600 s by default, for both
  `audio_transcription_model` and `local_nemo_asr_model`). `local_nemo_asr_model` also waits for its NeMo server to
  start, without a limit unless `server_ready_timeout_seconds` is set; a server that exits during startup fails the
  start.
- Settings that change the score: the data revision, the model and its revision, `att_context_size`, `amp` and
  `amp_dtype`, `strip_lang_tags` and the scoring profile. Ports, concurrency and `max_wait_ms` do not, apart from the
  batch effect described below.

## Reference results

Nemotron 3.5 ASR Streaming (`nvidia/nemotron-3.5-asr-streaming-0.6b`, revision `ea30d66`) through
`local_nemo_asr_model` with its defaults (`att_context_size` `[56, 3]`, 320 ms chunks, fp16, batch 128). WER in %, CER
for zh, ja, ko and vi:

| ar | de | en | es | fr | hi | it | ja | ko | pt | ru | vi | zh |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 11.85 | 9.13 | 8.31 | 4.26 | 9.78 | 8.11 | 4.63 | 13.96 | 5.86 | 5.70 | 9.91 | 6.74 | 20.27 |

Over the profile (`audio/fleurs-multilingual-asr/pass@1/...`): `wer` 8.78 pools errors over all languages, counting
characters for the CER languages; `wer_macro` 9.15 is the mean of the per-clip error rates (each clip weighs the same);
`cer` 4.09 and `cer_macro` 5.73 are the same at character level. The unweighted mean of the 13 per-language numbers
above is 9.12; Gym does not report it. Two Hindi clips get an empty transcript. NeMo's `speech_to_text_cache_aware_streaming_infer.py` with the same settings scores within 0.01
in every language. Server-side batches form from the requests in flight, so a language can move by about ±0.03 between
runs under fp16.
