# Local NeMo ASR model server

Runs a NeMo cache-aware streaming ASR model, such as **Nemotron 3.5 ASR Streaming**
(`nvidia/nemotron-3.5-asr-streaming-0.6b`), on a local GPU and evaluates it. The only input is the model. From a
Gym checkout installed as usual (`uv sync`):

```bash
gym eval prepare --benchmark fleurs_multilingual_asr      # once: downloads FLEURS and writes the benchmark rows
gym eval run --benchmark fleurs_multilingual_asr --model-type local_nemo_asr_model \
    --model nvidia/nemotron-3.5-asr-streaming-0.6b
```

On start, Gym:

1. builds this server's virtual environment from `pyproject.toml`, which installs NeMo (`nemo_toolkit[asr]`, pinned to
   a NeMo main commit, as the model card asks). This happens once.
2. starts `nemo_asr_server.py` as a child process on the first visible GPU. It downloads the `.nemo` checkpoint from
   Hugging Face into the Hugging Face cache (`$HF_HOME`, by default `<Gym>/cache/huggingface`; once), loads it, and
   serves it on `/v1/audio/transcriptions`. When Gym stops, the child process stops with it.
3. sends each row's audio and language to that server, as `audio_transcription_model` does, and scores the transcripts.

Inference repeats NeMo's `examples/asr/asr_cache_aware_streaming/speech_to_text_cache_aware_streaming_infer.py`
(`att_context_size=[56,3]`, greedy RNNT, `amp`): each clip is streamed chunk by chunk with encoder caches. The language
of the row selects the model's language prompt. Clips are batched per language, up to `max_batch_size`.

## Requirements

- A CUDA GPU on Linux. Gym uses the first visible GPU; choose another with `CUDA_VISIBLE_DEVICES`. No Ray: one
  0.6B model on one GPU needs no cluster scheduler.
- `--model` accepts a Hugging Face model id or URL (`https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b`),
  a local `.nemo` file, or a local folder holding one `.nemo` file. Use absolute paths for local files.
- A Hugging Face token (`hf_token` in `env.yaml`) only for gated models. Nemotron 3.5 ASR Streaming is not gated.

## Dependencies

`uv.lock` pins the whole environment (Linux, Python 3.13). Choices that differ from NeMo's own defaults:

- `nemo_toolkit[asr]` comes from NeMo main at commit `a6ad2e0`, with `torch==2.15.0` from PyPI. torch 2.16 removed
  `torch.jit.script`, which this NeMo commit uses.
- `hydra-core` and `omegaconf` follow Gym (`>=1.4.0rc3`, `>=2.4.1rc2`, a security fix) instead of NeMo's `<1.4` / `<2.4`
  pins (declared in `scripts/component-lock-policy.json`). With these versions the transcripts are identical to NeMo's
  reference script in NeMo's own environment.
- The lock resolves for Linux only: on other systems, NeMo's own sources take torch from the PyTorch CPU index.

After changing `pyproject.toml`, relock with `uv lock --project responses_api_models/local_nemo_asr_model`.

## Configuration

Beyond the settings of `audio_transcription_model` (`default_language`, `audio_root`, `num_concurrent_requests`, ...):

| Parameter | Default | Description |
|---|---|---|
| `model` | `${policy_model_name}` | Hugging Face id or URL, or local `.nemo` file or folder. Also the model name requests carry |
| `model_revision` | `null` | Hugging Face branch, tag or commit; `null` = main |
| `hf_home` | `null` | Hugging Face home for the download; `null` = `$HF_HOME`, which Gym sets to `<Gym>/cache/huggingface` unless you set it |
| `att_context_size` | `[56, 3]` | Left and right attention context in encoder frames (`[56, 3]` = 320 ms chunks); `null` = the model's default |
| `amp`, `amp_dtype` | `true`, `float16` | Autocast, as the reference decode runs |
| `strip_lang_tags` | `true` | Drop the `<xx-XX>` language tag the model appends to each transcript |
| `matmul_precision` | `high` | `torch.set_float32_matmul_precision` |
| `max_batch_size` | `128` | Clips per batch; a batch holds one language |
| `max_wait_ms` | `50` | Longest wait for a batch to fill |
| `num_concurrent_requests` | `256` | Requests in flight; keep it above `max_batch_size` so batches fill |
| `server_ready_timeout_seconds` | `null` | Fail startup if the server is not ready by then; `null` waits while the server process runs |
| `base_url` | `null` | Set it to use an already running server instead of launching one |

Override any of them on the command line, for example
`++policy_model.responses_api_models.local_nemo_asr_model.att_context_size=[56,13]`.

## Running the server on its own

`nemo_asr_server.py` also runs without Gym, in this server's environment:

```bash
responses_api_models/local_nemo_asr_model/.venv/bin/python \
    responses_api_models/local_nemo_asr_model/nemo_asr_server.py \
    --model nvidia/nemotron-3.5-asr-streaming-0.6b --port 8000 --att-context-size 56 3
```

Point `audio_transcription_model` at it with `--model-url http://localhost:8000/v1`.

## Tests

Offline (no GPU or checkpoint):

```bash
gym env test +entrypoint=responses_api_models/local_nemo_asr_model
```
