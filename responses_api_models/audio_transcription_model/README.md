# Audio transcription model server

Model server for speech-recognition endpoints that implement the OpenAI **`POST /v1/audio/transcriptions`** API, such as
`vllm serve` of a transcription-only ASR model (for example an RNN-T model served through a vLLM model plugin), Whisper
servers, or hosted transcription APIs.

`vllm_model` evaluates audio LLMs by putting the audio into a chat request. Transcription-only models have no chat
endpoint, so this server sends each row's audio as a multipart upload and returns the transcript as the assistant
message. The `audio_eval` resources server accepts it (`allowed_model_types`).

## Inputs read from each row

| Field | Use |
|---|---|
| `responses_create_params.metadata.audio_data` | Base64 data URI of the audio (`data:audio/wav;base64,...`) |
| `responses_create_params.metadata.audio_path` | Path of the audio file; a relative path resolves against `audio_root` |
| `responses_create_params.metadata.language` | Optional ISO 639-1 code sent as the request's `language`; otherwise `default_language` |

Exactly one of `audio_data` / `audio_path` must be set. The text prompt of the row is not sent: transcription endpoints
take no instruction.

## Configuration

| Parameter | Default | Description |
|---|---|---|
| `base_url` | `${policy_base_url}` | Endpoint base URL, for example `http://localhost:8000/v1` |
| `model` | `${policy_model_name}` | Model name sent with every request |
| `api_key` | `${policy_api_key}` | Sent as `Authorization: Bearer ...` when set |
| `default_language` | `null` | Language for rows without `metadata.language`; `null` leaves the choice to the endpoint |
| `audio_root` | `null` | Directory for relative `metadata.audio_path` values |
| `num_concurrent_requests` | `32` | Maximum requests in flight |
| `request_timeout_s` | `600` | Total timeout of one request |
| `collapse_whitespace` | `true` | Collapse whitespace runs and trim the transcript (endpoints that drop special tokens, such as language tags, can leave doubled or trailing spaces) |
| `stream_for_usage` | `true` | Request the streamed form (`stream=true`, `stream_include_usage=true`). vLLM reports token usage only in streamed responses; without it, the rollout health check `model_call_missing_token_counts` has no counts to read |

## Example

Serve the ASR model with vLLM, then evaluate a benchmark against it:

```bash
vllm serve <model folder> --served-model-name my-asr --port 8000 ...

gym eval run --benchmark fleurs_multilingual_asr --model-type audio_transcription_model \
    --model-url http://localhost:8000/v1 --model my-asr --model-api-key dummy \
    --split benchmark --limit 10 --num-repeats 1 --output results/fleurs_multilingual_asr_smoke.jsonl
```

## Tests

```bash
gym env test +entrypoint=responses_api_models/audio_transcription_model
```
