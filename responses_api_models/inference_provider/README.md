# Inference Provider

A model server for any inference provider that exposes an OpenAI-compatible `/v1/chat/completions` endpoint.

## Supported Providers

| Provider | Config |
|----------|--------|
| Fireworks | `configs/fireworks.yaml` |
| Together.ai | `configs/together.yaml` |
| OpenRouter | `configs/openrouter.yaml` |
| DeepInfra | `configs/deepinfra.yaml` |
| Nebius | `configs/nebius.yaml` |
| Friendli | `configs/friendli.yaml` |
| Baseten | `configs/baseten.yaml` |
| HF Inference | `configs/hf_inference.yaml` |
| Gemini | `configs/gemini.yaml` |
| Any OpenAI-compatible | `configs/inference_provider.yaml` |

## Usage

Set your credentials in `env.yaml`:

```yaml
policy_base_url: https://api.together.xyz/v1
policy_api_key: your-api-key
policy_model_name: meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo
```

Then reference the provider config:

```bash
gym env start --resources-server my_benchmark --model-type inference_provider/together
```

Or use the generic config and set the base URL in `env.yaml`:

```bash
gym env start --resources-server my_benchmark --model-type inference_provider
```

## Configuration

| Field | Description | Default |
|-------|-------------|---------|
| `base_url` | Provider's OpenAI-compatible API base URL | Required |
| `api_key` | Provider API key | Required |
| `model` | Model identifier (provider-specific format) | Required |
| `uses_reasoning_parser` | Parse `<think>` tags and `reasoning_content` fields | `false` |
| `uses_interleaved_reasoning` | Replay parsed assistant reasoning in `reasoning_content` and `reasoning` fields | `true` |
| `num_concurrent_requests` | Max concurrent requests to provider | `1000` |
| `extra_body` | Additional parameters merged into every request body | `{}` |
| `request_timeout_seconds` | Time limit for each HTTP attempt, not for the whole call. A timed-out attempt is retried like any other transport error; a timeout while reading the response body is raised without resending the request. | none (no limit) |
| `max_connection_retries` | Connection-error attempts one call makes before raising: `N` allows N attempts, so `1` means no retry. Also caps the timeout and error retry path. It does not cap the attempts of the separate HTTP-status retry loop. | none (no limit) |
| `connection_retry_timeout_s` | Wall-clock seconds one call may spend retrying connection errors. Not a deadline for the whole call. | none (no limit) |

## When to Use This vs Other Model Servers

- **`inference_provider`** — Any hosted inference provider (eval workloads)
- **`openai_model`** — Direct OpenAI with native Responses API support
- **`vllm_model`** — Self-hosted vLLM (training + eval, supports token IDs)
