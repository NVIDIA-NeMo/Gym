# vllm_model

Responses API model server backed by a remote vLLM endpoint.

The server exposes Gym's `/v1/responses` and `/v1/chat/completions` and forwards
to vLLM. The `use_completions_api` config flag picks which vLLM endpoint
receives the upstream call:

| `use_completions_api`         | vLLM endpoint hit            | Primary use case                                                  |
|-------------------------------|------------------------------|-------------------------------------------------------------------|
| `false` (default)             | `POST /v1/chat/completions`  | Instruct models. vLLM applies the chat template and runs reasoning- / tool-call parsers server-side. |
| `true`                        | `POST /v1/completions`       | Base (non-instruct) models. Caller renders the full prompt upstream and forwards bytes verbatim. |

## `use_completions_api: false` (default)

Standard path. Configure with `configs/vllm_model.yaml` (rollouts) or
`configs/vllm_model_for_training.yaml` (RL training: `return_token_id_information: true`).

Supports the full schema: tool-calling, multi-turn assistant/tool messages,
images via `image_url` content blocks, and the audio sidechannel
(`metadata.audio_path` / `audio_paths` / `audio_data` / `audio_ref`).

### Audio archives

Reuse `simple_agent` with compact rows carrying a JSON-encoded archive/member
reference in `responses_create_params.metadata.audio_ref`:

```json
{
  "responses_create_params": {
    "input": [{"role": "user", "content": "Please respond to the spoken request."}],
    "metadata": {
      "audio_ref": "{\"archive\":\"alpaca.tar\",\"member\":\"audio/alpacaeval_full/test_0.wav\"}"
    }
  }
}
```

Configure the Gym model server (the process reading the archives):

```yaml
audio_root: /path/to/voicebench
audio_content_order: after_text  # before_text is the compatible default
```

`archive` must name an uncompressed `.tar` relative to `audio_root`, and `member`
must be a normalized relative POSIX path. Archive paths cannot escape the root
through traversal or symlinks. Only regular, non-sparse members are supported;
links, duplicate member names, malformed references, and unknown audio
extensions fail with an explicit error. `audio_ref` is mutually exclusive with
the existing audio metadata keys. No archive extraction is performed.

Gym caches member offsets per archive file identity and uses an independent
file handle for every read. File reads and base64 encoding run outside the async
event loop. Immediately before calling vLLM's `/v1/chat/completions`, the adapter
replaces the reference in its outbound request with an `audio_url` data URI in
the most recent user message. Dataset rows, original Responses input, and normal
saved Responses remain compact; explicitly enabled transport logs still include
the complete outbound payload. The custom vLLM server receives self-contained
audio and does not need archive access. `audio_content_order` applies to all four
audio modes.

Archive audio is unsupported with `is_responses_native: true` or
`use_completions_api: true`.

## `use_completions_api: true`

Use `configs/vllm_model_completions.yaml`. Drives vLLM's text-completions
endpoint instead of chat completions. Two render modes select how the
caller's `messages` list becomes the `prompt` string.

### `render_chat_template: false` (default — raw)

The bytes the caller puts in their message content are the bytes vLLM
sees in `prompt`.

- The messages list must contain at most one optional system message followed
  by exactly one user message. Their content is concatenated with `\n\n` and
  forwarded as `prompt`.
- For `/v1/responses`, a string `input` is accepted directly and forwarded as
  `prompt` after the converter's text-block round-trip.

Rejected on the raw path (with a `ValueError`):

- `tools` — set `render_chat_template: true` (so the chat template can render
  tool definitions into the prompt) or `use_completions_api: false`.
- `metadata.audio_*` — `/v1/completions` is text-only (rejected in both modes).
- multi-turn / assistant / tool messages — render upstream.
- non-text content blocks (images, audio).

### `render_chat_template: true`

Renders the messages list to a prompt string client-side via HF
`AutoTokenizer.apply_chat_template(messages, tokenize=False,
add_generation_prompt=True, tools=..., **chat_template_kwargs)`. The
multi-turn restriction is lifted; tools are passed through to the template
and rendered into the prompt.

| Constraint                | `render_chat_template: false` | `render_chat_template: true` |
|---------------------------|-------------------------------|------------------------------|
| Single user / [system, user] only | required             | **lifted** — full multi-turn ok |
| Assistant / tool turns    | rejected                      | **allowed**                   |
| Tools                     | rejected                      | **allowed** (rendered into prompt; **tool-call output text is NOT parsed by Gym** — `/v1/completions` doesn't run vLLM's tool-call parser, so the caller is on their own to parse tool calls out of the assistant text) |
| Audio / image content     | rejected                      | rejected                      |
| `chat_template_kwargs`    | unused                        | passed through                |

The HF tokenizer is loaded once at server startup. By default it's loaded
from the same identifier as `model`. Override with the `tokenizer:` config
field — useful for base-model setups where the model checkpoint has no
chat template in its tokenizer config: point `tokenizer:` at a sibling
instruct model whose template you want to inherit.

```yaml
model: Qwen/Qwen2.5-7B           # base model, no chat template
use_completions_api: true
render_chat_template: true
tokenizer: Qwen/Qwen2.5-7B-Instruct  # borrow the instruct chat template
```

If the loaded tokenizer has no `chat_template`, the server fails at startup
with a clear error — silent fallback to raw mode would mask a config bug.

### Common to both render modes

`<think>...</think>` blocks come back inline in the completion text and are
extracted by `ChatCompletionsConverter._extract_reasoning_from_content` when results are
converted back to a Response.

When `return_token_id_information: true`, generation token IDs are read from
the native `logprobs.tokens` (`"token_id:<int>"`) entries and prompt token IDs
from `prompt_logprobs` — no separate `/tokenize` round-trip is needed.

### Matching retries in captured Responses turns

With fingerprint parent resolution, `match_responses_reasoning: true` lets a retry match its previous
Responses call even if that call returned only reasoning or an empty message. The setting applies to
every Responses agent on the model server. Enable it only if all agents echo every output item, including
reasoning IDs, summaries, content and empty messages. Clients that drop or rewrite them lose parent links.

Start a fresh capture ledger and keep the same setting and Gym version on every worker. Older workers
ignore the stored setting and can select the wrong parent. Restore only checkpoints created with the same
setting because a restore keeps existing ledger rows. A conflicting setting in the same agent instance
and model server causes `match_responses_reasoning_mismatch`.

Chat Completions and converted Messages calls normally use their own matching rules. If their history
contains reasoning or an empty assistant reply in a scope with reasoning matching enabled for Responses,
capture rejects the lookup with the same reason. This prevents linking to an older turn by mistake.
When an agent switches model servers, each server checks the echoed history using its own setting. A match on another server starts a fresh prompt with `model_server_changed`. It never reuses the other server's tokens.
Source-history matching and the served response are unchanged.

### Comparing reasoning in captured Chat tool turns

`match_chat_tool_reasoning: true` lets the capture matcher compare an
assistant tool reply that starts with one `<think>...</think>` block with
an echo of the same text in `reasoning_content`. The comparison requires
the same thinking, visible text, and tool calls, including argument key order.
Requests and replies retain their original format. Responses and Messages
endpoints do not use this comparison.

Enable this at the beginning of a fresh capture lineage after checking that
the model's Chat renderer treats these forms equivalently. Existing capture
rows retain the fingerprints recorded when they were written.

### Matching Hermes parallel tool IDs with `fingerprint` parent resolution

Set `match_hermes_parallel_tool_ids: true` alongside `match_chat_tool_reasoning: true` on a
fresh Chat capture lineage with `parent_resolution: fingerprint` and a renderer that omits tool-call IDs. This matches
Hermes's exact deterministic aliases for a reasoning-bearing assistant turn
with a complete parallel batch of `chatcmpl-tool-…` IDs. The echoed batch must bind every result to its own call
in order. Tool names, argument order and values, and visible text still have to
match. Model requests, replies, and terminal attribution retain their original IDs.
Qualify the renderer and a parallel-tool replay before enabling this setting.

## Turn priority

With `priority_by_turn: true`, every engine call carries vLLM's request `priority`, set to minus the number of assistant messages in the call's history: 0 for the first model call of a rollout, -1 for the second, and so on. Serve the engine with `--scheduling-policy priority` (vLLM runs a smaller priority first and preempts it last), and the later model calls of rollouts already in flight are scheduled before the first model calls of new ones, so started rollouts finish sooner when the engine is saturated. Without that policy the value does not change scheduling.

```yaml
priority_by_turn: true
```

| Route | Priority sent |
|-------|---------------|
| `/v1/chat/completions` | counted from `messages` |
| `/v1/responses` (converted to chat) | counted from the converted `messages` |
| `use_completions_api: true` | counted from `messages` before they are rendered to `prompt` |

A `priority` set in `extra_body` or a request's `metadata.extra_body` is sent unchanged. With `dynamo_frontend: true`, whose frontend refuses an unknown top-level field, the priority rides in the request's `nemo_rl:gym:` annotation. The flag is rejected with `is_responses_native: true`.

## Example run config

VLLMModel connects NeMo Gym to a vLLM server that you start and manage yourself. Spin up a vLLM server in a separate terminal (see the [vLLM docs](https://docs.vllm.ai/)), then point NeMo Gym at it.

```bash
gym env start \
    --resources-server example_single_tool_call \
    --model-type vllm_model \
    --model-url http://0.0.0.0:10240/v1 \
    --model <your-model> \
    --model-api-key dummy_key &> temp.log &
```

View the logs
```bash
tail -f temp.log
```

Once you see that server instances are up, call the server. If you see a model response here, then everything is working as intended.
```bash
python responses_api_agents/simple_agent/client.py
```


## HTTP attempt limits

The existing client controls are available as model configuration:
`max_http_attempts` bounds retryable HTTP-status attempts (default: the shared
client limit). Set `max_num_tries: 1` when the caller owns retries to disable
both HTTP-status and inner transport retries. For an explicit single attempt,
set both to `1`. The existing zero rate-limit wait budget is unchanged, so 429
and 503 responses do not extend the configured HTTP attempt count.

These settings also apply after endpoint-file rebinding.
`request_timeout_seconds` bounds each HTTP attempt; it is not an overall
agent retry budget. Agent-level retries remain separately configured.
