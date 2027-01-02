# SGLang model server

This Responses-API model server connects NeMo Gym to an SGLang server managed
outside Gym. It preserves the exact prompt IDs, sampled token IDs, and sampled
token logprobs required by token-level RL training.

The adapter currently renders the chat template locally and calls SGLang's
native `/generate` endpoint with `return_logprob=true`. Gym's public
Chat-Completions response contract does not guarantee exact sampled integer
token IDs, so moving this transport to `/v1/chat/completions` would currently
lose a required training invariant. If that endpoint gains a stable
token-ID/logprob contract, the transport can change without changing the
session-splice or context-overflow rules below.

For a multi-turn session, the adapter caches the token sequence and splices
each prior assistant turn's exact sampled IDs into the next prompt. It never
re-tokenizes those sampled turns. Tools and chat-template kwargs must therefore
remain fixed for the life of a session; the adapter fails loudly if they
change. If a prompt already fills `context_length`, the adapter returns a
terminal response with `finish_reason="length"` instead of truncating the
prefix. Both behaviors preserve the trainer's prefix contiguity invariant.

The session cache is process-local. Run one Gym worker per model-server
instance, or provide sticky routing that keeps every turn of a session on the
same worker. Preserve the session cookie throughout the rollout. A continuation
returns HTTP 409 if its sampled state was evicted or its history was edited.
Start a new session for an independent trajectory.

## Configuration

See `configs/sglang_model_for_training.yaml`.

- `base_url`: the SGLang URL; either a bare server URL or one ending in `/v1`.
- `model`: a tokenizer/model identifier available to the Gym server.
- `context_length`: the SGLang server's total context limit.
- `sglang_chat_template`: optional inline copy of the server/training template.
- `sglang_chat_template_path`: optional path to the exact server chat template.
- `sglang_tool_format`: `hermes` or `qwen3_coder`.
- `trust_remote_code`: forwarded to the local tokenizer loader; defaults to
  `false`.

The component lock pins `transformers==5.17.0` under Gym's shared dependency
policy. Use the tokenizer and chat template selected for training: the adapter
sends their exact integer token IDs to SGLang's `/generate` endpoint. The
serving environment can use its own Transformers version. The example config
leaves `context_length` mandatory (`???`) so a mismatched server limit cannot
be selected silently.

On calls carrying the training framework's sampling values, the model server
checks the merged request, including server defaults and `metadata.extra_body`.
Active `top_k` filtering and nonempty `stop` sequences return HTTP 409 before
generation. Omit `top_k` or set it to `null` or `-1`. Per-task reasoning effort
is unsupported and also returns HTTP 409. Ordinary requests and calls with
`/ng-sampling/null` keep their own sampling settings.

## CPU-only tests

From the Gym checkout:

```bash
uv run --project responses_api_models/sglang_model --locked python -m pytest responses_api_models/sglang_model/tests
```

The tests exercise chat-template rendering and use a fake SGLang HTTP client.
They run on CPU without model weights.
