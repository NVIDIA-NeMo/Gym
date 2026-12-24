# commercebench_consumer

A Harbor task-folder entry run through the generic `harbor` environment server. The other entry is
[`commercebench_merchant`](../commercebench_merchant/README.md).

```sh
gym dataset pull commercebench_consumer
gym eval run commercebench_consumer --agent opencode_agent --sandbox opensandbox \
  --config environments/harbor/commercebench_consumer/harbor_opensandbox.yaml \
  --model-type openai_model --model <model> --model-url <url>
```

`dataset.toml` here declares the source. The pull fetches it into this folder (the task folders and `manifest.toml`
are gitignored beside this README), and the commands above resolve the entry name to this folder.

## Source

| | |
| --- | --- |
| Dataset | `mercor/commercebench-consumer` on Harbor's package store (PLACEHOLDER: digest pending publish) |
| License | PLACEHOLDER |

## Deployment

- **OpenSandbox.** The tasks are Compose groups, which need `networking.enabled` and
  `networking.loopback_forwarding`; `harbor_opensandbox.yaml` sets both.
- **Image builds.** Prepare builds images from the task folders, so it needs a `builds.repository` that OpenSandbox
  can pull from (see the configuration reference, "Harbor image builds").
- **Judge.** `REWARDKIT_JUDGE` is required. For any OpenAI-compatible endpoint that supports tool calls, set
  `REWARDKIT_JUDGE=litellm_proxy/<model>` with `LITELLM_PROXY_API_BASE` and `LITELLM_PROXY_API_KEY`; for a
  provider's own API, set an `openai/`, `anthropic/` or `gemini/` model with its API key.

## Known limits

- **No rollout yet.** Gym's prepare passes on every task; no rollout has run through Gym.
