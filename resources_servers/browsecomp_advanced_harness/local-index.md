# Use a local evidence index

Set `search_provider: local_index` and `local_index_url: http://127.0.0.1:8765`
in the resources-server configuration. `elasticsearch` remains an alias for the
historical provider configuration. The adapter is responsible for embedding and
index access. No Tavily or Exa credential is required for this provider.

The local adapter accepts POST `/search` with `{"query": "..."}` and returns
`results` containing `id`, `url: index://...`, optional `title`, and `text`.
POST `/browse` accepts `{"urls": ["index://..."]}` and returns `results` with
`url` and `text`. Both endpoints must resolve evidence from the local corpus.

The harness rejects non-loopback adapter URLs and external browse URLs. It does
not follow adapter redirects, use proxy environment variables, or read/write the
shared web-provider content cache for this provider. These are evidence-access
controls; the configured model/judge endpoint may still be a remote inference
service. Preserve prompts/model settings when comparing retrieval providers.

Metrics distinguish search tool calls, individual decomposed index queries, and
browse lookups through `num_index_search_calls`, `num_index_queries`, and
`num_index_browse_lookups`. The first two can differ because one search tool call
accepts a list of queries. Search result text retains the existing formatting and
length budgets. A failed local lookup does not fall back to the web.
