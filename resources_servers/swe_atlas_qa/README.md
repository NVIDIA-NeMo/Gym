# SWE Atlas Codebase Q&A

Runs the 124 Codebase Q&A tasks from [Scale AI's SWE Atlas](https://github.com/scaleapi/SWE-Atlas)
([paper](https://arxiv.org/abs/2605.08366), Apache-2.0) through `harness_agent`. Each task asks an agent to
investigate a repository and write an answer to `/logs/agent/answer.txt`. The original upstream rubric evaluator
grades it in a separate sandbox. These tasks are evaluation-only: keep them and their trajectories out of training.

## Setup

```bash
python -m resources_servers.swe_atlas_qa.prepare
```

This fetches the pinned upstream revision and writes the gitignored `data/benchmark.jsonl`. Rubrics and reference
answers stay in the server's private cache and never enter the agent sandbox.

Set:

- `SWE_ATLAS_HARNESS_BUNDLE`: a tarball with `nemo_gym/`, the chosen `responses_api_agents/<agent>/` package and the
  harness runtime. Set `SWE_ATLAS_HARNESS_PYTHON` if the sandbox Python is not `python3`.
- `policy_base_url`, `policy_model_name` and `policy_api_key` for the policy endpoint.
- `SWE_ATLAS_JUDGE_BASE_URL`, `SWE_ATLAS_JUDGE_MODEL` and, if needed, `SWE_ATLAS_JUDGE_API_KEY` for the rubric judge.
- `SWE_ATLAS_GYM_MODEL_HOST`: this machine's IP, reachable from the task sandbox.
- The OpenSandbox provider connection settings.

## Run

```bash
gym eval run --benchmark swe_atlas_qa --split benchmark --output runs/swe-atlas/rollouts.jsonl \
  +use_absolute_ip=true \
  "+policy_model.responses_api_models.vllm_model.extra_body={max_tokens:${POLICY_MAX_OUTPUT_TOKENS}}"
```

Set a per-call output cap that fits the endpoint's context. Harnesses that send their own cap use `agent_kwargs`
instead (`max_tokens` for Hermes, `max_output_tokens` for SimpleStrands, OpenCode, Pi, Prime, OpenClaw and KiloCode).

The default harness is OpenCode. To pick another:

```yaml
swe_atlas_qa_agent:
  responses_api_agents:
    harness_agent:
      agent: pi
      agent_kwargs:
        model: ${policy_model_name}
        command: pi
        timeout: 10800
```

When replacing OpenCode's `agent_kwargs`, keep `opencode_config.permission.external_directory` allowing `/logs/*` and
`/tmp/*`, or it cannot write the answer file.

## Score

`reward` is the upstream binary strict pass. `agg_score` is the fraction of scored rubrics passed. A missing or empty
answer scores 0. Infrastructure failures are masked (`mask_sample=true`).
