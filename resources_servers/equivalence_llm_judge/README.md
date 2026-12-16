# Equivalence LLM-as-judge Resources Server

### Overview
Uses an LLM as a judge to compare a model’s generated answer against the expected answer.

Prompt and labels are configurable via config.

An example dataset for this resources server can be found at:
https://huggingface.co/datasets/nvidia/Nemotron-RL-knowledge-openqa 

### Key config fields
- `judge_system_message`: optional system message. If omitted, no system message is added.
- `judge_prompt_template` (required): user prompt template. Placeholders: `{question}`, `{expected_answer}`, `{generated_answer}`.
- `judge_equal_label` / `judge_not_equal_label`: labels the judge must output. Defaults to `[[A=B]]` and `[[A!=B]]`.
- `check_twice_swap` (bool, default false): if true, after an initial equal verdict, performs a second judge call swapping expected and generated answers to reduce bias.
- `reward_if_swap_fails` (float, default 0.0): reward to assign if the second (swap) pass disagrees (i.e., fails). You may set this to -1.0 or other value to catch it on the training side..
- `use_per_record_regex` (bool, default true): if true, use per-record regex from `template_metadata.output_regex` to extract answers. Enables mixed datasets with different answer formats. Safe to enable - falls back to global regex when no per-record regex present.
- `check_full_generation_on_fail` (bool, default true): if true, when regex extraction fails, retry with full generation (no regex) for partial credit. Only activates when per-record regex exists.
- `reward_if_full_generation_succeeds` (float, default 0.5): reward when full generation check succeeds after extraction failure. Set to 1.0 for full credit.
- `extraction_length_threshold` (int, default 120): skip regex extraction when expected answer exceeds this length. Use full generation instead. Only applies when per-record regex is present. Set to null to disable.

### Empty answers, answer-length guard, and judge recovery

Missing assistant messages and empty or whitespace-only final assistant text
score zero without a judge call, with `failure_reason: empty_final_answer`.
The full response is retained, including any reasoning. This check applies before
regex extraction, so nonempty answers still use the existing extraction and
full-generation fallback logic even when a regex produces an empty match.

`max_answer_chars` is optional and defaults to `null` (no limit) for every dataset.
To protect a judge endpoint from oversized answers, set it on the resources server:

```yaml
equivalence_llm_judge:
  resources_servers:
    equivalence_llm_judge:
      max_answer_chars: 100000
```

When enabled, longer final assistant answers score zero without a judge call.
The full response is retained, with `failure_reason` starting with
`final_answer_too_long`. The check counts characters in the last assistant message
before regex extraction, excludes reasoning and earlier messages, and does not
stop generation early. Enabling the limit changes reward assignment, so choose it
explicitly in the configuration for your workload (evaluation, synthetic data
generation, or RL).

If judge calls exhaust their retries, the shared judge failsafe saves the policy
response in the failures sidecar as `judge_failed`, excluded from scored aggregates.
Recover these rows with `gym eval reverify --judge-failed-only` and the same
verifier/judge configuration. Successful grades are preserved. This applies to
new sidecar-tagged failures; older in-band `JUDGE_ERROR` rows require migration
before using it. A run with pending grades is incomplete.

Set `mask_unresolved_judgments: true` to mask judge replies containing both verdict
labels, or a reply that reports an unfinished or failed status even though it contains
a label. It reads all text blocks of the completed final assistant message.
A commentary-only reply, an incomplete final message, or an explicit response error
is also unresolved. The verifier records these as `judge_unparseable` for rejudging. Repeating
the same label still yields a usable verdict. The option defaults to `false`, which
keeps the last matching label when the judge gives conflicting verdicts.

### Input schema
Accepts the same outer request structure as other resources servers:
- `responses_create_params`: the original model query (used here to extract a question/context string from user messages for the judge prompt).
- `response`: the model output in OpenAI Responses schema. The last assistant message text is used as the generated answer.
- `expected_answer`: gold answer to compare against.

### Example config
```yaml
equivalence_llm_judge:
  resources_servers:
    equivalence_llm_judge:
      entrypoint: app.py

equivalence_llm_judge_simple_agent:
  responses_api_agents:
    simple_agent:
      entrypoint: app.py
      resources_server:
        type: resources_servers
        name: equivalence_llm_judge
      model_server:
        type: responses_api_models
        name: openai_model
      datasets:
      - name: sciq_validation
        type: example
        jsonl_fpath: resources_servers/equivalence_llm_judge/data/sciq_validation.jsonl
```

### Usage
Spin up with a judge model and prompt:
```bash
gym env start \
  --resources-server equivalence_llm_judge \
  --model-type openai_model \
  +equivalence_llm_judge.resources_servers.equivalence_llm_judge.judge_responses_create_params.max_output_tokens=8192 \
  +equivalence_llm_judge.resources_servers.equivalence_llm_judge.judge_system_message="You are a careful arbiter." \
  "+equivalence_llm_judge.resources_servers.equivalence_llm_judge.judge_prompt_template='<|Problem|>\n{question}\n\n<|Gold|>\n{expected_answer}\n\n<|Prediction|>\n{generated_answer}\n'"
```

The judge is the policy model (`configs/equivalence_llm_judge.yaml` sets `judge_model_server.name: policy_model`). The command gives the judge 8192 output tokens because a reasoning model can spend thousands of tokens reasoning before it writes the `[[A=B]]`/`[[A!=B]]` verdict, and a judge reply with no verdict, or one cut at this limit, masks the row (`judge_unparseable`) instead of grading it.

Then query via any agent; verification happens with `/verify` on this server when evaluating rollouts.

For our tests we used Gemma3-27B-it.  
You should always check the license of your chosen judge model to make sure your use case comply with it.

### Notes
- By default (`check_twice_swap=false`), the server performs a single judge pass. If the verdict is equal, reward is 1 and one evaluation is returned; if not equal, reward is 0 and one evaluation is returned.
- If `check_twice_swap=true` and the first pass is equal, a second pass is performed with expected and generated answers swapped. Reward is 1 only if the second pass is also equal; otherwise `reward_if_swap_fails` is used (default 0.0). In the double-check case, two evaluations are returned.
- If a judge pass's output doesn't include either label, or the judge reply was cut off (`status: incomplete`), the pass gives no grade: verification raises `JudgeError` with `failure_kind` `judge_unparseable`, the shared judge failsafe masks the row (`mask_sample=true`) and routes it to the failures sidecar for re-judging.
- A length stop (`max_output_tokens` with zero output tokens) scores not equal. A content-filter stop gives no grade. If a full-generation rescue pass gives no grade, its partial credit is still unknown, so the row is masked for re-judging.
- A row without an `expected_answer` is masked (`failure_kind` `verifier_error`) without calling the judge. An empty final answer, or one longer than `max_answer_chars`, is still scored 0.
- **OpenQA support (enabled by default)**: The server now enables per-record regex extraction (`use_per_record_regex=true`), full generation rescue (`check_full_generation_on_fail=true`), and length-based thresholds (`extraction_length_threshold=120`) by default. These features only activate when `template_metadata.output_regex` is present, making them safe for all datasets. They reduce false negatives from regex extraction failures while maintaining backward compatibility.

## Licensing
Code: Apache 2.0   
Data: CC-BY-NC-3.0 (Examples from https://huggingface.co/datasets/allenai/sciq)


