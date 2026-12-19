# FrontierScience Judge

Single-pass LLM-judge resource server for FrontierScience grading. It supports
two modes:

- `judge_mode: olympiad` for FrontierScience-Olympiad free-form answer
  equivalence.
- `judge_mode: research` for FrontierScience-Research 10-point rubric scoring,
  with `reward = 1.0` when the parsed score is at least
  `rubric_pass_score_threshold` (`7.0` by default).

The default mode mirrors NeMo Skills' `frontierscience-olympiad` benchmark
verification pipeline:

- The judge sees the problem, attempted answer, and reference answer in a
  single prompt and returns `Judgement: YES` or `Judgement: NO` on its
  final line.
- The verdict is parsed by anchoring on the last `Judgement:` occurrence
  (matching Skills' `is_correct_judgement`).
- The default judge prompt is verbatim Skills'
  `nemo_skills/prompt/config/judge/frontierscience-olympiad.yaml` (sourced
  from the [FrontierScience paper](https://cdn.openai.com/pdf/2fcd284c-b468-4c21-8ee0-7a783933efcc/frontierscience-paper.pdf)
  page 13). The path is configurable via `judge_prompt_path` so other
  free-form-grading benchmarks can reuse this server with their own prompt.
- Research mode uses `prompts/research_judge.yaml`, which asks the judge for
  the paper's numeric `VERDICT: <total_points>` (Appendix B, page 14).
  Correctness is computed from the numeric score at the configured threshold.
  Research accepts a final numeric `VERDICT` line or a response containing only
  a number on the rubric scale. Judges with incomplete
  responses or invalid scores raise `JudgeError` and are routed to the failure
  sidecar, preserving the policy answer for judge-only recovery.
- Olympiad mode: a judge reply with no `Judgement: YES` or `Judgement: NO`
  line scores 0 and sets `invalid_judge_response`. Set
  `unparseable_verdict_policy: mask` (default `zero`) to raise `JudgeError`
  instead, so the row is masked and routed to the failure sidecar like an
  invalid Research score.
- Research configuration sets high reasoning effort and no explicit token cap;
  provider limits still apply. Chat Completions forwards the reasoning effort
  and omits token-limit fields when `max_output_tokens` is null.

The judge is invoked once per attempt (no two-order A/B comparison). Output
fields: `reward` (1.0 if `YES`, else 0.0), `verdict` (`YES`/`NO`/`null`),
`extracted_answer` (the model's post-thinking text), `judge_output` (the
judge's full text), and in research mode `rubric_score` plus
`rubric_score_normalized`. `mean/rubric_score` reports the mean raw points
(0–10 for the Research benchmark), while `pass@1[avg-of-k]/accuracy` reports
solved rate across repeats and `pass@1[avg-of-k]/rubric_score` retains the
normalized percentage metric.

## Example usage

```bash
# Running servers
gym env start \
    --model-type vllm_model \
    --resources-server frontierscience_judge

# Collecting rollouts (5-example smoke test)
gym eval run --no-serve \
    --agent frontierscience_judge_simple_agent \
    --input resources_servers/frontierscience_judge/data/example.jsonl \
    --output results/frontierscience_judge_rollouts.jsonl \
    --num-repeats 1
```

The default `judge_model` config points at the public NVIDIA inference
API (`https://integrate.api.nvidia.com/v1`) and `openai/gpt-oss-20b`,
reading the key from `NVIDIA_API_KEY`. To swap in a different judge
endpoint — for example, the original Skills configuration of
`o3-mini-2025-01-31` via `api.openai.com` — override the top-level
`judge_base_url` / `judge_api_key` / `judge_model_name` vars in
`configs/frontierscience_judge.yaml`.

For Nemotron-3-Nano and other reasoning models, start vLLM with
`--reasoning-parser deepseek_r1` so `<think>...</think>` is stripped at
the model edge — the server's verdict parsing assumes the answer text
follows the closing `</think>` tag.

## Verification flow

```
model output ──reasoning-parser──> generation
                                        │
                                        ▼
       judge_prompt = template.format(question=…, expected_answer=…, generation=…)
                                        │
                                        ▼
                              call judge model (single pass)
                                        │
                                        ▼
                            parse last "Judgement: YES|NO"
                                        │
                                        ▼
                              reward = 1.0 if YES else 0.0
```
