# Synthetic Hospital Summarization v2 Resources Server

Stateless, length-capped 4-way semantic + polarity-aware LLM-judge grading for [Synthetic Hospital whole-patient summarization v2](../../benchmarks/synthetic_hospital_summarization_v2/README.md), composed with Gym's simple agent. The server performs no policy inference itself and owns no tools or sandbox.

Before judging, the summary extracted from the policy answer is deterministically capped to `max_sentences` (default `10`) and `max_words` (default `250`) so models cannot inflate recall through verbosity while keeping smooth RL rewards. The judge then classifies every item in `must_include_findings` strictly from the capped summary into `SUPPORTED`, `OPPOSITE_POLARITY`, `NOT_DOCUMENTED`, or `MISSING`. The reward (`semantic_recall`) is the fraction of findings labeled `SUPPORTED`.

- `verification.py` holds the scoring logic: answer extraction, JSON/plain-text summary parsing, clinical-aware sentence splitting, deterministic length capping, judge prompt assembly, 4-way label parsing, ROUGE-L, grounding overlap, and metric aggregation. It calls no model and imports without the server.
- `task_data.py` declares the unhinted task fields and extracts finding names (omitting `key_findings_hint` and `structured_hints`).
- `prompts/judge.txt` holds the 4-way semantic + polarity-aware rubric prompt.
- `app.py` wires the route, invokes `call_judge` under `observe_llm_judge_grading`, retries malformed replies up to `judge_max_attempts`, and masks persistent judge failures as `judge_failed`.

An empty summary is scored `0.0` (`missing_rate = 1.0`) without calling the judge. Stateless reverification is supported.

`VERIFIER_FIXTURE` exports offline full, zero, and malformed cases that script only the judge's HTTP reply while exercising the real parser, length capper, and verifier. Unit tests cover summary parsing, clinical sentence splitting, dual sentence/word capping, 4-way label parsing, mocked HTTP judge calls, retries, masked failures, observability bindings, and unhinted prompt checks. The five committed example tasks are synthetic and unhinted.

```bash
gym env test synthetic_hospital_summarization_v2
gym env test --resources-server synthetic_hospital_summarization_v2
pytest tests/unit_tests/benchmarks/test_synthetic_hospital_summarization_v2_prepare.py
```

The EHR chart assembly, finding-name extractor, output parser, and ROUGE-L/overlap helpers are adapted from MIT-licensed Synthetic Hospital at commit `911f34c4ac65a508543c4b3b90c373a0cd16534d`; see `SOURCE_LICENSE` and `ATTRIBUTIONS.md`. The implementation remains `verified: false`; the benchmark's validation record gives the evidence.
