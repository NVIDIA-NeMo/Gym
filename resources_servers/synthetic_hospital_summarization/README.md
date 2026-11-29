# Synthetic Hospital Summarization Resources Server

Stateless, deterministic scoring for [Synthetic Hospital whole-patient summarization](../../benchmarks/synthetic_hospital_summarization/README.md), composed with Gym's simple agent. The server performs no model inference and owns no tools or sandbox.

The summary is read from the policy model's answer and scored by the share of the task's must-include findings it mentions (`finding_recall`, which is also the reward). The row also carries the omission rate, the counts of findings present and in all, ROUGE-L against the reference narrative, a sentence-level hallucination rate against the chart, the summary's word count and the summary that was scored. The benchmark README states the protocol and how it differs from the source's.

- `verification.py` holds the scoring logic: answer extraction, the output parser and the metrics. It calls no model and imports without the server.
- `matcher.py` is the source's abbreviation-aware matcher.
- `task_data.py` declares the task fields and reads the finding names, as the source does.
- `app.py` wires the route.

An empty answer is an unmasked row with a score of zero. Stateless reverification is supported.

`VERIFIER_FIXTURE` exports offline full, zero and malformed cases that run the real verifier. Unit tests cover the matcher against outputs of the original, the parser, the metrics, answer extraction, required task fields and aggregation, and `tests/test_verification.py` tests the scoring module on its own. The five committed example tasks are written for this repository.

```bash
gym env test synthetic_hospital_summarization
gym env test --resources-server synthetic_hospital_summarization
pytest tests/unit_tests/benchmarks/test_synthetic_hospital_summarization_prepare.py
```

The matcher, the parser, the metrics and the reading of finding names are adapted from MIT-licensed Synthetic Hospital at commit `911f34c4ac65a508543c4b3b90c373a0cd16534d`; each file names its source, and the notice is in `ATTRIBUTIONS.md`. The implementation remains `verified: false`; the benchmark's validation record gives the evidence.
