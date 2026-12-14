# ACI-Bench Resources Server

Stateless jury grading for [ACI-Bench](../../benchmarks/aci_bench/README.md), composed with Gym's simple agent. The server performs no policy inference itself and owns no tools or sandbox.

Each judge in `judges` reads the dialogue, the policy model's note and the reference note, and rates accuracy, completeness and clarity from 1 to 5. The row's `jury_score` is the mean of all ratings, on the 1–5 scale; the Gym reward is `(jury_score - 1) / 4`. The row also carries the mean per criterion (`jury_accuracy`, `jury_completeness`, `jury_clarity`), the mean per judge, every judge's ratings and explanations with the model that gave them, and ROUGE-1, ROUGE-2 and ROUGE-L F-measures against the reference note. The benchmark README states the protocol and how it differs from MedHELM's.

The scoring logic is in `verification.py`: answer extraction, the jury prompt, rating parsing, the score arithmetic, ROUGE and the aggregate metrics. It calls no model and imports without the server. `app.py` wires the route, asks the judges and reports failures.

Judges are asked one after another, so that each parsed verdict is bound to the judge call before it. A malformed reply is asked again, up to `judge_max_attempts`; transport errors are retried by `call_judge`. A judge that stays unavailable or unusable masks the row as `judge_failed`: the row is never scored on part of the jury. An empty policy answer is an unmasked row with the lowest rating and no judge call. Stateless reverification is supported.

`VERIFIER_FIXTURE` exports offline full, zero and malformed cases. The fixture scripts only the judges' HTTP replies; it runs the real verifier, parser included. Unit tests also cover the jury arithmetic, the prompt, answer extraction, rating forms, retries, masked failures, the recorded grading, ROUGE and aggregation, and `tests/test_verification.py` tests the scoring module on its own. The five committed example tasks are synthetic.

```bash
gym env test aci_bench
gym env test --resources-server aci_bench
pytest tests/unit_tests/benchmarks/test_aci_bench_prepare.py
```

The jury prompt is copied without change from Apache-2.0 HELM at commit `63754d05db6f874e41a395880fb573890a13e791`; see `prompts/NOTICE`. The implementation remains `verified: false`; the benchmark's validation record gives the evidence.
