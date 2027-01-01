# CodiEsp Resources Server

Stateless, 100% deterministic ICD-10 diagnosis coding verifier for [CodiEsp](../../benchmarks/codiesp/README.md), composed with Gym's simple agent. The server calls no LLM judge, uses no external network, and owns no tools or sandbox.

Given a clinical case report, the policy model outputs a JSON object `{"codes": ["..."]}` listing the applicable ICD-10-CM diagnosis codes. The verifier extracts and normalizes predicted codes, deduplicates repeats, counts malformed items as false positives, and computes exact set overlap (`f1`, `precision`, `recall`, `exact_match`, `tp`, `fp`, `fn`) alongside 3-character ICD-10 category overlap (`category_f1`, `category_precision`, `category_recall`, `category_tp`, `category_fp`, `category_fn`).

- `task_data.py` declares the shared task schema (`case_id`, `clinical_case`, `expected_codes`, `split`, `language`) and canonical ICD-10-CM code normalization (`normalize_icd10_code`).
- `verification.py` holds all parsing, scoring, and aggregation logic: strictly $O(N)$ reasoning-block stripping and Markdown/brace parsing, sentinel-guarded JSON `"codes"` extraction (so explicit empty `"codes": []` or `"codes": null` returns `codiesp:empty_response` without leaking codes from other JSON keys), non-JSON fallback (`Final Answer:` or plain text), row-level F1 (`reward`), and corpus-level micro-P/R/F1 (`aggregate_metrics`).
- `app.py` wires `/verify` and `/aggregate_metrics`, exports `VERIFIER_FIXTURE` (with `full_reward`, `zero_reward`, `determinism`, and `malformed` cases), and supports stateless reverification (`ReverifyMode.STATELESS`).

```bash
gym env test codiesp
gym env test --resources-server codiesp
pytest tests/unit_tests/benchmarks/test_codiesp_prepare.py
```

The five committed example tasks in `data/example.jsonl` are synthetic clinical vignettes written for this repository. See `SOURCE_LICENSE` and `ATTRIBUTIONS.md` for CodiEsp v1.4 (CC-BY-4.0) dataset provenance. The implementation remains `verified: false`; the benchmark's validation record gives the evidence.
