# CodiEsp ICD-10 diagnosis coding

Deterministic medical-coding benchmark built on the **CodiEsp-D** diagnosis coding subtrack of CodiEsp v1.4 (Miranda-Escalada et al., CLEF eHealth 2020), scored by exact ICD-10 code-set overlap with zero LLM judge calls. The verifier is the [`codiesp` resources server](../../resources_servers/codiesp/README.md).

## Measurement contract

### Provenance

- **Dataset:** CodiEsp v1.4 (Clinical Case Coding in Spanish, CLEF eHealth 2020), pinned to Zenodo record `3837305` (`https://zenodo.org/api/records/3837305/files/codiesp.zip/content`), SHA-256 verified (`52b290233906a2eb589ac7b1d9429adeac88f6a9cae8b0d3c180504afbe61688`).
- **License:** `CC-BY-4.0` ([SOURCE_LICENSE](../../resources_servers/codiesp/SOURCE_LICENSE)). No dataset files are committed to this repository; `prepare.py` downloads and verifies the Zenodo archive locally.
- **Track and language:** Canonical benchmark evaluates **CodiEsp-D** (diagnosis codes from `{split}D.tsv`) on the release's shipped English machine translations (`text_files_en/`, `--language en`), matching Nemotron Health Pulse `codiesp_icd10`. Original Spanish case reports (`text_files/`) are also supported via `--language es`.
- **Splits:**
  - `test` (canonical benchmark split): **250** clinical case reports, **2,842** gold ICD-10 diagnosis codes (~11.37 codes/case; min 1, median 10, max 35).
  - `dev` (`--split dev`): **250** clinical case reports, **2,677** gold ICD-10 diagnosis codes (~10.71 codes/case).
  - `train` (`--split train`, suitable for RL post-training): **500** clinical case reports, **5,639** gold ICD-10 diagnosis codes (~11.28 codes/case).

### Task

- The policy model receives a system message and one user message (`prompt.yaml`) containing the clinical case report (`clinical_case`) and asking for all documented ICD-10-CM diagnosis codes (diagnoses only, not procedures, coded to the highest documented specificity including 7th character where applicable) as a JSON object `{"codes": ["..."]}`.
- Format-example placeholders (`["Q99.9", "P96.9"]`) were verified absent from all CodiEsp-D splits (`train`, `dev`, `test`) both as exact codes and as 3-character categories (`Q99`, `P96`), so echoing the example scores `0.0`.
- `expected_codes` is never shown to the policy model.

### Deterministic scoring and normalization

- **No LLM judge:** Scoring is 100% deterministic, zero-cost, and stateless (`ReverifyMode.STATELESS`).
- **Answer extraction:** Reads the last assistant message, strips `<think>` / `<thinking>` reasoning blocks in linear time, and extracts the explicit JSON `"codes"` field.
  - **Sentinel guard:** When a JSON object includes an explicit `"codes"` key whose value is empty (`[]`, `null`, `""`, `{}`), the prediction is empty (`reward = 0.0`, `failure_kind = "codiesp:empty_response"`) and never leaks codes from unrelated JSON fields (such as `"notes"`).
  - **Fallback:** When no `"codes"` key is present (e.g., plain text or `Final Answer: [...]`), the parser extracts ICD-10 tokens after the last `Final Answer:` marker (or from the whole response when no marker is present).
- **ICD-10 normalization:** Codes are uppercased, whitespace-trimmed, deduplicated, and canonicalized to standard dotted ICD-10-CM form (`^[A-Z][0-9][0-9A-Z](?:\.?[0-9A-Z]{1,4})?$`; 3-character categories such as `R69` stay dotless, and 4–7 character codes insert the dot after character 3, so `e119`, `e11.9`, and `E11.9` all normalize to `E11.9`).
  - Duplicate predicted codes are counted in `duplicate_code_count` and do **not** inflate true positives or F1.
  - Invalid/malformed strings in an explicit JSON `"codes"` array are counted in `invalid_code_count` and penalized as false positives (`fp`).
- **Row-level metrics:**
  - `reward = f1`: per-case exact-code F1 in `[0.0, 1.0]` (smooth reward signal for RL).
  - `precision`, `recall`, `f1`, `exact_match`, `tp`, `fp`, `fn`, `predicted_count`, `gold_count`.
  - Diagnostic 3-character ICD-10 category overlap: `category_f1`, `category_precision`, `category_recall`, `category_tp`, `category_fp`, `category_fn`.
  - Parsing diagnostics: `invalid_code_count`, `duplicate_code_count`, `predicted_codes`, `invalid_codes`, `answer_truncated`.
- **Aggregate metrics (`/aggregate_metrics`):**
  - **Primary metric (`micro_f1`):** official CodiEsp corpus micro-F1 computed from summed `tp`, `fp`, and `fn` across all unmasked rows, alongside `micro_precision`, `micro_recall`, `mean/f1` (macro F1), `category_micro_f1`, `mean/category_f1`, and `empty_answer_rate`.

### Run conditions

- Sampling: temperature `0.0` and `16,384` output tokens, one repeat (`config.yaml`). Reasoning models often emit lengthy clinical coding rationales; `16,384` tokens avoids premature cutoffs on dense case reports.

### Comparability notes and limitations

- **CIE-10-ES 2018 vs US ICD-10-CM:** CodiEsp-D gold annotations use the Spanish 2018 clinical modification of ICD-10 (CIE-10-ES 2018). Most codes match US ICD-10-CM spellings exactly, while a small minority reflect 2018 edition or Spanish-adaptation conventions.
- **Machine-translated English case reports:** The canonical split uses the English sentence-split machine translations distributed inside Zenodo v1.4 (`text_files_en/`), matching Health Pulse `codiesp_icd10`. Use `--language es` for original Spanish clinical cases.
- **Public corpus:** CodiEsp has been publicly available since 2020; treat absolute scores as an open benchmark rather than a held-out clinical audit.

## Prepare and validate

```bash
gym eval prepare --benchmark codiesp
gym env validate codiesp
gym env test codiesp
gym env test --resources-server codiesp
pytest tests/unit_tests/benchmarks/test_codiesp_prepare.py
```

To also prepare the `train` (500 cases) or `dev` (250 cases) splits, or original Spanish (`--language es`):

```bash
python benchmarks/codiesp/prepare.py --split train
python benchmarks/codiesp/prepare.py --split dev
python benchmarks/codiesp/prepare.py --split test --language es
```

Benchmark data stays out of Git; the five committed example tasks in `resources_servers/codiesp/data/example.jsonl` are synthetic clinical vignettes written for this repository.

## Run

```bash
gym eval run --benchmark codiesp --config model.yaml \
  --split benchmark --output results/codiesp/rollouts.jsonl \
  ++observability_enabled=true \
  ++model_call_capture_dir="$PWD/results/codiesp/model-calls"
```

Read `key_metrics` in `rollouts_aggregate_metrics.json` (`micro_f1`, `micro_precision`, `micro_recall`, `mean/f1`, `category_micro_f1`, `mean/category_f1`, `empty_answer_rate`) alongside `mean/answer_truncated` and `mean/invalid_code_count`.

## Onboarding evidence

See [the validation record](validation.md). The workload remains experimental and `verified: false`.
