# CodiEsp ICD-10 diagnosis coding implementation validation

Checked on 2027-01-01 against upstream `NVIDIA-NeMo/Gym` `main` (`fff12cb178`, including PR #7827 `3682e8f8d9`). These are development checks, not certification. The workload remains experimental and `verified: false`.

## Offline checks

- `gym eval prepare --benchmark codiesp` downloads the pinned CodiEsp v1.4 archive from Zenodo (`record 3837305`, `codiesp.zip`), verifies its SHA-256 (`52b290233906a2eb589ac7b1d9429adeac88f6a9cae8b0d3c180504afbe61688`), and writes `250` English test cases (`2,842` gold diagnosis codes) to `benchmarks/codiesp/data/codiesp_benchmark.jsonl`. Optional flags also prepare `dev` (`250` cases, `2,677` codes), `train` (`500` cases, `5,639` codes), and original Spanish (`--language es`).
- `gym env validate codiesp` passes, streaming all `250` test rows.
- `gym env test codiesp`, `gym env test --resources-server codiesp`, and `gym env publish codiesp` pass the offline `full_reward`, `zero_reward`, `determinism`, and `malformed` fixtures (`determinism: seeded`).
- `ng_test +entrypoint=resources_servers/codiesp +should_validate_data=true` passes.
- `80` unit, perturbation, adversarial, and preparation tests pass:
  - `6` in `tests/unit_tests/benchmarks/test_codiesp_prepare.py` (Zenodo archive extraction across `test`/`dev`/`train` and `en`/`es`, SHA-256 and exact case/code count checks, download caching and retry logic, prompt application with zero placeholder leakage, and manifest/config alignment).
  - `74` in `resources_servers/codiesp/tests/` (ICD-10 canonicalization, reasoning-tag stripping, sentinel-guarded JSON `"codes"` extraction blocking leakage from unrelated keys and trailing braced prose, non-JSON `Final Answer:` fallback including lowercase 7th-character codes and over-long token rejection, grader perturbations for swapped/duplicate/invalid codes and 3-char category deduplication, micro- vs macro-F1 aggregation across unequal gold counts, 17 adversarial 32k–50k / 5,000-digit timing inputs completing in `< 50 ms`, FastAPI `/verify` and `/aggregate_metrics` routes, observability `grading_result_binding`, stateless reverify clearing all `FailureReportRow.KEYS`, and worker entrypoint export).
- Source coverage: `app.py` `98.39%`, `task_data.py` `97.87%`, `verification.py` `98.14%` (overall **`98.15%`**, above the `95%` threshold).
- Component lock check (`scripts/component_locks.py`), Fern docs link checks, taskset name checks, and `pre-commit run --all-files` pass with zero tree drift.

## Live end-to-end OpenRouter smoke validation (10 test cases, 2027-01-01)

Ten prepared English test cases (`test[:10]` from `benchmarks/codiesp/data/codiesp_benchmark.jsonl`, `92` gold ICD-10 diagnosis codes total) were evaluated end-to-end on OpenRouter (`https://openrouter.ai/api/v1`, `temperature = 0.0`, `max_output_tokens = 16384`, `$0.00` Inference Hub spend, `$0.00` judge spend) across two policy models through the exact `codiesp` prompt, parser, and deterministic verifier (`results/codiesp/smoke-2027-01-01/summary.json`, excluded from Git):

| Policy model | `micro_f1` | `micro_precision` | `micro_recall` | `mean/f1` (macro) | `category_micro_f1` | `mean/category_f1` | `empty_answer_rate` | Truncated | Invalid / Dup | Pred / Gold | OpenRouter cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `openai/gpt-6.2-sol` | `0.4485` | `0.5068` | `0.4022` | `0.4604` | `0.5517` | `0.5635` | `0.0%` | `0 / 10` | `0 / 0` | `73 / 92` | `$0.0601` |
| `nvidia/nemotron-3.5-lightning` | `0.0993` | `0.1429` | `0.0761` | `0.1007` | `0.2764` | `0.2443` | `10.0%` | `1 / 10` | `0 / 0` | `49 / 92` | `$0.0160` |

- **Total smoke cost:** **`$0.0761`** on OpenRouter at public list prices (`4,820` prompt + `5,046` completion tokens for `openai/gpt-6.2-sol`; `4,911` prompt + `98,368` completion tokens for `nvidia/nemotron-3.5-lightning`); **`$0.00`** Inference Hub spend; **`$0.00`** judge spend (100% deterministic verifier).
- **Observations:**
  - Zero malformed/invalid ICD-10 strings and zero duplicate codes across all `20` live calls (`10` per model).
  - Clean separation across model capability tiers (`0.4485` vs `0.0993` exact `micro_f1`), with `category_micro_f1` (`0.5517` vs `0.2764`) diagnosing specificity misses where a model identifies the 3-character ICD-10 disease category without matching the exact 4th–7th character.
  - `nvidia/nemotron-3.5-lightning` hit the `16,384` output-token cap on `1 / 10` dense cases inside its reasoning trace (`empty_answer_rate = 10.0%`), matching the long-reasoning cutoff behavior observed on Nemotron Health Pulse.
