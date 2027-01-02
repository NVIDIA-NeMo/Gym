# Synthetic Hospital whole-patient summarization v2 implementation validation

Checked on 2026-12-24 against upstream `NVIDIA-NeMo/Gym` `main` (`a4ce48e077`). These are development checks, not certification. The workload remains experimental and `verified: false`.

## Offline checks

- `gym eval prepare --benchmark synthetic_hospital_summarization_v2` writes 200 unhinted public whole-patient tasks from the pinned, SHA-256 verified `benchmark_v1.3.db` (`prepare.py --split train` also supports the 800-patient train split).
- `gym env validate synthetic_hospital_summarization_v2` passes, streaming 200 rows.
- `gym env test synthetic_hospital_summarization_v2`, `gym env test --resources-server synthetic_hospital_summarization_v2`, and `gym env publish synthetic_hospital_summarization_v2` pass the offline full-reward, zero-reward, and malformed-request fixtures.
- `ng_test +entrypoint=resources_servers/synthetic_hospital_summarization_v2 +should_validate_data=true` passes.
- 65 unit and preparation tests pass: 6 in `tests/unit_tests/benchmarks/test_synthetic_hospital_summarization_v2_prepare.py` (including unhinted-prompt verification confirming zero `key_findings_hint` text appears in prompts, SHA-256 and split count verification for `public` and `train`, and OpenRouter override resolution) and 59 in `resources_servers/synthetic_hospital_summarization_v2/tests/` (clinical sentence splitting, dual 10-sentence / 250-word capping, JSON + plain-text fallback parsing, 4-way label parsing/error handling, empty-summary handling, mocked HTTP judge calls, retries, masked failures, observability bindings, and worker entrypoint checks).
- Coverage: `app.py` 98.29%, `verification.py` 98.54%, `task_data.py` 97.06% (overall 98.31%, above the 95% threshold).
- Component lock check (`scripts/component_locks.py`) and `pre-commit run --all-files` pass.
- Upstream v1.3 (`benchmarks/synthetic_hospital_summarization/` and `resources_servers/synthetic_hospital_summarization/`) is completely untouched and still passes its own gates.

## 4-way semantic + polarity-aware rubric agreement study (200 patients × 6 models)

On 2026-12-16, the exact 4-way judge rubric shipped in `resources_servers/synthetic_hospital_summarization_v2/prompts/judge.txt` (`SUPPORTED`, `OPPOSITE_POLARITY`, `NOT_DOCUMENTED`, `MISSING`) was validated across all 200 public patients × 6 saved models (`2,392` non-empty judge calls; `21,988` finding-level classifications per judge) using two independent judge families on OpenRouter (`openai/gpt-6.2-sol` and `anthropic/claude-opus-5.5`, `temperature = 0.0`, `$0.00` Inference Hub spend):

| Reliability metric | Result |
| --- | --- |
| Completed judge calls | `2,392 / 2,392` (`0` failures, `0` retries) |
| Exact 4-way agreement (`GPT-6.2 Sol` vs `Claude Opus 5.5`) | `96.72%` (4-way $\kappa = 0.9225$) |
| Binary `SUPPORTED` agreement (`GPT-6.2 Sol` vs `Claude Opus 5.5`) | `97.06%` (binary $\kappa = 0.9273$) |
| Patient-level semantic recall correlation | Pearson $r = 0.9782$ |
| Self-family bias (DiD) | `Claude Opus 5.5`: `+0.03 pp`; `GPT-6.2 Sol`: `−0.95 pp` (zero positive self-bias) |
| OpenRouter public-list judge cost (`openai/gpt-6.2-sol`) | `~$1.03` per 200-patient eval (`$6.15` across 6 models) |

### Why v2 pairs this judge with hint removal and deterministic capping

On the hinted v1.3 summaries, the 2-judge semantic rubric exposed both lexical flaws and structural task artifacts:

- **Lexical false negatives and false positives eliminated:** Upstream `matcher.py` missed `15%–28%` of findings as false negatives (natural clinical paraphrases and standard abbreviations such as `BMI`, `CRP`, `"28-year-old woman"`, `"36 weeks' gestation"`) and credited `6%–8%` of lexical hits as false positives (negated mentions and `"not documented in the record"` disclaimers). Under the semantic judge, `gpt-6.2-sol` jumped `+20.83 pp` (`54.47% → 75.30%`), passing `gemini-4-carbon` (`73.16%`) with 42 fewer words.
- **Hint saturation removed:** On v1.3, hinted findings saturated at `91.8%–94.2%` across all 6 models, whereas unhinted findings carried the real separation (`40.7%–74.0%`).
- **Verbosity confounding removed:** Even under the $\kappa = 0.927$ semantic judge, pure uncapped recall correlated $r = +0.905$ with word count (`claude-opus-5-5` exceeded 10 sentences on `163 / 200` patients at `298.9` avg words). Deterministically capping the evaluated text to `max_sentences = 10` and `max_words = 250` before judging prevents length-stuffing without cliff-zeroing RL rewards.

## Live end-to-end OpenRouter smoke validation (10 public patients, 2026-12-24)

Ten public unhinted v2 tasks (`public[:10]` from `synthetic_hospital_summarization_v2_benchmark.jsonl`) were evaluated end-to-end on OpenRouter (`https://openrouter.ai/api/v1`, `temperature = 0.0`, `max_output_tokens = 16384`, `$0.00` Inference Hub spend) with two policy models (`openai/gpt-6.2-sol` and `nvidia/nemotron-3.5-lightning`) judged by `openai/gpt-6.2-sol` through the v2 prompt, summary parser, deterministic capper (`max_sentences = 10`, `max_words = 250`), and 4-way scorer (`results/synthetic_hospital_summarization_v2/smoke-2026-12-24/summary.json`, excluded from Git):

| Policy model | `semantic_recall` | `opposite_polarity` | `not_documented` | `missing` | Avg words (raw / cap) | Avg sents (raw / cap) | Cap exceeded | Recall / 100w | ROUGE-L | Empty / Judge fail | OpenRouter cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `openai/gpt-6.2-sol` | `0.4435` | `0.0244` | `0.0000` | `0.5321` | `177.9 / 177.9` | `6.80 / 6.80` | `0 / 10` | `0.2604` | `0.2293` | `0.0% / 0.0%` | `$0.1393` (`$0.0845` policy + `$0.0548` judge) |
| `nvidia/nemotron-3.5-lightning` | `0.4763` | `0.0244` | `0.0000` | `0.4994` | `220.6 / 209.0` | `7.70 / 7.50` | `1 / 10` (word cap) | `0.2231` | `0.2912` | `0.0% / 0.0%` | `$0.0621` (`$0.0069` policy + `$0.0552` judge) |

- **Total smoke cost:** **`$0.2013`** on OpenRouter at public list prices (`$0.0914` policy + `$0.1099` judge); **`$0.00`** on Inference Hub.
- **Observations:** Zero empty responses, zero judge failures, and `0.0%` `NOT_DOCUMENTED` disclaimers once hint leakage is removed. Removing hints lowers semantic recall from the hinted v1.3 range (`63%–75%`) into `44%–48%`, providing strong headroom for longitudinal EHR synthesis and RL post-training, while the deterministic word cap cleanly triggered on `1 / 10` `nemotron-3.5-lightning` summaries (`220.6 → 209.0` mean words).
