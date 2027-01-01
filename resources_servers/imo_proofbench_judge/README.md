# IMO ProofBench Judge

LLM-judge resources server for grading IMO-style proof submissions
against a reference solution and a problem-specific grading rubric.

The verifier extracts the rightmost ``\boxed{...}`` expression
(returning ``None`` if its braces are unbalanced or not immediately
followed by ``{``) from the last non-empty post-think assistant message,
applies missing-answer and symbolic-equivalence prefill shortcuts
(skipping the LLM judge when they trigger), and otherwise asks a strong
reasoner (Gemini-2.5-Pro by default, configurable) for
``<points>N out of 7</points>``. The judge prompt is byte-identical to
NeMo Skills' ``judge/imo_proofbench.yaml``.

The judge is reached via ``/v1/chat/completions``
(``use_chat_completions_for_judge: true``) so any OpenAI-compatible
endpoint that exposes Gemini-2.5-Pro works — including Google's
``generativelanguage.googleapis.com/v1beta/openai/`` and NVIDIA's
``integrate.api.nvidia.com``.

## Verification and scoring

- **Answer extraction:** takes the last assistant message with non-empty
  text content (skipping empty assistant messages), strips
  ``<think>…</think>`` and ``<thinking>…</thinking>`` blocks (and any
  leading unpaired ``…</think>`` / ``…</thinking>`` prefix), and
  extracts the contents of the rightmost ``\boxed{...}`` expression
  (``search_boxed``, returning ``None`` if its braces are unbalanced or
  not immediately followed by ``{``).
- **Missing-answer prefill (judge skipped):** when no non-empty
  ``\boxed{...}`` answer is extracted (not whitespace-stripped; includes
  empty ``\boxed{}`` and truncated rollouts with no post-think message),
  the LLM judge is skipped and a synthetic verdict is returned:
  ``extracted_answer=""``,
  ``judge_output="Reasoning: No answer was provided.\nJudgement: No"``,
  ``judge_points=None``, ``judge_correct=0.0``,
  ``symbolic_correct=0.0``, ``any_correct=0.0``, ``reward=0.0``, and
  ``no_judge_score=0.0``. In ``compute_metrics()``,
  ``extracted_answer=""`` is normalized to ``None`` (without mutating
  caller rows) so these rollouts count toward ``no_answer`` (top-level,
  per-``category`` / per-``level`` subsets, and ``get_key_metrics()``
  via ``pass@1[avg-of-{k}]/no_answer``, while excluding ``no_answer``
  from ``pass@{k}`` and ``majority@{k}``) and are excluded from
  ``majority@k`` voting.
- **Symbolic-equivalence prefill (judge skipped):** when a non-empty
  boxed answer is extracted, ``math_equal(expected_answer, extracted)``
  runs first (MCQ letter check, ``%``/``\%`` and trailing ``.``/``\``
  normalization, normalized literal comparison, pure-text early-out
  returning ``False``, and ``math_verify`` symbolic equivalence;
  exceptions return ``False`` and fall through to the judge). On a
  symbolic match, the LLM judge is skipped and a synthetic verdict is
  returned:
  ``judge_output="Reasoning: The two answers are identical.\nJudgement: Yes"``,
  ``judge_points=None``, ``judge_correct=1.0``,
  ``symbolic_correct=1.0``, ``any_correct=1.0``, ``reward=1.0``, and
  ``no_judge_score=0.0``.
- **LLM judge fallback:** runs only when a non-empty ``\boxed{...}``
  answer was extracted and ``math_equal`` returned ``False``. Sends
  ``{problem}``, ``{reference_solution}``, ``{rubric}``, and
  ``{predicted_answer}`` (the boxed content, not the full response)
  using ``prompts/judge.yaml`` (byte-identical to NeMo Skills'
  ``nemo_skills/prompt/config/judge/imo_proofbench.yaml``). Verdicts
  are parsed with Skills' 3-format priority:
  1. ``Judgement: Yes/No`` (including bold ``**Judgement**: ...``;
     falls through if the following text does not start with ``yes``
     or ``no``)
  2. ``\boxed{Correct}`` / ``\boxed{Incorrect}``
  3. ``<points>N out of 7</points>`` with ``N >= 6`` (the rubric
     enumerates ``0``, ``1``, ``6``, and ``7``; other integers parse
     with ``< 6`` incorrect and ``>= 6`` correct).
  ``judge_points`` records the first parsed integer from
  ``<points>N out of 7</points>`` or ``None``.
- **Headline score and reward:**
  ``any_correct = symbolic_correct OR judge_correct`` and
  ``reward = 1.0 if any_correct else 0.0``.
- **Exact ``no_judge_score`` semantics:** ``1.0`` only when the LLM
  judge was actually called and its response matched none of the three
  verdict formats (``parse_judgement_verdict`` returns ``None``, e.g.
  empty or truncated judge output). It is ``0.0`` on both prefill
  branches (missing boxed answer and symbolic match), where the judge is
  skipped and a synthetic verdict is returned with ``judge_points=None``.

## Pairing with a benchmark

Use ``benchmarks/imo_proofbench/`` for the IMO-ProofBench dataset.

## Running servers

```bash
gym env start \
    --model-type vllm_model \
    --resources-server imo_proofbench_judge \
    +judge_base_url=https://generativelanguage.googleapis.com/v1beta/openai \
    "+judge_api_key=$GEMINI_API_KEY" \
    +judge_model_name=gemini-2.5-pro
```

## Collecting rollouts (5-example smoke test)

```bash
gym eval run --no-serve \
    --agent imo_proofbench_judge_simple_agent \
    --input resources_servers/imo_proofbench_judge/data/example.jsonl \
    --output results/imo_proofbench_judge_rollouts.jsonl \
    --num-repeats 1
```

## Notes

- Start the policy vLLM server with ``--reasoning-parser <name>``
  (e.g. ``deepseek_r1``) so ``<think>…</think>`` is stripped at the
  model edge. Without it, a truncated rollout that never reaches
  ``</think>`` keeps its unclosed reasoning trace in the message text;
  ``search_boxed`` may then extract an intermediate ``\boxed{...}``
  from that reasoning trace (or trigger the missing-answer prefill if
  none is present).
- The judge is asked for ``<points>N out of 7</points>``; only N=0/1/6/7
  are explicitly enumerated by the rubric (matching the original IMO
  ProofBench design). Other integers parse but are treated as incorrect
  when ``N < 6`` and correct when ``N >= 6``.
