<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Math correctness LLM judge

The judge receives the question, the reference answer, and the full final
assistant message. It checks final-answer correctness, including unboxed
answers, and returns a binary reward. A single valid `<points>` verdict
determines the grade. After three invalid judge verdicts, Gym masks the result
and retains the solver response for reverification.

[October ArXivMath](../../benchmarks/arxivmath_1026) pairs this resources server
with the [Luna judge config](../../benchmarks/judge_luna.yaml).
