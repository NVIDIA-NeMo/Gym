# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Named actor profiles cannot accidentally enable history rewriting in GRPO."""

import pytest

from benchmarks.saas_bench_v11.profiles import LAUNCHER_SETTINGS, actor_profile


@pytest.mark.parametrize(
    "profile,context,output", [("teammate", 65536, 4096), ("legacy", 65536, 16384), ("experimental", 131072, 32768)]
)
@pytest.mark.parametrize("purpose", ["evaluation", "grpo"])
def test_actor_budgets_and_history_policy(profile, context, output, purpose):
    result = actor_profile(profile=profile, purpose=purpose)
    assert (result.context_tokens, result.output_tokens) == (context, output)
    assert result.reasoning
    if purpose == "grpo":
        assert not result.compaction
        assert result.pruning is False and result.actor_sdk_retries is False
        assert result.trigger_chars is None and result.trigger_tokens is None
        assert result.summary_output_tokens is None
        assert result.summary_max_chars is None and result.summary_max_tokens is None
    else:
        assert result.compaction
        assert result.pruning is None and result.actor_sdk_retries is None
        assert result.summary_output_tokens == (4096 if profile == "teammate" else 16384)
        assert result.compact_every_n_steps == 25 and result.keep_last_items == 6
        if profile in {"teammate", "legacy"}:
            assert result.trigger_chars == 40000 and result.trigger_tokens is None
            assert result.summary_max_chars == 6000 and result.summary_max_tokens is None
        else:
            assert result.trigger_tokens == 65536 and result.trigger_chars is None
            assert result.summary_max_tokens == 16384 and result.summary_max_chars is None
        assert result.prompt_image_template_reserve_tokens == 8192


@pytest.mark.parametrize(
    "profile,purpose", [("invalid", "grpo"), ("legacy", "training"), ("experimental_chars", "evaluation")]
)
def test_unknown_profiles_or_purposes_fail(profile, purpose):
    with pytest.raises(ValueError):
        actor_profile(profile=profile, purpose=purpose)


def test_launcher_is_independent_of_actor_profile():
    for profile in ["teammate", "legacy", "experimental"]:
        for purpose in ["evaluation", "grpo"]:
            actor_profile(profile=profile, purpose=purpose)
    assert LAUNCHER_SETTINGS == {
        "context_tokens": 65536,
        "output_tokens": 16384,
        "reasoning": False,
        "compaction": False,
        "pruning": False,
    }
