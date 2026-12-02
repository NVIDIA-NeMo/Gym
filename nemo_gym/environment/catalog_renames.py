# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Catalog names and tasksets that were renamed, each with the name that replaced it.

A catalog name is a manifest's ``name``: the folder path of its manifest under ``benchmarks/`` or ``environments/``.
It names a taskset, never the harness that runs it, so a config that changes only what its benchmark leaves open, such
as the harness, is a run preset of its taskset's catalog name and has no manifest of its own.

An old name keeps working. The catalog lists only the new name, even where the old name's config is now a run preset,
and ``gym list``, ``gym env validate``, ``gym env test``, ``gym env publish`` and an evaluation comparison's reward
lookup resolve the old name to the new one with a deprecation warning. ``--benchmark`` selects the new name's config,
with the same warning, when the old name selects that config or none at all. An old name that selects a run preset
(another harness's config) still selects that preset, without a warning.

Every old name here was a benchmark's, so an environment name is never renamed: ``--environment bird_interact`` selects
an environment of that name.

A run preset whose config moved into its catalog entry's folder keeps its old ``--benchmark`` name
(:data:`MOVED_RUN_PRESETS`). When no config is left under the old name, it selects the moved config, with a
deprecation warning.
"""

RENAMED_CATALOG_NAMES: dict[str, str] = {
    # Each taskset has one manifest pointing at its default config. The configs that only change the harness, or the
    # route it runs on, are its run presets.
    "automationbench/config_legacy_agent": "automationbench",
    # BIRD-Interact's releases and modes are scored separately, so each has its own catalog name.
    "bird_interact": "bird_interact/lite/c_interact",
    "deepsearchqa/configs/deepsearchqa_claude_code": "deepsearchqa/long_run",
    "deepsearchqa/configs/deepsearchqa_cline": "deepsearchqa/long_run",
    "deepsearchqa/configs/deepsearchqa_codex": "deepsearchqa/long_run",
    "deepsearchqa/configs/deepsearchqa_hermes": "deepsearchqa/long_run",
    "deepsearchqa/configs/deepsearchqa_kilocode": "deepsearchqa/long_run",
    "deepsearchqa/configs/deepsearchqa_nemo_fabric_deepagents": "deepsearchqa/long_run",
    "deepsearchqa/configs/deepsearchqa_openclaw": "deepsearchqa/long_run",
    "deepsearchqa/configs/deepsearchqa_opencode": "deepsearchqa/long_run",
    "deepsearchqa/configs/deepsearchqa_pi": "deepsearchqa/long_run",
    "deepsearchqa/configs/deepsearchqa_prime_agent": "deepsearchqa/long_run",
    "deepsearchqa/configs/deepsearchqa_simple_strands": "deepsearchqa/long_run",
    "deepswe/opencode": "deepswe",
    "skill_trigger/configs/codex": "skill_trigger",
    "skill_trigger/configs/codex_guidance": "skill_trigger/guidance",
    "skill_trigger/configs/hermes": "skill_trigger",
    "skill_trigger/configs/hermes_guidance": "skill_trigger/guidance",
    "skill_trigger/configs/pi": "skill_trigger",
    "skillsbench/harbor_opensandbox": "skillsbench/harbor",
    "swebench/multilingual/opencode": "swebench/multilingual",
    "swebench/multilingual/opencode_legacy_agent": "swebench/multilingual",
    "swebench/multimodal/opencode": "swebench/multimodal",
    "swebench/multimodal/opencode_legacy_agent": "swebench/multimodal",
    "swebench/pro/opencode": "swebench/pro",
    "swebench/pro/opencode_legacy_agent": "swebench/pro",
    "swebench/pro_v2/opencode": "swebench/pro_v2",
    "swebench/pro_v2_hard/opencode": "swebench/pro_v2_hard",
    "swebench/verified/opencode": "swebench/verified",
    "swebench/verified/opencode_legacy_agent": "swebench/verified",
    "terminal_bench_2_1/openclaw": "terminal_bench_2_1",
    "terminal_bench_2_1/opencode": "terminal_bench_2_1",
    "terminal_bench_2_1/opencode_legacy_agent": "terminal_bench_2_1",
    "terminal_bench_2_1/terminus_2": "terminal_bench_2_1",
    "terminal_bench_2_1/terminus_2_legacy_agent": "terminal_bench_2_1",
    "terminal_bench_4/miniswe": "terminal_bench_4",
    "terminal_bench_4/miniswe_legacy_agent": "terminal_bench_4",
    # Terminal-Bench-Science's resources-server route covers more tasks and scores a verifier timeout differently from
    # its Harbor route, so each route has its own catalog name.
    "terminal_bench_science/codex": "terminal_bench_science/resources_server",
    "terminal_bench_science/miniswe": "terminal_bench_science",
    "terminal_bench_science/miniswe_legacy_agent": "terminal_bench_science/resources_server",
    "widesearch/configs/widesearch_claude_code": "widesearch/long_run",
    "widesearch/configs/widesearch_cline": "widesearch/long_run",
    "widesearch/configs/widesearch_codex": "widesearch/long_run",
    "widesearch/configs/widesearch_hermes": "widesearch/long_run",
    "widesearch/configs/widesearch_kilocode": "widesearch/long_run",
    "widesearch/configs/widesearch_nemo_fabric_deepagents": "widesearch/long_run",
    "widesearch/configs/widesearch_openclaw": "widesearch/long_run",
    "widesearch/configs/widesearch_opencode": "widesearch/long_run",
    "widesearch/configs/widesearch_pi": "widesearch/long_run",
    "widesearch/configs/widesearch_prime_agent": "widesearch/long_run",
    "widesearch/configs/widesearch_simple_strands": "widesearch/long_run",
}


# Each run preset that moved into its catalog entry's folder, with the name that selects it there.
MOVED_RUN_PRESETS: dict[str, str] = {
    "terminal_bench_science/codex_deepseek_flash": "terminal_bench_science/resources_server/codex_deepseek_flash",
    "terminal_bench_science/miniswe_legacy_agent": "terminal_bench_science/resources_server/miniswe_legacy_agent",
}


def renamed_catalog_name(name: str, kind: str | None) -> str | None:
    """The catalog name that replaced ``name`` as a ``kind`` (any kind when None), or None when it was not renamed."""
    return RENAMED_CATALOG_NAMES.get(name) if kind in (None, "benchmark") else None


def renamed_catalog_name_warning(old: str, new: str) -> str:
    """The deprecation warning for a use of the renamed catalog name ``old``."""
    return f"Catalog name `{old}` is deprecated: it was renamed to `{new}`. Use `{new}` instead."


def moved_run_preset_warning(old: str, new: str) -> str:
    """The deprecation warning for selecting the moved run preset ``old`` by its old name."""
    return f"Run preset name `{old}` is deprecated: its config moved, and `{new}` selects it. Use `{new}` instead."


# Tasksets that did not name their catalog entry as `<catalog name>[:<label>]`, each with the tasksets that replaced
# it. Results that carry an old name come from runs before the rename; a repository check refuses the old names in
# configs.
RENAMED_TASKSETS: dict[str, tuple[str, ...]] = {
    "agentic_if:benchmark": ("agentic_if",),
    "bird_interact:a_interact": ("bird_interact/lite/a_interact", "bird_interact/full/a_interact"),
    # The BIRD-Interact Environment Server's own example, which is no catalog entry.
    "bird_interact:a_interact_example": ("bird_interact_example:a_interact",),
    "bird_interact:c_interact": ("bird_interact/lite/c_interact", "bird_interact/full/c_interact"),
    "bird_interact:c_interact_example": ("bird_interact_example:c_interact",),
    "mm-coding:opencode": ("mm_coding_opencode",),
    "model_identity:benchmark": ("model_identity", "model_identity:example"),
    "officeqa_pro_examples": ("officeqa_pro:example",),
    "swebench:multilingual": ("swebench/multilingual",),
    "swebench:multimodal": ("swebench/multimodal",),
    "swebench:pro": ("swebench/pro",),
    "swebench:verified": ("swebench/verified",),
    "terminal-bench-2.1": ("terminal_bench_2_1",),
    "visual_tasks": (
        "opencode_multimodal_benchmarks/agentx",
        "opencode_multimodal_benchmarks/hrbench8k",
        "opencode_multimodal_benchmarks/vstar",
        "opencode_multimodal_benchmarks/vtcbench",
        "opencode_multimodal_benchmarks/zerobench",
        # The resources server's own example, which is no catalog entry.
        "opencode_multimodal_benchmarks:example",
    ),
}
