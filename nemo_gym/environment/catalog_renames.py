# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Catalog names that were renamed, each with the name that replaced it.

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

Renamed tasksets are in ``nemo_gym.data.taskset_renames``, below this package, so that dataset collation
can accept rows prepared under an old taskset.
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
    "nl2repobench/opencode": "nl2repobench",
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
    "swebench/multimodal_test/opencode": "swebench/multimodal_test",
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
    "terminal_bench_4/openclaw": "terminal_bench_4",
    # Terminal-Bench-Science's resources-server route covers all 70 tasks and scores a verifier timeout differently
    # from its Harbor route, so each route has its own catalog name. The route's name says what it covers, not the
    # server that runs it.
    "terminal_bench_science/codex": "terminal_bench_science/all_tasks",
    "terminal_bench_science/miniswe": "terminal_bench_science",
    "terminal_bench_science/miniswe_legacy_agent": "terminal_bench_science/all_tasks",
    "terminal_bench_science/resources_server": "terminal_bench_science/all_tasks",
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
    # A catalog name says what its entry measures, not where its config file sits: a `config_` prefix, a `configs/`
    # or `benchmark_configs/` folder, or a last segment named after `config.yaml` is left out. Only the manifest
    # moved; its config did not.
    "aalcr/config_v1_1": "aalcr/v1_1",
    "apex25/config_with_system": "apex25/with_system",
    "arxivmath_0426/config_with_system": "arxivmath_0426/with_system",
    "arxivmath_0526/config_with_system": "arxivmath_0526/with_system",
    "arxivmath_0626/config_with_system": "arxivmath_0626/with_system",
    "beam/config_muse_128k": "beam/muse_128k",
    "beam/config_n3_1m": "beam/n3_1m",
    "brokenarxiv_0426/config_with_system": "brokenarxiv_0426/with_system",
    "brokenarxiv_0526/config_with_system": "brokenarxiv_0526/with_system",
    "brokenarxiv_0626/config_with_system": "brokenarxiv_0626/with_system",
    "finance_sec_search/config_no_web_search": "finance_sec_search/no_web_search",
    "finance_sec_search/config_web_search": "finance_sec_search/web_search",
    "graphwalks/config_n3_1m": "graphwalks/n3_1m",
    "hle/config_vision": "hle/vision",
    "hle_verified/config_vision": "hle_verified/vision",
    "litmus-bench/config_adme_analogue": "litmus-bench/adme_analogue",
    "litmus-bench/config_adme_comparison": "litmus-bench/adme_comparison",
    "litmus-bench/config_adme_direct": "litmus-bench/adme_direct",
    "litmus-bench/config_direct": "litmus-bench/direct",
    "litmus-bench/config_tier12": "litmus-bench/tier12",
    "litmus-bench/config_tier7": "litmus-bench/tier7",
    "livecodebench/v5_2408_2502/config": "livecodebench/v5_2408_2502",
    "livecodebench/v6_2408_2505/config": "livecodebench/v6_2408_2505",
    "longbench_v2/config_n3_1m": "longbench_v2/n3_1m",
    "longcodebench/config_n3_1m": "longcodebench/n3_1m",
    "mrcr/config_n3_128k": "mrcr/n3_128k",
    "mrcr/config_n3_1m": "mrcr/n3_1m",
    "nemotron_3.5_super/benchmark_configs/hle_no_tools": "nemotron_3.5_super/hle_no_tools",
    "rolemrc/config_judge": "rolemrc/judge",
    "ruler/config_pretrain": "ruler/pretrain",
    "speed-bench/config_qualitative": "speed-bench/qualitative",
    "speed-bench/config_throughput_100k": "speed-bench/throughput_100k",
    "speed-bench/config_throughput_16k": "speed-bench/throughput_16k",
    "speed-bench/config_throughput_1k": "speed-bench/throughput_1k",
    "speed-bench/config_throughput_2k": "speed-bench/throughput_2k",
    "speed-bench/config_throughput_32k": "speed-bench/throughput_32k",
    "speed-bench/config_throughput_8k": "speed-bench/throughput_8k",
    "tau2/configs/banking_alltools": "tau2/banking_alltools",
    "tau2/configs/banking_bm25_grep_artificial_analysis": "tau2/banking_bm25_grep_artificial_analysis",
    "tau2/configs/banking_terminal_use": "tau2/banking_terminal_use",
    "tau2/configs/tau2": "tau2",
}


def renamed_catalog_name(name: str, kind: str | None) -> str | None:
    """The catalog name that replaced ``name`` as a ``kind`` (any kind when None), or None when it was not renamed."""
    return RENAMED_CATALOG_NAMES.get(name) if kind in (None, "benchmark") else None


def renamed_catalog_name_warning(old: str, new: str) -> str:
    """The deprecation warning for a use of the renamed catalog name ``old``."""
    return f"Catalog name `{old}` is deprecated: it was renamed to `{new}`. Use `{new}` instead."
