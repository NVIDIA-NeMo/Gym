# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tasksets that were renamed, each with the tasksets that replaced it.

A taskset is ``<catalog name>[:<label>]``, so a taskset that did not name its catalog entry that way was renamed.
Results that carry an old name come from runs before the rename, and a repository check refuses the old names in
configs. Rows prepared under an old name still run: collation and evaluation plans accept them when their dataset's
taskset is one of the old name's new names, and record the new name, with a warning.
"""

RENAMED_TASKSETS: dict[str, tuple[str, ...]] = {
    "agentic_if:benchmark": ("agentic_if",),
    "bird_interact:a_interact": ("bird_interact/lite/a_interact", "bird_interact/full/a_interact"),
    # The BIRD-Interact Environment Server's own example, which is no catalog entry.
    "bird_interact:a_interact_example": ("bird_interact_example:a_interact",),
    "bird_interact:c_interact": ("bird_interact/lite/c_interact", "bird_interact/full/c_interact"),
    "bird_interact:c_interact_example": ("bird_interact_example:c_interact",),
    "mm-coding:opencode": ("mm_coding_opencode",),
    "model_identity:benchmark": ("model_identity", "model_identity:example"),
    # #6744 named the examples `officeqa_pro:examples` before their label became the split's name.
    "officeqa_pro:examples": ("officeqa_pro:example",),
    "officeqa_pro_examples": ("officeqa_pro:example",),
    "swebench:multilingual": ("swebench/multilingual",),
    "swebench:multimodal": ("swebench/multimodal",),
    "swebench:multimodal_test": ("swebench/multimodal_test",),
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
