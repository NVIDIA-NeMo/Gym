# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Configuration paths for the eval run flags also accepted in submit profiles."""

EVAL_RUN_FLAG_PATHS = {
    "concurrency": "num_samples_in_parallel",
    "max-output-tokens": "responses_create_params.max_output_tokens",
    "temperature": "responses_create_params.temperature",
    "top-p": "responses_create_params.top_p",
}
