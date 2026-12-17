# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Sourced by run.sh before `gym eval prepare`. GraphWalks' prepare script needs tiktoken and
# transformers (to count tokens), which Gym's own venv does not have at this commit. The
# versions the published run installed:
uv pip install --quiet tiktoken==0.14.0 transformers==5.17.0 tokenizers==0.23.2
