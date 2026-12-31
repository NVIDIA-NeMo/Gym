# Source: https://github.com/NVIDIA-NeMo/Gym/blob/25e48058628ac6fc2c55e7008f0fe890fe929635/responses_api_agents/saas_bench_agent/benchmark_v11/saas_bench/v5_exploration_guided/sft_loader.py; license Apache-2.0.
# Original NVIDIA extension revision: 9b8b72b0c8950a9eb5ca50a7d75f26e072c56130; source path: saas_bench/v5_exploration_guided/sft_loader.py.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# NVIDIA-qualified adaptations and byte identities are recorded in runtime-manifest.json.
"""Framework-neutral reader for portable native SFT, preserving tools/reasoning."""

import base64
import copy
import hashlib
import mimetypes
from pathlib import Path

from .common import require
from .native_evidence import SFT_VERSION


def load_native_record(record, export_root):
    """Verify/materialize exported images, returning an independent native row.

    This supplies exact prompt/output objects; tokenizer templates and target-only
    loss masking remain the training framework's responsibility.
    """
    root = Path(export_root).resolve()
    require(record.get("schema_version") == SFT_VERSION, "unsupported native SFT schema")

    def restore(value):
        if isinstance(value, dict) and value.get("type") == "image_reference":
            path = (root / value["path"]).resolve()
            require(path.is_relative_to(root) and path.is_file(), "missing or escaping SFT image")
            data = path.read_bytes()
            require(hashlib.sha256(data).hexdigest() == value["sha256"], "SFT image checksum mismatch")
            original = copy.deepcopy(value["original_part"])
            require(
                original.get("type") == "image_url" and original.get("image_url", {}).get("url") is None,
                "unsupported original image representation",
            )
            mime = mimetypes.guess_type(path.name)[0]
            require(mime is not None and mime.startswith("image/"), "unknown image MIME type")
            original["image_url"]["url"] = "data:" + mime + ";base64," + base64.b64encode(data).decode("ascii")
            return original
        if isinstance(value, dict):
            return {k: restore(v) for k, v in value.items()}
        if isinstance(value, list):
            return [restore(v) for v in value]
        return value

    return restore(record)
