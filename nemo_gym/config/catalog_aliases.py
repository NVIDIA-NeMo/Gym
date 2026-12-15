# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compatibility names for renamed catalog entries, without duplicate catalog folders."""

import logging
from pathlib import Path


logger = logging.getLogger(__name__)

# (catalog kind, previous name) -> canonical name. Explicit files and entries take precedence.
CATALOG_ALIASES = {("environment", "vision2code"): "vision2code_recreation"}


def catalog_alias(kind: str, name: str) -> str | None:
    return CATALOG_ALIASES.get((kind, name))


def warn_catalog_alias(kind: str, name: str, replacement: str) -> None:
    logger.warning("The %s name '%s' is deprecated; use '%s' instead.", kind, name, replacement)


def catalog_path_alias(path: Path) -> Path | None:
    """Map a catalog path only; the caller must prefer an existing explicit path."""
    parts = path.parts
    for (kind, name), replacement in CATALOG_ALIASES.items():
        prefix = (kind + "s", name)
        for index in range(len(parts) - 1):
            if parts[index : index + 2] == prefix:
                return Path(*parts[: index + 1], replacement, *parts[index + 2 :])
    return None


def warn_catalog_path_alias(path: Path, replacement: Path) -> None:
    logger.warning("Catalog path '%s' is deprecated; use '%s' instead.", path, replacement)
