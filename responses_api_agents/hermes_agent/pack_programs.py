# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pack the programs that Hermes installs beside its Python packages, such as the one its file search runs.

``runtime.stage_programs`` runs this file in its own process, because it imports Hermes's package manager. Hermes
decides which programs it installs, their versions and checksums, and which of their folders go on PATH.
"""

import json
import shutil
import sys
from pathlib import Path


def main(source: str, destination: str, target: str, excluded: list[str]) -> None:
    sys.path.insert(0, source)
    # Not a public API, so a Hermes upgrade can break this. The public prepare_tools also packs Hermes's own Python,
    # 251 MB that the runtime does not need.
    from pm.install import stage_only
    from pm.registry import all_packages, get_package, tool_roots

    packed = {}
    for name in tool_roots(all_packages()):
        package = get_package(name)
        # Hermes gives a reason when a platform has no build of a program, and does not require it there.
        if name in excluded or package.missing_reason(target) is not None:
            continue
        entry = stage_only(name, target)
        shutil.copytree(entry, Path(destination, entry.name), symlinks=True)
        directories = [Path(directory).relative_to(entry.parent) for directory in package.env(entry, target)["PATH"]]
        packed[name] = {"entry": entry.name, "path": [str(directory) for directory in directories]}
    Path(destination, "programs.json").write_text(json.dumps(packed))


if __name__ == "__main__":
    main(*sys.argv[1:4], sys.argv[4:])
