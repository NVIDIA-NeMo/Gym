# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check that a checkout earlier on sys.path wins over the installed Gym source."""

import os
import subprocess
import sys
import tempfile
from importlib.metadata import distribution
from pathlib import Path


PROBE = """
import importlib
import sys
from pathlib import Path

checkout = Path(sys.argv[1])
if sys.argv[2] == "sys.path":
    sys.path.insert(0, str(checkout))
for name in sys.argv[3:]:
    package = importlib.import_module(name)
    paths = list(package.__path__)
    expected = checkout / name
    assert Path(paths[0]).resolve() == expected, (name, paths, expected)
    marker = importlib.import_module(f"{name}._checkout_probe")
    assert Path(marker.__file__).resolve() == expected / "_checkout_probe.py", (name, marker.__file__)
    print(f"{sys.argv[2]}: {name} resolves to {expected}")
"""


def main() -> None:
    """Exercise regular and namespace packages in fresh interpreters outside the source tree."""
    finders = [getattr(finder, "__module__", type(finder).__module__) for finder in sys.meta_path]
    assert not any(name.startswith("__editable___nemo_gym_") for name in finders), finders

    names = distribution("nemo-gym").read_text("top_level.txt").split()
    assert names, "nemo-gym has no top-level package metadata"
    source = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix="gym-import-smoke-") as temporary:
        root = Path(temporary)
        checkout = root / "checkout"
        workdir = root / "cwd"
        workdir.mkdir()
        for name in names:
            package = checkout / name
            package.mkdir(parents=True)
            # Preserve namespace packages rather than hiding them behind a regular stub.
            if (source / name / "__init__.py").is_file():
                (package / "__init__.py").touch()
            (package / "_checkout_probe.py").touch()

        for mode in ("PYTHONPATH", "sys.path"):
            env = os.environ.copy()
            env.pop("PYTHONPATH", None)
            if mode == "PYTHONPATH":
                env["PYTHONPATH"] = str(checkout)
            subprocess.run(
                [sys.executable, "-c", PROBE, str(checkout), mode, *names],
                cwd=workdir,
                env=env,
                check=True,
            )


if __name__ == "__main__":
    main()
