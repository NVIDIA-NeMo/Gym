# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Protocol fixture for dataset programs; it does not certify provider isolation."""

import subprocess
import sys
import tempfile
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest

from nemo_gym.sandbox import SandboxSpec
from resources_servers.cuagym import episode_code


@pytest.fixture
def run_program(monkeypatch):
    class ProgramSandbox:
        def __init__(self, provider, spec):
            self.spec = spec
            self.directory = None

        def __enter__(self):
            return self

        def start(self):
            self.directory = tempfile.TemporaryDirectory(prefix="cuagym-test-sandbox-")
            for name, content in self.spec.files.items():
                path = Path(self.directory.name) / Path(name).name
                path.write_text(content)

        def exec(self, command, *, cwd, timeout_s):
            assert command == ["python3", "/tmp/cuagym-program.py"]
            assert cwd == "/tmp"
            result = subprocess.run(
                [sys.executable, str(Path(self.directory.name) / "cuagym-program.py")],
                cwd=self.directory.name,
                env=self.spec.env,
                timeout=timeout_s,
                capture_output=True,
                text=True,
            )
            return SimpleNamespace(
                return_code=result.returncode, stdout=result.stdout, stderr=result.stderr, error_type=None
            )

        def __exit__(self, *exc):
            if self.directory is not None:
                self.directory.cleanup()

    monkeypatch.setattr(episode_code, "Sandbox", ProgramSandbox)
    return partial(
        episode_code.run_code,
        provider={"test-provider": {}},
        spec=SandboxSpec(image="program-runtime", ttl_s=300),
    )
