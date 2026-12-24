# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import tarfile
from io import TextIOWrapper
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from nemo_gym.sandbox import AsyncSandbox, SandboxExecResult, SandboxPlatform
from responses_api_agents.react_toolbelt_agent import runtime


_PROMPT = "Keep spaces. \nSave under /filesystem."


@pytest.fixture
def adapter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    directory = tmp_path / "agents/react_toolbelt_harbor"
    directory.mkdir(parents=True)
    files = {
        "agent.py": (
            b'raise RuntimeError("never run on host")\n'
            b'DEFAULT_SYSTEM_PROMPT = ("Keep spaces. \\n" "Save under /filesystem.")'
        ),
        "run_toolbelt.py": b"from runner.agents import ReActAgent\n",
    }
    for name, data in files.items():
        (directory / name).write_bytes(data)
    monkeypatch.setattr(runtime, "_LOCAL_SOURCE", tmp_path)
    monkeypatch.setattr(runtime, "_ADAPTER_HASHES", {k: hashlib.sha256(v).hexdigest() for k, v in files.items()})
    monkeypatch.setattr(runtime, "_PROMPT_SHA256", hashlib.sha256(_PROMPT.encode()).hexdigest())
    return directory


@pytest.mark.parametrize("name", ["agent.py", "run_toolbelt.py"])
def test_rejects_modified_harbor_source(adapter: Path, name: str) -> None:
    (adapter / name).write_bytes(b"tampered")
    with pytest.raises(ValueError, match=runtime._DATASET_REVISION):
        runtime._adapter_file(name)


def test_download_uses_the_same_revision_and_prompt_check(adapter: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runtime, "_LOCAL_SOURCE", adapter / "missing")
    download = Mock(return_value=str(adapter / "agent.py"))
    monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
    assert runtime._prompt() == _PROMPT
    download.assert_called_once_with(
        "mercor/apex-agents-pro",
        "agents/react_toolbelt_harbor/agent.py",
        repo_type="dataset",
        revision=runtime._DATASET_REVISION,
    )
    monkeypatch.setattr(runtime, "_PROMPT_SHA256", "different prompt")
    with pytest.raises(ValueError, match="DEFAULT_SYSTEM_PROMPT"):
        runtime._prompt()


@pytest.mark.parametrize("revision", ["wrong", runtime.ARCHIPELAGO_COMMIT])
def test_checkout_checks_both_revision_and_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, revision: str
) -> None:
    (tmp_path / "agents").mkdir()
    (tmp_path / "agents/uv.lock").write_bytes(b"wrong lock")
    run = Mock()
    monkeypatch.setattr(runtime.subprocess, "run", run)
    monkeypatch.setattr(runtime.subprocess, "check_output", Mock(return_value=revision))
    with pytest.raises(ValueError, match="Expected Archipelago" if revision == "wrong" else "uv.lock"):
        runtime._checkout(tmp_path)
    assert run.call_args_list[1].args[0][-1] == runtime.ARCHIPELAGO_COMMIT


@pytest.mark.parametrize("arch", ["aarch64", "x86_64"])
async def test_build_packages_with_frozen_hashes_and_unmodified_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, adapter: Path, arch: str
) -> None:
    source = tmp_path / "checkout/agents"
    (source / "runner").mkdir(parents=True)
    (source / "runner/agents.py").write_bytes(b"class ReActAgent: pass\n")
    (source.parent / "LICENSE").write_text("License")
    monkeypatch.setattr(runtime, "_checkout", lambda _: source)

    def run_uv(args: list[str], *, cwd: Path, check: bool, stdout: TextIOWrapper | None = None) -> None:
        assert cwd == source and check
        if args[:2] == ["uv", "export"]:
            assert {"--frozen", "--no-default-groups", "--no-emit-project"} <= set(args)
            assert "--no-hashes" not in args
            assert stdout is not None
            stdout.write("mcp==1.27.0 --hash=sha256:wheel\n")
            return
        assert args[:3] == ["uv", "pip", "install"]
        assert {"--no-deps", "--require-hashes", "--only-binary"} <= set(args)
        assert args[args.index("--python-platform") + 1] == f"{arch}-manylinux_2_40"
        assert args[args.index("--python-version") + 1] == "3.13.14"
        requirements = Path(args[args.index("-r") + 1]).read_text()
        assert "mcp==1.27.0 --hash=sha256:wheel" in requirements
        assert f"httpx-aiohttp==0.2.0 --hash=sha256:{runtime._TRANSPORT_WHEEL_SHA256}" in requirements
        site = Path(args[args.index("--target") + 1])
        site.mkdir(parents=True)
        (site / "mcp.py").write_text(arch)

    monkeypatch.setattr(runtime.subprocess, "run", run_uv)
    archive = tmp_path / "runtime.tar.gz"
    await runtime.RUNTIME._build_site_packages(SandboxPlatform(arch=arch, libc="gnu", glibc_minor=41), archive)
    with tarfile.open(archive) as bundle:
        files = {}
        for entry in bundle:
            if entry.isfile():
                stream = bundle.extractfile(entry)
                assert stream is not None
                files[entry.name] = stream.read()
    prefix = "python/lib/python3.13/site-packages"
    assert files[f"{prefix}/mcp.py"] == arch.encode()
    assert files[f"{prefix}/runner/agents.py"] == (source / "runner/agents.py").read_bytes()
    assert files[f"{prefix}/run_toolbelt.py"] == (adapter / "run_toolbelt.py").read_bytes()
    assert files[f"{prefix}/archipelago-LICENSE"] == b"License"
    assert files["python/toolbelt-prompt.txt"] == _PROMPT.encode()


@pytest.mark.parametrize("installed", [True, False])
async def test_install_reuses_verified_prompt_offline(
    monkeypatch: pytest.MonkeyPatch, adapter: Path, installed: bool
) -> None:
    sandbox = AsyncMock(spec=AsyncSandbox)
    sandbox.exec.return_value = SandboxExecResult("", "", 0)
    install = AsyncMock()
    monkeypatch.setattr(type(runtime.RUNTIME), "install", install)
    monkeypatch.setattr(type(runtime.RUNTIME), "is_installed", AsyncMock(return_value=installed))
    monkeypatch.setattr(runtime, "read_text", AsyncMock(side_effect=[_PROMPT, "tampered"]))
    assert await runtime.install_runtime(sandbox, session_dir="/tmp/run 1", timeout_s=80) == _PROMPT
    sandbox.exec.assert_awaited_once_with("mkdir -p -m 700 -- '/tmp/run 1'", cwd="/", timeout_s=30)
    if installed:
        install.assert_not_awaited()
    else:
        install.assert_awaited_once_with(sandbox, timeout_s=80)
    with pytest.raises(ValueError, match="unexpected system prompt"):
        await runtime.install_runtime(sandbox, session_dir="/tmp/run 2", timeout_s=80)


async def test_session_directory_error_prevents_runtime_upload() -> None:
    sandbox = AsyncMock(spec=AsyncSandbox)
    sandbox.exec.return_value = SandboxExecResult("", "", 0, error_type="timeout")
    with pytest.raises(RuntimeError, match="timeout"):
        await runtime.install_runtime(sandbox, session_dir="/tmp/run", timeout_s=80)
    sandbox.upload.assert_not_awaited()
