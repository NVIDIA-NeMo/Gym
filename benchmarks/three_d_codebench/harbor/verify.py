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
"""Run the publisher's Blender renderer in the separate verifier and record executability."""

import ctypes
import json
import os
import pwd
import shutil
import signal
import stat
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory


VIEWS = tuple(f"Image_{frame:03d}.png" for frame in (5, 15, 25, 35))


def _valid_view(path: Path, size: int) -> bool:
    from PIL import Image

    if path.is_symlink() or not path.is_file():
        return False
    try:
        with Image.open(path) as image:
            if image.format != "PNG" or image.size != (size, size):
                return False
            image.verify()
    except (OSError, SyntaxError, ValueError):
        return False
    return True


def _configure_supervisor() -> None:
    # The Linux verifier owns only its Blender jobs. Adopt orphaned descendants even if they start a new session.
    libc = ctypes.CDLL(None, use_errno=True)
    for option in (36, 38):  # PR_SET_CHILD_SUBREAPER, PR_SET_NO_NEW_PRIVS
        if libc.prctl(option, 1, 0, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), "Cannot isolate Blender processes")


def _reap_descendants() -> None:
    # Blender has already been waited for. Its children may themselves have children, so repeat until none remain.
    deadline = time.monotonic() + 5
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return
        if time.monotonic() >= deadline:
            raise RuntimeError("Blender descendants did not exit")
        if pid == 0:
            for child in Path("/proc/thread-self/children").read_text().split():
                with suppress(ProcessLookupError):
                    os.kill(int(child), signal.SIGKILL)
            time.sleep(0.01)


def _blender(directory: Path, account: str, args: list[str], *, deadline: float) -> str:
    user = pwd.getpwnam(account)
    directory.mkdir(mode=0o700)
    os.chown(directory, user.pw_uid, user.pw_gid)
    try:
        result = subprocess.run(
            ["blender", "--background", "--factory-startup", "--disable-autoexec", "--python-exit-code", "1", *args],
            cwd=directory,
            env={"PATH": os.environ["PATH"], "HOME": str(directory), "TMPDIR": str(directory), "LANG": "C.UTF-8"},
            user=user.pw_uid,
            group=user.pw_gid,
            extra_groups=[],
            stdin=subprocess.DEVNULL,
            timeout=max(0, deadline - time.monotonic()),
            check=False,
        )
    except subprocess.TimeoutExpired:
        return "ERR_TIMEOUT"
    finally:
        _reap_descendants()
    return "OK" if result.returncode == 0 else "ERR_EXEC"


def render(root: Path, script: Path, *, renderer: Path, control: bool = False) -> str:
    """Build, then render only the saved scene in a fresh Blender process under a different user."""
    for source in (renderer, renderer.with_name("build_scene.py"), renderer.with_name("load_scene.py")):
        shutil.copyfile(source, root / source.name)
        (root / source.name).chmod(0o644)

    deadline = time.monotonic() + 240
    build = root / "build"
    status = _blender(
        build,
        "bin" if control else "nobody",
        ["--python", str(root / "build_scene.py"), "--", str(script)],
        deadline=deadline,
    )
    if status != "OK":
        return status

    # Only accept a regular scene file after the last writer has exited. No build-side logs or images cross over.
    scene = build / "scene.blend"
    try:
        info = scene.lstat()
    except FileNotFoundError:
        return "ERR_EXEC"
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size == 0:
        return "ERR_EXEC"
    scene = scene.replace(root / "scene.blend")
    os.chown(scene, 0, 0)
    scene.chmod(0o444)
    output = root / "renders"
    size = 16 if control else 512
    command = [
        "--python",
        str(root / renderer.name),
        "--",
        "--blender-render",
        "--script",
        str(root / "load_scene.py"),
        "--output-dir",
        str(output),
        "--resolution",
        str(size),
        "--samples",
        "1" if control else "64",
    ]
    status = _blender(output, "sys" if control else "daemon", command, deadline=deadline)
    if status != "OK":
        return status
    log = output / "render_log.json"
    if log.is_symlink() or not log.is_file() or log.stat().st_size > 1_000_000:
        return "ERR_NOLOG"
    try:
        record = json.loads(log.read_text())
        status = record["status"]
        if status in ("ERR_EXEC", "ERR_NO_MESH", "ERR_RENDER"):
            return status
        if status != "OK" or record["n_views_rendered"] != 4 or record["n_meshes"] < 1:
            return "ERR_RENDER"
        if not all(_valid_view(output / view, size) for view in VIEWS):
            return "ERR_RENDER"
    except (KeyError, TypeError, ValueError, OSError):
        return "ERR_RENDER"
    return "OK"


def grade(case: str, *, workspace: Path, logs: Path, renderer: Path) -> None:
    """Persist the four views and scoring evidence, or raise for an unavailable verifier."""
    logs.mkdir(parents=True, exist_ok=True)
    logs.chmod(0o755)
    script = workspace / (case + ".py")
    status = "MISSING"
    if script.is_file() and not script.is_symlink():
        version = subprocess.check_output(["blender", "--version"], text=True, errors="replace").splitlines()[0]
        if version != "Blender 5.0.0":
            raise RuntimeError(f"Expected Blender 5.0.0, found {version}")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            root.chmod(0o755)
            submission = root / script.name
            shutil.copyfile(script, submission)
            submission.chmod(0o644)
            status = render(root, submission, renderer=renderer)
            if status not in {"OK", "ERR_NO_MESH"}:
                control = root / "control"
                control.mkdir()
                control.chmod(0o755)
                cube = control / "cube.py"
                cube.write_text("import bpy\nbpy.ops.mesh.primitive_cube_add()\n")
                cube.chmod(0o644)
                if render(control, cube, renderer=renderer, control=True) != "OK":
                    raise RuntimeError("Blender could not render the verifier's control mesh")
            details = logs / "renders"
            details.mkdir()
            raw = root / "renders/render_log.json"
            if raw.is_file() and not raw.is_symlink() and raw.stat().st_size <= 1_000_000:
                shutil.copyfile(raw, details / raw.name)
            for name in VIEWS:
                if _valid_view(root / "renders" / name, 512):
                    shutil.copyfile(root / "renders" / name, details / name)
    reward = int(status == "OK")
    (logs / "execution.json").write_text(json.dumps({"case": case, "status": status}) + "\n")
    (logs / "reward.json").write_text(json.dumps({"reward": reward, "executability": reward}) + "\n")


if __name__ == "__main__":
    try:
        _configure_supervisor()
        grade(
            sys.argv[1], workspace=Path("/workspace"), logs=Path("/logs/verifier"), renderer=Path("/tests/render.py")
        )
    except (ImportError, KeyError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"3DCodeBench verifier unavailable: {exc}", file=sys.stderr)
        sys.exit(75)
