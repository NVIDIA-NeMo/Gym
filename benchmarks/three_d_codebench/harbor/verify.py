# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run the publisher's Blender renderer in the separate verifier and record executability."""

import json
import os
import pwd
import shutil
import subprocess
import sys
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


def render(root: Path, script: Path, *, control: bool = False) -> str:
    """Render as an unprivileged user. The verifier owns its tests and final evidence directory."""
    user = pwd.getpwnam("nobody")
    output = root / ("control" if control else "renders")
    output.mkdir()
    os.chown(output, user.pw_uid, user.pw_gid)
    size = 16 if control else 512
    command = [
        "blender",
        "--background",
        "--factory-startup",
        "--python",
        str(root / "render.py"),
        "--",
        "--blender-render",
        "--script",
        str(script),
        "--output-dir",
        str(output),
        "--resolution",
        str(size),
        "--samples",
        "1" if control else "64",
    ]
    try:
        subprocess.run(
            command,
            cwd=output,
            env={"PATH": os.environ["PATH"], "HOME": str(output), "LANG": "C.UTF-8"},
            user=user.pw_uid,
            group=user.pw_gid,
            extra_groups=[],
            timeout=240,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return "ERR_TIMEOUT"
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
            shutil.copyfile(renderer, root / "render.py")
            submission = root / (case + ".py")
            shutil.copyfile(script, submission)
            for path in (root / "render.py", submission):
                path.chmod(0o644)
            status = render(root, submission)
            if status in {"ERR_RENDER", "ERR_NOLOG", "ERR_TIMEOUT"}:
                control = root / "cube.py"
                control.write_text("import bpy\nbpy.ops.mesh.primitive_cube_add()\n")
                control.chmod(0o644)
                if render(root, control, control=True) != "OK":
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
        grade(
            sys.argv[1], workspace=Path("/workspace"), logs=Path("/logs/verifier"), renderer=Path("/tests/render.py")
        )
    except (ImportError, KeyError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"3DCodeBench verifier unavailable: {exc}", file=sys.stderr)
        sys.exit(75)
