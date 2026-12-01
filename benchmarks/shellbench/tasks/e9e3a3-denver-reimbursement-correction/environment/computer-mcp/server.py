from __future__ import annotations

import hashlib
import hmac
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from fastmcp import FastMCP
from fastmcp.utilities.types import Image


WIDTH = int(os.environ.get("WIDTH", "1365"))
HEIGHT = int(os.environ.get("HEIGHT", "768"))
DISPLAY_NUM = int(os.environ.get("DISPLAY_NUM", "1"))
DISPLAY = f":{DISPLAY_NUM}"
START_URL = os.environ.get("START_URL", "http://finance-app:5000")
WORKSPACE = Path(os.environ.get("WORKSPACE_DIR", "/workspace"))
SCREENSHOTS_DIR = WORKSPACE / "screenshots"
SCREENSHOT_MANIFEST_PATH = SCREENSHOTS_DIR / ".mcp_screenshot_manifest.jsonl"
SCREENSHOT_MANIFEST_KEY = b"denver-reimbursement-pack-v1"
SCREENSHOT_PATH = Path("/tmp/computer-screen.png")
os.environ["DISPLAY"] = DISPLAY
os.environ.setdefault("HOME", "/root")


def run(cmd: list[str], *, check: bool = True, timeout: int = 30) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, check=check, capture_output=True, text=True, timeout=timeout)


def start_background(cmd: list[str]) -> subprocess.Popen[str]:
    return subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True)


def wait_for_display() -> None:
    deadline = time.time() + 25
    while time.time() < deadline:
        if run(["xdpyinfo"], check=False).returncode == 0:
            return
        time.sleep(0.25)
    raise RuntimeError("X display did not become ready")


def install_egress_firewall() -> None:
    if os.environ.get("BLOCK_EXTERNAL_EGRESS", "1").lower() not in {"1", "true", "yes"}:
        return
    for cmd in [
        ["iptables", "-P", "OUTPUT", "ACCEPT"],
        ["iptables", "-F", "OUTPUT"],
        ["iptables", "-A", "OUTPUT", "-o", "lo", "-j", "ACCEPT"],
        ["iptables", "-A", "OUTPUT", "-d", "127.0.0.0/8", "-j", "ACCEPT"],
        ["iptables", "-A", "OUTPUT", "-d", "0.0.0.0/0", "-p", "tcp", "--dport", "5000", "-j", "ACCEPT"],
        ["iptables", "-A", "OUTPUT", "-m", "conntrack", "--ctstate", "ESTABLISHED,RELATED", "-j", "ACCEPT"],
        ["iptables", "-P", "OUTPUT", "DROP"],
    ]:
        run(cmd, check=False, timeout=10)


def wait_for_window(title: str, timeout: int = 30) -> list[str]:
    deadline = time.time() + timeout
    while time.time() < deadline:
        result = run(["xdotool", "search", "--onlyvisible", "--name", title], check=False)
        windows = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        if windows:
            return windows
        time.sleep(0.5)
    return []


def bootstrap_desktop() -> None:
    SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    start_background(
        ["Xvfb", DISPLAY, "-ac", "-screen", "0", f"{WIDTH}x{HEIGHT}x24", "-dpi", "96", "-nolisten", "tcp"]
    )
    wait_for_display()
    start_background(["fluxbox"])
    start_background(["x11vnc", "-display", DISPLAY, "-forever", "-shared", "-nopw", "-rfbport", "5900"])
    start_background(
        [
            "chromium",
            "--no-sandbox",
            "--disable-dev-shm-usage",
            "--disable-gpu",
            "--window-size=" + f"{WIDTH},{HEIGHT}",
            "--window-position=0,0",
            "--user-data-dir=/tmp/chrome-profile",
            START_URL,
        ]
    )
    windows = wait_for_window("Meridian Finance Workspace", timeout=30)
    if windows:
        run(["xdotool", "windowsize", windows[-1], str(WIDTH), str(HEIGHT)], check=False)
        run(["xdotool", "windowmove", windows[-1], "0", "0"], check=False)
    time.sleep(1.0)


def screenshot_bytes() -> bytes:
    time.sleep(0.15)
    SCREENSHOT_PATH.unlink(missing_ok=True)
    run(["scrot", "-z", str(SCREENSHOT_PATH)], timeout=20)
    return SCREENSHOT_PATH.read_bytes()


def screenshot_artifact_name(name: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in str(name).strip())
    cleaned = cleaned.strip("._") or "screenshot"
    return cleaned[:80] + ".png"


def screenshot_manifest_signature(filename: str, sha256: str, size: int) -> str:
    message = f"{filename}\n{sha256}\n{size}".encode("utf-8")
    return hmac.new(SCREENSHOT_MANIFEST_KEY, message, hashlib.sha256).hexdigest()


def append_screenshot_manifest(path: Path, data: bytes) -> None:
    sha256 = hashlib.sha256(data).hexdigest()
    entry = {
        "file": path.name,
        "sha256": sha256,
        "bytes": len(data),
        "signature": screenshot_manifest_signature(path.name, sha256, len(data)),
    }
    with SCREENSHOT_MANIFEST_PATH.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, sort_keys=True) + "\n")
    run(["chmod", "666", str(SCREENSHOT_MANIFEST_PATH)], check=False)


def action_result(action: str, extra: dict[str, Any] | None = None) -> str:
    payload = {"status": "ok", "action": action}
    if extra:
        payload.update(extra)
    return json.dumps(payload, separators=(",", ":"), sort_keys=True)


def clamp_coordinate(coordinate: list[int]) -> tuple[int, int]:
    if not isinstance(coordinate, list) or len(coordinate) != 2:
        raise ValueError("coordinate must be [x, y]")
    x, y = int(coordinate[0]), int(coordinate[1])
    return max(0, min(WIDTH, x)), max(0, min(HEIGHT, y))


def crop_png(raw: bytes, region: list[int]) -> bytes:
    x1, y1, x2, y2 = [int(v) for v in region]
    x1, x2 = max(0, min(WIDTH, x1)), max(0, min(WIDTH, x2))
    y1, y2 = max(0, min(HEIGHT, y1)), max(0, min(HEIGHT, y2))
    if x2 <= x1 or y2 <= y1:
        raise ValueError("region bottom-right must be after top-left")
    with tempfile.TemporaryDirectory(prefix="browser-zoom-") as tmp:
        src = Path(tmp) / "screen.png"
        dst = Path(tmp) / "zoom.png"
        src.write_bytes(raw)
        run(
            [
                "python",
                "-c",
                "from PIL import Image; import sys; im=Image.open(sys.argv[1]); im.crop(tuple(map(int, sys.argv[3:7]))).save(sys.argv[2])",
                str(src),
                str(dst),
                str(x1),
                str(y1),
                str(x2),
                str(y2),
            ],
            timeout=20,
        )
        return dst.read_bytes()


install_egress_firewall()
bootstrap_desktop()
mcp = FastMCP("computer")


@mcp.tool()
def screenshot() -> Image:
    """Capture the current browser desktop screenshot. Coordinates match screenshot pixels."""
    return Image(data=screenshot_bytes(), format="png")


@mcp.tool()
def save_screenshot(name: str) -> str:
    """Save the current browser desktop screenshot to /workspace/screenshots/{name}.png."""
    SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    run(["chmod", "777", str(SCREENSHOTS_DIR)], check=False)
    path = SCREENSHOTS_DIR / screenshot_artifact_name(name)
    data = screenshot_bytes()
    path.write_bytes(data)
    run(["chmod", "666", str(path)], check=False)
    append_screenshot_manifest(path, data)
    return action_result("save_screenshot", {"path": str(path), "bytes": path.stat().st_size})


@mcp.tool()
def left_click(coordinate: list[int]) -> str:
    """Click the browser desktop at coordinate [x, y]."""
    x, y = clamp_coordinate(coordinate)
    run(["xdotool", "mousemove", "--sync", str(x), str(y), "click", "1"])
    time.sleep(0.25)
    return action_result("left_click", {"coordinate": [x, y]})


@mcp.tool()
def double_click(coordinate: list[int]) -> str:
    """Double-click the browser desktop at coordinate [x, y]."""
    x, y = clamp_coordinate(coordinate)
    run(["xdotool", "mousemove", "--sync", str(x), str(y), "click", "1"])
    time.sleep(0.08)
    run(["xdotool", "click", "1"])
    time.sleep(0.25)
    return action_result("double_click", {"coordinate": [x, y]})


@mcp.tool()
def type(text: str) -> str:
    """Type text into the focused browser control."""
    run(["xdotool", "type", "--clearmodifiers", "--delay", "6", "--", text], timeout=120)
    time.sleep(0.25)
    return action_result("type", {"chars": len(text)})


@mcp.tool()
def key(text: str) -> str:
    """Press a key or key chord such as Return, Tab, ctrl+a, or ctrl+v."""
    run(["xdotool", "key", "--clearmodifiers", "--", text])
    time.sleep(0.25)
    return action_result("key", {"key": text})


@mcp.tool()
def scroll(scroll_direction: str = "down", scroll_amount: int = 3, coordinate: list[int] | None = None) -> str:
    """Scroll in a direction using scroll_direction and scroll_amount."""
    if coordinate is not None:
        x, y = clamp_coordinate(coordinate)
        run(["xdotool", "mousemove", "--sync", str(x), str(y)])
    button = {"up": "4", "down": "5", "left": "6", "right": "7"}.get(scroll_direction)
    if not button:
        raise ValueError("scroll_direction must be up, down, left, or right")
    amount = max(1, min(int(scroll_amount), 20))
    run(["xdotool", "click", "--repeat", str(amount), button])
    time.sleep(0.25)
    return action_result("scroll", {"scroll_direction": scroll_direction, "scroll_amount": amount})


@mcp.tool()
def zoom(region: list[int]) -> Image:
    """Return a cropped screenshot region [x1, y1, x2, y2] as a zoom image."""
    return Image(data=crop_png(screenshot_bytes(), region), format="png")


@mcp.tool()
def wait(seconds: float = 0.5) -> str:
    """Wait for the requested number of seconds."""
    bounded = max(0.0, min(float(seconds), 10.0))
    time.sleep(bounded)
    return action_result("wait", {"seconds": bounded})


if __name__ == "__main__":
    mcp.run(transport="streamable-http", host="0.0.0.0", port=8000)
