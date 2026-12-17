# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Episode-local MCP media tools for the ClawEval OpenCode sandbox."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlparse


WORKSPACE = Path("/workspace").resolve()
STATE_DIR = WORKSPACE / ".claw_tools"
# Explicit sandbox budgets, separate from the media tool's seven arguments. A valid request is never silently shortened
# to the remaining budget. 64 frames per call is the ClawEval eval's own cap. The episode budget keeps a history that
# retains every image (1,222 tokens per 1280x720 frame) inside a 262,144-token context with an 8,192-token output cap.
MAX_MEDIA_FRAMES = 64
MAX_EPISODE_FRAMES = 160
# The ClawEval eval re-encodes every tool image this way before the model sees it (its tool_image_max_dimension and
# tool_image_quality settings).
EVAL_IMAGE_MAX_DIMENSION = 1280
EVAL_IMAGE_JPEG_QUALITY = 60


def _pil_image():
    from PIL import Image

    return Image


def _media_output_budget(value: str | None) -> int:
    """Read the deployment's bounded byte allowance without changing frame pixels."""
    if value is None:
        return 256 * 1024 * 1024
    try:
        budget = int(value)
    except ValueError as exc:
        raise ValueError("CLAW_MEDIA_MAX_OUTPUT_BYTES must be an integer from 1 through 1073741824") from exc
    if not 1 <= budget <= 1024**3:
        raise ValueError("CLAW_MEDIA_MAX_OUTPUT_BYTES must be an integer from 1 through 1073741824")
    return budget


MAX_MEDIA_OUTPUT_BYTES = _media_output_budget(os.environ.get("CLAW_MEDIA_MAX_OUTPUT_BYTES"))
MAX_SCREEN_DIMENSION = 4096

READ_MEDIA_SCHEMA = {
    "type": "object",
    "properties": {
        "path": {"type": "string", "description": "Path to the image, PDF, audio, or video file."},
        "media_type": {
            "type": "string",
            "enum": ["auto", "image", "audio", "video", "pdf"],
            "default": "auto",
        },
        "max_frames": {"type": "integer", "minimum": 1, "maximum": MAX_MEDIA_FRAMES, "default": 8},
        "fps": {"type": "number", "exclusiveMinimum": 0, "maximum": 8, "default": 1},
        "start_time": {"type": "number", "minimum": 0, "default": 0},
        "end_time": {"type": ["number", "null"]},
        "screen_size": {"type": "string", "description": "Resize output dimension, e.g. '1280x720'."},
    },
    "required": ["path"],
    "additionalProperties": False,
}

SCREENSHOT_SCHEMA = {
    "type": "object",
    "properties": {
        "url": {"type": "string"},
        "wait_seconds": {"type": "number", "minimum": 0, "maximum": 30, "default": 2},
        "frame_count": {"type": "integer", "minimum": 1, "maximum": 8, "default": 4},
        "viewport_width": {"type": "integer", "minimum": 320, "maximum": 1920, "default": 1080},
        "viewport_height": {"type": "integer", "minimum": 240, "maximum": 1080, "default": 720},
    },
    "required": ["url"],
}


def _finite_number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def _workspace_path(value: object) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError("path must be a non-empty string")
    path = Path(value)
    path = (WORKSPACE / path).resolve() if not path.is_absolute() else path.resolve()
    if not path.is_relative_to(WORKSPACE) or not path.is_file():
        raise ValueError("media path must identify a file under /workspace")
    return path


def _screen_dimensions(value: object) -> tuple[int, int]:
    if not isinstance(value, str):
        raise ValueError("screen_size must be a WIDTHxHEIGHT string")
    try:
        width, height = map(int, value.lower().split("x", 1))
    except ValueError as exc:
        raise ValueError("screen_size must be WIDTHxHEIGHT") from exc
    if not 32 <= width <= MAX_SCREEN_DIMENSION or not 32 <= height <= MAX_SCREEN_DIMENSION:
        raise ValueError(f"screen_size dimensions must be between 32 and {MAX_SCREEN_DIMENSION}")
    return width, height


def _as_eval_jpeg(raw: bytes, mime: str) -> tuple[bytes, str]:
    """The image as the ClawEval eval delivers it: longest side at most 1280, JPEG quality 60, transparency on white."""
    Image = _pil_image()
    try:
        with Image.open(io.BytesIO(raw)) as image:
            width, height = image.size
            if max(width, height) > EVAL_IMAGE_MAX_DIMENSION:
                scale = EVAL_IMAGE_MAX_DIMENSION / max(width, height)
                size = (max(1, int(width * scale)), max(1, int(height * scale)))
                image = image.resize(size, Image.Resampling.LANCZOS)
            if image.mode not in ("RGB", "L"):
                background = Image.new("RGB", image.size, (255, 255, 255))
                if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
                    background.paste(image, mask=image.split()[-1])
                else:
                    background.paste(image)
                image = background
            output = io.BytesIO()
            image.save(output, format="JPEG", quality=EVAL_IMAGE_JPEG_QUALITY)
            return output.getvalue(), "image/jpeg"
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        # As in the eval, an image it cannot re-encode goes to the model unchanged.
        return raw, mime


def _image(path: Path, *, screen_size: tuple[int, int] | None = None) -> dict:
    if path.stat().st_size > MAX_MEDIA_OUTPUT_BYTES:
        raise ValueError(f"Media output exceeds the {MAX_MEDIA_OUTPUT_BYTES}-byte tool budget")
    Image = _pil_image()
    raw = path.read_bytes()
    try:
        with Image.open(io.BytesIO(raw)) as image:
            image.load()
            mime = Image.MIME.get(image.format)
            if screen_size is not None:
                image.thumbnail(screen_size, Image.Resampling.LANCZOS)
                output = io.BytesIO()
                image.convert("RGBA" if "A" in image.getbands() else "RGB").save(output, format="PNG")
                raw = output.getvalue()
                mime = "image/png"
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        raise ValueError(f"{path.name} is not a decodable image. Use media_type='video' for video files.") from exc
    if mime is None:
        raise ValueError(f"{path.name} has an unsupported image format")
    raw, mime = _as_eval_jpeg(raw, mime)
    if len(raw) > MAX_MEDIA_OUTPUT_BYTES:
        raise ValueError(f"Media output exceeds the {MAX_MEDIA_OUTPUT_BYTES}-byte tool budget")
    return {
        "type": "image",
        "mimeType": mime,
        "data": base64.b64encode(raw).decode(),
    }


def _probe(path: Path) -> dict:
    completed = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height:format=duration",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    record = json.loads(completed.stdout)
    streams = record.get("streams") or []
    if not streams:
        raise ValueError("File contains no video stream")
    stream = streams[0]
    fmt = record.get("format") or {}
    if "duration" not in fmt or "width" not in stream or "height" not in stream:
        raise ValueError("Video stream metadata is incomplete")
    return {
        "duration_s": float(fmt["duration"]),
        "width": stream["width"],
        "height": stream["height"],
    }


_FITZ_RENDER_HELPER = """\
import json
import sys
from pathlib import Path
import fitz

pdf, out_dir = sys.argv[1], Path(sys.argv[2])
max_pages, w, h, max_bytes = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
with fitz.open(pdf) as doc:
    total = len(doc)
    assert total > 0, "no renderable PDF pages"
    written = 0
    for idx in range(min(total, max_pages)):
        page = doc.load_page(idx)
        r = page.rect
        assert r.width > 0 and r.height > 0, f"page {idx + 1} invalid dimensions"
        s = min(w / r.width, h / r.height, 2.0)
        data = page.get_pixmap(matrix=fitz.Matrix(s, s), alpha=False).tobytes("png")
        written += len(data)
        assert written <= max_bytes, f"exceeds {max_bytes}-byte tool budget"
        (out_dir / f"{idx + 1:03d}.png").write_bytes(data)
print(json.dumps({"total_pages": total}))
"""


def _render_pdf_pages(
    path: Path,
    destination: Path,
    *,
    max_pages: int,
    screen_size: tuple[int, int],
    max_bytes: int | None = None,
    timeout_s: int = 180,
) -> int:
    """Render up to ``max_pages`` PDF pages into ``destination`` under strict time and byte caps."""
    width, height = screen_size
    byte_cap = MAX_MEDIA_OUTPUT_BYTES if max_bytes is None else max_bytes
    try:
        import fitz as _fitz_probe  # type: ignore[import-not-found]
    except ImportError:
        _fitz_probe = None

    if _fitz_probe is not None:
        proc = subprocess.run(
            [
                sys.executable,
                "-I",
                "-c",
                _FITZ_RENDER_HELPER,
                str(path),
                str(destination),
                str(max_pages),
                str(width),
                str(height),
                str(byte_cap),
            ],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout_s,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "").strip()[-400:]
            raise ValueError(f"Failed to render PDF {path.name}: {detail}")
        return int(json.loads(proc.stdout.strip().splitlines()[-1])["total_pages"])

    pdftoppm = shutil.which("pdftoppm")
    if not pdftoppm:
        raise RuntimeError("PDF rendering requires PyMuPDF (fitz) or poppler-utils (pdftoppm)")
    total_pages: int | None = None
    pdfinfo = shutil.which("pdfinfo")
    if pdfinfo:
        info = subprocess.run([pdfinfo, str(path)], capture_output=True, text=True, errors="replace", timeout=30)
        if info.returncode == 0:
            for line in info.stdout.splitlines():
                if line.startswith("Pages:"):
                    try:
                        total_pages = int(line.split(":", 1)[1].strip())
                    except ValueError:
                        total_pages = None
                    break
    subprocess.run(
        [
            pdftoppm,
            "-png",
            "-r",
            "150",
            "-f",
            "1",
            "-l",
            str(max_pages),
            "-scale-to",
            str(max(width, height)),
            str(path),
            str(destination / "page"),
        ],
        check=True,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=timeout_s,
    )
    rendered = sorted(destination.glob("page-*.png"), key=lambda p: int(p.stem.rsplit("-", 1)[1]))
    if not rendered:
        raise ValueError(f"No pages were rendered from PDF {path.name}")
    Image = _pil_image()
    total_bytes = 0
    for index, page_path in enumerate(rendered, 1):
        with Image.open(page_path) as image:
            if image.width > width or image.height > height:
                image.thumbnail((width, height), Image.Resampling.LANCZOS)
                image.convert("RGB").save(page_path, format="PNG")
        total_bytes += page_path.stat().st_size
        if total_bytes > byte_cap:
            raise ValueError(f"Media output exceeds the {byte_cap}-byte tool budget")
        page_path.rename(destination / f"{index:03d}.png")
    return total_pages if total_pages is not None else len(rendered)


class MediaServer:
    def __init__(self) -> None:
        self.calls = 0
        self.errors = 0
        self.frames = 0

    def _write_metrics(self) -> None:
        try:
            STATE_DIR.mkdir(parents=True, exist_ok=True)
            (STATE_DIR / "metrics.json").write_text(
                json.dumps(
                    {
                        "media_tool_calls": self.calls,
                        "media_tool_errors": self.errors,
                        "media_frames": self.frames,
                    },
                    indent=2,
                )
                + "\n"
            )
        except OSError:
            pass

    def _remaining(self, requested: int, *, maximum: int = 64) -> int:
        if type(requested) is not int or not 1 <= requested <= maximum:
            raise ValueError(f"frame count must be an integer from 1 to {maximum}")
        remaining = MAX_EPISODE_FRAMES - self.frames
        if requested > remaining:
            raise ValueError(
                f"Requested {requested} frames exceeds the remaining episode media budget of {max(0, remaining)}"
            )
        return requested

    def read_media(self, args: dict) -> dict:
        unknown = set(args) - READ_MEDIA_SCHEMA["properties"].keys()
        if unknown:
            raise ValueError(f"Unsupported ReadMedia arguments: {', '.join(sorted(unknown))}")
        path = _workspace_path(args.get("path"))
        requested_type = args.get("media_type", "auto")
        if requested_type not in READ_MEDIA_SCHEMA["properties"]["media_type"]["enum"]:
            raise ValueError("media_type must be auto, image, audio, video, or pdf")
        suffix = path.suffix.lower()
        media_type = requested_type
        if requested_type == "auto":
            media_type = (
                "image"
                if suffix in {".bmp", ".gif", ".jpeg", ".jpg", ".png", ".webp"}
                else "video"
                if suffix in {".avi", ".m4v", ".mkv", ".mov", ".mp4", ".webm"}
                else "audio"
                if suffix in {".aac", ".flac", ".m4a", ".mp3", ".ogg", ".wav"}
                else "pdf"
                if suffix == ".pdf"
                else "unknown"
            )
        if media_type == "image":
            self._remaining(1)
            size = _screen_dimensions(args["screen_size"]) if "screen_size" in args else None
            image = _image(path, screen_size=size)
            self.frames += 1
            return {
                "content": [
                    {"type": "text", "text": f"Image: {path.name}"},
                    image,
                ],
                "isError": False,
            }
        if media_type == "pdf":
            count = self._remaining(args.get("max_frames", 8), maximum=MAX_MEDIA_FRAMES)
            width, height = _screen_dimensions(args.get("screen_size", "1600x1600"))
            stat_info = path.stat()
            key = hashlib.sha256(
                json.dumps(["pdf", str(path), stat_info.st_size, stat_info.st_mtime_ns, count, width, height]).encode()
            ).hexdigest()
            frames_root = STATE_DIR / "frames"
            frames_root.mkdir(parents=True, exist_ok=True)
            destination = frames_root / key
            meta_path = destination / "meta.json"
            if not destination.is_dir() or not meta_path.is_file():
                staging = Path(tempfile.mkdtemp(prefix=f"pdf-{key[:8]}-", dir=frames_root))
                try:
                    total_pages = _render_pdf_pages(
                        path,
                        staging,
                        max_pages=count,
                        screen_size=(width, height),
                        max_bytes=MAX_MEDIA_OUTPUT_BYTES,
                    )
                    staged_frames = sorted(staging.glob("*.png"))
                    if not staged_frames:
                        raise ValueError("No pages were rendered from the PDF")
                    if len(staged_frames) > count:
                        raise ValueError("Rendered PDF page count exceeds max_frames")
                    if sum(frame.stat().st_size for frame in staged_frames) > MAX_MEDIA_OUTPUT_BYTES:
                        raise ValueError(f"Media output exceeds the {MAX_MEDIA_OUTPUT_BYTES}-byte tool budget")
                    (staging / "meta.json").write_text(json.dumps({"total_pages": total_pages}))
                    if destination.exists():
                        shutil.rmtree(destination)
                    os.replace(staging, destination)
                except BaseException:
                    shutil.rmtree(staging, ignore_errors=True)
                    raise
            total_pages = int(json.loads(meta_path.read_text())["total_pages"])
            frames = sorted(destination.glob("*.png"))
            if not frames:
                raise ValueError("No pages were rendered from the PDF")
            if len(frames) > count:
                raise ValueError("Rendered PDF page count exceeds max_frames")
            output_bytes = sum(frame.stat().st_size for frame in frames)
            if output_bytes > MAX_MEDIA_OUTPUT_BYTES:
                raise ValueError(f"Media output exceeds the {MAX_MEDIA_OUTPUT_BYTES}-byte tool budget")
            images = [_image(frame) for frame in frames]
            self.frames += len(images)
            suffix_note = " (truncated to max_frames)" if total_pages > len(frames) else ""
            return {
                "content": [
                    {
                        "type": "text",
                        "text": f"PDF: {path.name}. Returned {len(frames)} of {total_pages} page(s){suffix_note}.",
                    },
                    *images,
                ],
                "isError": False,
            }
        if media_type != "video":
            raise ValueError(f"This environment supports image/video/pdf media, not {media_type}")

        start = _finite_number(args.get("start_time", 0), "start_time")
        raw_end = args.get("end_time")
        end = None if raw_end is None else _finite_number(raw_end, "end_time")
        fps = _finite_number(args.get("fps", 1), "fps")
        if start < 0 or (end is not None and end <= start) or not 0 < fps <= 8:
            raise ValueError("Require 0 <= start_time < end_time within the video and 0 < fps <= 8")
        count = self._remaining(args.get("max_frames", 8), maximum=MAX_MEDIA_FRAMES)
        width, height = _screen_dimensions(args.get("screen_size", "1280x720"))
        info = _probe(path)
        duration = _finite_number(info["duration_s"], "video duration")
        if not start < duration:
            raise ValueError("start_time must be within the video")
        end = duration if end is None else min(end, duration)
        key = hashlib.sha256(
            json.dumps([str(path), path.stat().st_mtime_ns, start, end, fps, count, width, height]).encode()
        ).hexdigest()
        frames_root = STATE_DIR / "frames"
        frames_root.mkdir(parents=True, exist_ok=True)
        destination = frames_root / key
        if not (destination.is_dir() and list(destination.glob("*.png"))):
            staging = Path(tempfile.mkdtemp(prefix=".frames-", dir=frames_root))
            try:
                subprocess.run(
                    [
                        "ffmpeg",
                        "-nostdin",
                        "-v",
                        "error",
                        "-threads",
                        "1",
                        "-ss",
                        str(start),
                        "-i",
                        str(path),
                        "-t",
                        str(end - start),
                        "-vf",
                        f"fps={fps},scale={width}:{height}:force_original_aspect_ratio=decrease",
                        "-frames:v",
                        str(count),
                        "-filter_threads",
                        "1",
                        str(staging / "%03d.png"),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=180,
                )
                staged_frames = sorted(staging.glob("*.png"))
                if not staged_frames:
                    raise ValueError("No frames were decoded from the selected video interval")
                if len(staged_frames) > count:
                    raise ValueError("Decoded frame count exceeds max_frames")
                if sum(frame.stat().st_size for frame in staged_frames) > MAX_MEDIA_OUTPUT_BYTES:
                    raise ValueError(f"Media output exceeds the {MAX_MEDIA_OUTPUT_BYTES}-byte tool budget")
                if destination.exists():
                    shutil.rmtree(destination, ignore_errors=True)
                shutil.move(str(staging), str(destination))
            finally:
                if staging.exists():
                    shutil.rmtree(staging, ignore_errors=True)
        frames = sorted(destination.glob("*.png"))
        if not frames:
            raise ValueError("No frames were decoded from the selected video interval")
        if len(frames) > count:
            raise ValueError("Decoded frame count exceeds max_frames")
        output_bytes = sum(frame.stat().st_size for frame in frames)
        if output_bytes > MAX_MEDIA_OUTPUT_BYTES:
            raise ValueError(f"Media output exceeds the {MAX_MEDIA_OUTPUT_BYTES}-byte tool budget")
        images = [_image(frame) for frame in frames]
        self.frames += len(images)
        return {
            "content": [
                {
                    "type": "text",
                    "text": (
                        f"Video: {info['duration_s']:.3f}s, {info['width']}x{info['height']}. "
                        f"Returned {len(frames)} chronological frames from {start:.3f}s to {end:.3f}s."
                    ),
                },
                *images,
            ],
            "isError": False,
        }

    def browser_screenshot(self, args: dict) -> dict:
        url = args.get("url")
        if not isinstance(url, str) or urlparse(url).scheme not in {"http", "https", "file"}:
            raise ValueError("url must use http, https, or file")
        wait = _finite_number(args.get("wait_seconds", 2), "wait_seconds")
        if not 0 <= wait <= 30:
            raise ValueError("wait_seconds must be between 0 and 30")
        count = self._remaining(args.get("frame_count", 4), maximum=8)
        width = args.get("viewport_width", 1080)
        height = args.get("viewport_height", 720)
        if type(width) is not int or type(height) is not int or not 320 <= width <= 1920 or not 240 <= height <= 1080:
            raise ValueError("viewport dimensions are outside the supported range")
        bundled = [
            *Path("/ms-playwright").glob("chromium-*/chrome-linux/chrome"),
            *Path("/ms-playwright").glob("chromium-*/chrome-linux64/chrome"),
            *Path("/ms-playwright").glob(
                "chromium_headless_shell-*/chrome-headless-shell-linux64/chrome-headless-shell"
            ),
        ]
        chromium = shutil.which("chromium") or shutil.which("chromium-browser")
        if chromium is None and bundled:
            chromium = str(sorted(bundled)[-1])
        if not chromium:
            raise RuntimeError("chromium is not installed")
        output = Path(tempfile.mkdtemp(prefix="browser-", dir=STATE_DIR))
        frames = []
        for index in range(count):
            delay_ms = round(wait * 1000 * (index + 1) / count)
            target = output / f"{index:03d}.png"
            subprocess.run(
                [
                    chromium,
                    "--headless",
                    "--no-sandbox",
                    "--disable-gpu",
                    "--hide-scrollbars",
                    f"--user-data-dir={output / f'profile-{index}'}",
                    f"--window-size={width},{height}",
                    f"--virtual-time-budget={delay_ms}",
                    f"--screenshot={target}",
                    url,
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=max(60, int(wait) + 30),
            )
            frames.append(target)
        self.frames += len(frames)
        return {
            "content": [
                {"type": "text", "text": f"Captured {len(frames)} screenshots over {wait:.3f}s."},
                *[_image(frame) for frame in frames],
            ],
            "isError": False,
        }

    def call(self, params: dict) -> dict:
        self.calls += 1
        try:
            name = params.get("name")
            arguments = params.get("arguments") or {}
            if not isinstance(arguments, dict):
                raise ValueError("tool arguments must be an object")
            if name == "ReadMedia":
                result = self.read_media(arguments)
            elif name == "BrowserScreenshot":
                result = self.browser_screenshot(arguments)
            else:
                raise ValueError(f"Unknown ClawEval media tool: {name}")
        except (ValueError, TypeError, LookupError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
            self.errors += 1
            result = {"content": [{"type": "text", "text": str(exc)[:1000]}], "isError": True}
        self._write_metrics()
        return result

    def handle(self, message: dict) -> dict | None:
        if "id" not in message:
            return None
        method = message.get("method")
        if method == "initialize":
            result = {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "claweval-media", "version": "1.0.0"},
            }
        elif method == "tools/list":
            result = {
                "tools": [
                    {
                        "name": "ReadMedia",
                        "description": (
                            "Read a workspace image, render PDF pages as images, or sample a video clip at "
                            "the requested fps, returning at most max_frames visual frames. Supports up to "
                            f"{MAX_MEDIA_FRAMES} frames per call, a {MAX_EPISODE_FRAMES}-frame episode budget, and "
                            f"{MAX_MEDIA_OUTPUT_BYTES // (1024**2)} MiB of image data per call. "
                            "Audio decoding is unavailable in this environment."
                        ),
                        "inputSchema": READ_MEDIA_SCHEMA,
                    },
                    {
                        "name": "BrowserScreenshot",
                        "description": "Capture chronological screenshots of a webpage or animation.",
                        "inputSchema": SCREENSHOT_SCHEMA,
                    },
                ]
            }
        elif method == "tools/call":
            result = self.call(message.get("params") or {})
        elif method == "ping":
            result = {}
        else:
            return {
                "jsonrpc": "2.0",
                "id": message["id"],
                "error": {"code": -32601, "message": "Method not found"},
            }
        return {"jsonrpc": "2.0", "id": message["id"], "result": result}


def main() -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    server = MediaServer()
    for line in sys.stdin:
        response = server.handle(json.loads(line))
        if response is not None:
            print(json.dumps(response), flush=True)


if __name__ == "__main__":
    main()
