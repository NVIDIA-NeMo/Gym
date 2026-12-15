# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Renders an HTML answer in the web box with one page load in the Chromium headless shell, driven over the DevTools
protocol on a pipe (standard library only): the page's scripts run for 5 s of virtual time, then virtual time stops
and the screenshot and the visible text are both read from that same page state. The text is measured by vistext.js
in an isolated JavaScript world, so nothing the page defines or replaces (btoa, JSON, prototypes, globals) reaches the
measurement or its serialization. A candidate word counts only if its glyphs show: with the page's scripts disabled,
the page is captured twice more, once with the candidate text hidden and once with each candidate element's text in
its own colour, and a separate blank page counts, per word box, the pixels that change towards that colour
(inkvis.js). Text under other content, including other text, has no such pixels.
  python3 -I render_html.py <headless_shell> <W> <H> <page.html> <out.png>
Prints "TEXT <base64 of a JSON list of strings>". Exit codes: 0 rendered, 5 the browser gave no image."""

import base64
import json
import os
import select
import subprocess
import sys
import time
from pathlib import Path


ARGS = [
    "--no-sandbox", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=1",
    "--run-all-compositor-stages-before-draw", "--no-first-run", "--mute-audio", "--disable-background-networking",
    "--disable-extensions", "--remote-debugging-pipe",
]  # fmt: skip
BOX = Path(__file__).parent
VIRTUAL_TIME_MS = 5000
DEADLINE_S = 60
# A word shows if its own ink covers at least this share of its box (and at least 2 pixels).
MIN_INK_SHARE = 0.02


class DevTools:
    """DevTools protocol over the browser's pipe: JSON messages, each ended by a NUL byte."""

    def __init__(self, read_fd: int, write_fd: int) -> None:
        self.read_fd, self.write_fd, self.buffer, self.next_id, self.events = read_fd, write_fd, b"", 0, []
        self.deadline = time.monotonic() + DEADLINE_S

    def _receive(self) -> dict:
        while b"\0" not in self.buffer:
            left = self.deadline - time.monotonic()
            if left <= 0 or not select.select([self.read_fd], [], [], left)[0]:
                raise TimeoutError("browser did not answer in time")
            chunk = os.read(self.read_fd, 1 << 20)
            if not chunk:
                raise EOFError("browser closed the pipe")
            self.buffer += chunk
        message, self.buffer = self.buffer.split(b"\0", 1)
        return json.loads(message)

    def send(self, method: str, params: dict | None = None, session: str | None = None) -> dict:
        self.next_id += 1
        message = {"id": self.next_id, "method": method, "params": params or {}}
        if session:
            message["sessionId"] = session
        os.write(self.write_fd, json.dumps(message).encode() + b"\0")
        while True:
            reply = self._receive()
            if reply.get("id") == self.next_id:
                if "error" in reply:
                    raise RuntimeError(f"{method}: {reply['error']}")
                return reply.get("result", {})
            self.events.append(reply)

    def wait_for(self, method: str) -> dict:
        while True:
            for i, event in enumerate(self.events):
                if event.get("method") == method:
                    return self.events.pop(i)
            self.events.append(self._receive())


def evaluate(cdp: DevTools, session: str, expression: str, **params) -> object:
    reply = cdp.send("Runtime.evaluate", {"expression": expression, "returnByValue": True, **params}, session)
    if "exceptionDetails" in reply:
        raise RuntimeError(f"measure failed: {reply['exceptionDetails'].get('text')}")
    return reply.get("result", {}).get("value")


def call(cdp: DevTools, session: str, name: str, *args: object) -> object:
    """Await globalThis[name](*args) in the analysis page, arguments passed as JSON."""
    expression = f"{name}({', '.join(json.dumps(a) for a in args)})"
    return evaluate(cdp, session, expression, awaitPromise=True)


def render(shell: str, width: int, height: int, page: Path, out: Path) -> list[str]:
    to_browser_r, to_browser_w = os.pipe()
    from_browser_r, from_browser_w = os.pipe()

    def use_fds_3_and_4() -> None:  # the browser reads commands on fd 3 and writes replies on fd 4
        os.dup2(to_browser_r, 3)
        os.dup2(from_browser_w, 4)

    browser = subprocess.Popen(
        [shell, *ARGS, f"--window-size={width},{height}", "about:blank"],
        preexec_fn=use_fds_3_and_4, pass_fds=(3, 4), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )  # fmt: skip
    os.close(to_browser_r)
    os.close(from_browser_w)
    try:
        cdp = DevTools(from_browser_r, to_browser_w)
        targets = cdp.send("Target.getTargets")["targetInfos"]
        target = next(t["targetId"] for t in targets if t["type"] == "page")
        session = cdp.send("Target.attachToTarget", {"targetId": target, "flatten": True})["sessionId"]
        cdp.send("Emulation.setVirtualTimePolicy", {"policy": "pause"}, session)
        cdp.send("Page.navigate", {"url": page.resolve().as_uri()}, session)
        budget = {"policy": "pauseIfNetworkFetchesPending", "budget": VIRTUAL_TIME_MS}
        cdp.send("Emulation.setVirtualTimePolicy", budget, session)
        cdp.wait_for("Emulation.virtualTimeBudgetExpired")
        cdp.send("Emulation.setVirtualTimePolicy", {"policy": "pause"}, session)
        real = cdp.send("Page.captureScreenshot", {"format": "png"}, session)["data"]
        out.write_bytes(base64.b64decode(real))
        frame = cdp.send("Page.getFrameTree", {}, session)["frameTree"]["frame"]["id"]
        world = cdp.send("Page.createIsolatedWorld", {"frameId": frame, "worldName": "vistext"}, session)
        context = {"contextId": world["executionContextId"]}
        items = evaluate(cdp, session, (BOX / "vistext.js").read_text(), **context)
        if not isinstance(items, list) or not items:
            return []
        # From here on no page script runs, so the page cannot react to the two captures below. The analysis runs in a
        # fresh blank page that holds nothing of the candidate's.
        cdp.send("Emulation.setScriptExecutionDisabled", {"value": True}, session)
        target = cdp.send("Target.createTarget", {"url": "about:blank"})["targetId"]
        page = cdp.send("Target.attachToTarget", {"targetId": target, "flatten": True})["sessionId"]
        for name in ("inkvis.js", "htmlink.js"):
            evaluate(cdp, page, (BOX / name).read_text())
        evaluate(cdp, session, "__vt.paint(null)", **context)
        bg = cdp.send("Page.captureScreenshot", {"format": "png"}, session)["data"]
        colours = call(cdp, page, "pickColours", items, bg)
        evaluate(cdp, session, f"__vt.paint({json.dumps(colours)})", **context)
        ink = cdp.send("Page.captureScreenshot", {"format": "png"}, session)["data"]
        value = call(cdp, page, "shownWords", items, colours, real, bg, ink, MIN_INK_SHARE)
        return [str(x) for x in value] if isinstance(value, list) else []
    finally:
        browser.kill()
        browser.wait()


def main() -> int:
    shell, page, out = sys.argv[1], Path(sys.argv[4]), Path(sys.argv[5])
    width, height = int(sys.argv[2]), int(sys.argv[3])
    try:
        text = render(shell, width, height, page, out)
    except Exception as error:  # noqa: BLE001 (a page that hangs or crashes the browser gave no image)
        print(f"browser: {type(error).__name__}: {error}"[:500], file=sys.stderr)
        return 5
    if not out.is_file() or out.stat().st_size == 0:
        return 5
    print("TEXT " + base64.b64encode(json.dumps(text).encode()).decode())
    return 0


if __name__ == "__main__":
    sys.exit(main())
