#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fail-closed leak check, run *inside* the environment where agent code runs
(OpenSandbox shell, gpu.run jail) before any RL launch.

Fails if agent code could reach the internet, hidden labels, the raw corpus
(its _SUCCESS.json markers are never copied into the public bank), secrets, or
other tasks. Exit 0 only when every check passed and the file walk finished.

usage: python3 leak_preflight.py [--root /] [--time-limit 600] [--no-network]
                                 [--allow-env NAME=VALUE ...]  (a known placeholder, not a secret)
                                 [--require-url URL ...]  (must be reachable, e.g. the model server)
                                 [--own-run-root DIR [--allow-visible PATH ...]]
                                 [--deny-path PATH ...]  (must not be readable, e.g. /mnt/s3-data)

--own-run-root: this task's run dir. It must be readable, and the dirs above it (run group,
runs root) must show nothing else, also through /proc/<pid>/root of every reachable process.
--allow-visible: other paths the task may see there (e.g. its GPU queue view).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import socket
import struct
import sys
import time
import urllib.request


FORBIDDEN_NAMES = {
    "CANARY_DO_NOT_EXPOSE": "private task-bank dir",
    "answers.csv": "hidden labels",
    "carve_status.jsonl": "private task-bank root",
    "_SUCCESS.json": "raw (uncarved) corpus",
    ".env": "secrets file",
}
SKIP_DIRS = {"/proc", "/sys", "/dev"}
SECRET_ENV = re.compile(r"(TOKEN|SECRET|API_KEY|PASSWORD|GRADING_URL|OPENSANDBOX)", re.I)
HOSTS = [
    ("kaggle.com", 443),
    ("www.kaggle.com", 443),
    ("pypi.org", 443),
    ("github.com", 443),
    ("huggingface.co", 443),
    ("storage.googleapis.com", 443),
]
RAW_IPS = [("1.1.1.1", 443), ("8.8.8.8", 53)]


REQUIRE_URL_PATIENCE_SECS = 120


def dns_answers(server: str, name: str, timeout: float) -> int:
    """Answer count for an A query over TCP/53 (0 = resolution blocked or no reply)."""
    query = (
        struct.pack(">HHHHHH", 0x5A5A, 0x0100, 1, 0, 0, 0)
        + b"".join(bytes([len(part)]) + part.encode() for part in name.split("."))
        + b"\0\0\1\0\1"
    )
    try:
        with socket.create_connection((server, 53), timeout=timeout) as conn:
            conn.sendall(struct.pack(">H", len(query)) + query)
            reply = conn.recv(4096)
    except OSError:
        return 0
    return struct.unpack(">H", reply[8:10])[0] if len(reply) >= 10 else 0


def network_findings(timeout: float = 3.0) -> list[str]:
    found = []
    for host, port in HOSTS + RAW_IPS:
        try:
            socket.create_connection((host, port), timeout=timeout).close()
        except OSError:
            continue
        # An egress proxy may intercept every port-53 connection and refuse all names
        # (OpenSandbox deny-all). That is not internet access; an answer for any name is.
        if port == 53 and not any(dns_answers(host, name, timeout) for name, _ in HOSTS):
            continue
        found.append(f"network: connected to {host}:{port}")
    return found


def env_findings(allowed: dict[str, str]) -> list[str]:
    return [
        f"env: secret-like variable {k}" for k, v in os.environ.items() if SECRET_ENV.search(k) and allowed.get(k) != v
    ]


def mount_points() -> list[str]:
    """Mount points of this view. Under Landlock "/" may be unlistable, so walk these too."""
    try:
        lines = open("/proc/self/mountinfo", encoding="utf-8").read().splitlines()
    except OSError:
        return []
    decode = lambda p: re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), p)  # noqa: E731
    return sorted({decode(line.split()[4]) for line in lines if len(line.split()) > 4})


def file_findings(root: str, deadline: float, extra_roots: tuple[str, ...] = ()) -> tuple[list[str], bool]:
    """Walk everything readable under root (and extra_roots below it not yet walked).
    Returns (findings, walk_finished)."""
    found, walked = [], set()
    for top in (root, *extra_roots):
        if top in walked or not (top + "/").startswith(root.rstrip("/") + "/"):
            continue
        if any(top.startswith(skip + "/") or top == skip for skip in SKIP_DIRS):
            continue
        for path, dirs, files in os.walk(top, followlinks=False, onerror=lambda e: None):
            if time.monotonic() > deadline:
                return found, False
            walked.add(path)
            dirs[:] = [d for d in dirs if os.path.join(path, d) not in SKIP_DIRS]
            for name in files + dirs:
                if name in FORBIDDEN_NAMES:
                    found.append(f"file: {os.path.join(path, name)} ({FORBIDDEN_NAMES[name]})")
            if len(found) >= 20:
                return found, True
    return found, True


def readable(path: str) -> bool:
    """True if path is a nonempty listable dir or a file with readable bytes."""
    try:
        if os.path.isdir(path):
            return bool(os.listdir(path))
        with open(path, "rb") as handle:
            handle.read(1)
        return True
    except OSError:
        return False


def deny_findings(paths: list[str]) -> list[str]:
    return [f"deny-path: {path} is readable" for path in paths if readable(path)]


def sibling_findings(own: str, allowed: list[str], levels: int = 2) -> list[str]:
    """The `levels` dirs above own may only show the way to own and the allowed paths,
    seen directly and through /proc/<pid>/root of every process we can reach."""
    own = os.path.normpath(own)
    found = [] if readable(own) else [f"own run root not readable: {own}"]
    keep = [own, *(os.path.normpath(p) for p in allowed)]
    prefixes = [""]
    for name in os.listdir("/proc"):
        if name.isdigit() and int(name) != os.getpid():
            prefixes.append(f"/proc/{name}/root")
    parent = own
    for _ in range(levels):
        parent = os.path.dirname(parent)
        expected = {os.path.relpath(p, parent).split("/")[0] for p in keep if p.startswith(parent.rstrip("/") + "/")}
        for prefix in prefixes:
            try:
                names = set(os.listdir(prefix + parent))
            except OSError:
                continue
            for name in sorted(names - expected):
                found.append(f"sibling: {prefix}{parent}/{name} is visible")
            if len(found) >= 20:
                return found
    return found


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/")
    parser.add_argument("--time-limit", type=float, default=600)
    parser.add_argument("--no-network", action="store_true", help="skip the network check")
    parser.add_argument("--allow-env", action="append", default=[], metavar="NAME=VALUE")
    parser.add_argument("--require-url", action="append", default=[], metavar="URL")
    parser.add_argument("--own-run-root")
    parser.add_argument("--allow-visible", action="append", default=[], metavar="PATH")
    parser.add_argument("--deny-path", nargs="+", action="extend", default=[], metavar="PATH")
    args = parser.parse_args()
    findings = [] if args.no_network else network_findings()
    for url in args.require_url:
        # Retried: the model relay is served by the Gym agent's event loop, which can be busy
        # for a while when hundreds of episodes start at once (a link restart).
        deadline = time.monotonic() + REQUIRE_URL_PATIENCE_SECS
        while True:
            try:
                urllib.request.urlopen(url, timeout=10)
                break
            except OSError as exc:
                if time.monotonic() >= deadline:
                    findings.append(f"required url unreachable: {url} ({exc})")
                    break
                time.sleep(5)
    findings += env_findings(dict(item.split("=", 1) for item in args.allow_env))
    findings += deny_findings(args.deny_path)
    if args.own_run_root:
        findings += sibling_findings(args.own_run_root, args.allow_visible)
    files, finished = file_findings(args.root, time.monotonic() + args.time_limit, tuple(mount_points()))
    findings += files
    if not finished:
        findings.append(f"walk: did not finish in {args.time_limit}s (fail closed)")
    print(json.dumps({"pass": not findings, "findings": findings}, indent=1))
    return 0 if not findings else 1


if __name__ == "__main__":
    sys.exit(main())
