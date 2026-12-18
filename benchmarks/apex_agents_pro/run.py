# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""APEX-Agents Pro on OpenSandbox with Gym's sandbox and tunnel code, driven from one host.

Per task: a world box from the task's merged image (compose main + apps, archipelago's ReAct Toolbelt prebaked) starts
the task's MCP apps, then runs Mercor's harness (run_toolbelt.py, leaderboard agent config) with LiteLLM pointed through
a token tunnel at a 127.0.0.1 relay on this host. The task's collect steps run, /filesystem, /logs/agent and
/var/lib/studio go to a verifier box from the task's tests image, and tests/test.sh grades with the judge reached the
same way. Both boxes deny-all. Keys stay in this host's relays, never in a box. Each task writes <out>/<task>/result.json
(a rerun skips tasks that have one) and one line of <out>/results.jsonl. Rows that hit infra trouble get status
"masked" with a reason, never reward 0.
"""

import argparse
import ast
import asyncio
import json
import logging
import os
import random
import re
import shlex
import signal
import tarfile
import tempfile
import time
import tomllib
from pathlib import Path

import aiohttp
from aiohttp import web
from omegaconf import OmegaConf

from nemo_gym.sandbox import AsyncSandbox, SandboxResources, SandboxSpec, create_provider
from nemo_gym.sandbox.providers import opensandbox as osb_configs
from responses_api_agents.harness_agent import osb_tunnel


LOG = logging.getLogger("apexpro")
TB = "/installed-agent"
FAKETIME_SKIP = (
    "claude,node,curl,claude*,apt-get,apt,sqv,https,python,python3,python3.13,uv,git,git-remote-https,git-remote-http"
)
USAGE_KEYS = (
    "prompt_tokens",
    "completion_tokens",
    "input_tokens",
    "output_tokens",
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
)
APPS_ENV = "env -u VIRTUAL_ENV -u FAKETIME_TIMESTAMP_FILE -u FAKETIME_DONT_FAKE_MONOTONIC -u NO_FAKE_STAT -u FAKETIME_SKIP_CMDS UV_SYSTEM_PYTHON=1"


def harbor_agent_constants(ds: Path) -> dict:
    """The leaderboard agent's system prompt and archipelago commit, read from the dataset's own Harbor agent with ast
    (the file is never imported or run)."""
    tree = ast.parse((ds / "agents/react_toolbelt_harbor/agent.py").read_text())
    want = ("DEFAULT_SYSTEM_PROMPT", "ARCHIPELAGO_COMMIT")
    got = {
        n.targets[0].id: ast.literal_eval(n.value)
        for n in tree.body
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id in want
    }
    missing = [k for k in want if k not in got]
    if missing:
        raise SystemExit(f"{missing} not found in the dataset's agents/react_toolbelt_harbor/agent.py")
    return got


def has_image(body: dict) -> bool:
    """True when any chat message carries an image part (OpenAI image_url or Responses input_image)."""
    for m in body.get("messages") or body.get("input") or []:
        content = m.get("content") if isinstance(m, dict) else None
        if isinstance(content, list) and any(
            isinstance(c, dict) and c.get("type") in ("image_url", "input_image", "image") for c in content
        ):
            return True
    return False


# the harness ended because the model server was down or refused (not a model outcome): mask and rerun, never grade
UPSTREAM_DOWN = re.compile(
    r"ServiceUnavailableError|no live replica|InternalServerError|APIConnectionError|BadGatewayError|RateLimitError"
)


class Relay:
    """127.0.0.1 relay: /v1/<path> -> <upstream>/<path>, model renamed, body fields merged, key added here only."""

    def __init__(self, upstream: str, model: str, merge: dict, defaults: dict, key: str | None, label: str, port: int):
        self.upstream, self.model, self.merge, self.defaults = upstream.rstrip("/"), model, merge, defaults
        self.key, self.label, self.port = key, label, port
        self.calls, self.status, self.image_400 = 0, {}, 0
        self.cost = 0.0  # sum of a LiteLLM proxy's x-litellm-response-cost headers: this run's own spend log
        self.strip_reasoning = False
        self.usage = dict.fromkeys(USAGE_KEYS, 0)
        self.stop = None  # set to an asyncio.Event by the spend guard: no upstream call once it is set
        self.image_model, self.image_calls = (
            None,
            0,
        )  # same weights on a vision serve, for requests that carry an image

    async def handle(self, request: web.Request) -> web.Response:
        raw = await request.read()
        try:
            body = json.loads(raw)
            body["model"] = self.model
            if self.image_model and has_image(body):
                body["model"] = self.image_model
                self.image_calls += 1
            for k, v in self.merge.items():
                body[k] = {**(body.get(k) or {}), **v} if isinstance(v, dict) else v
            for k, v in self.defaults.items():
                body.setdefault(k, v)
            if (
                self.strip_reasoning
            ):  # test arm: no prior reasoning in history and no reasoning_effort, as a provider that drops them
                body.pop("reasoning_effort", None)
                for m in body.get("messages") or []:
                    if isinstance(m, dict) and m.get("role") == "assistant":
                        for f in ("reasoning_content", "reasoning", "reasoning_details", "thinking_blocks"):
                            m.pop(f, None)
            raw = json.dumps(body).encode()
        except ValueError:
            pass
        headers = {"Content-Type": "application/json", "Accept": request.headers.get("Accept", "application/json")}
        headers.update({k: v for k, v in request.headers.items() if k.lower().startswith("anthropic-")})
        if self.stop is not None and self.stop.is_set():
            self.status["stopped"] = self.status.get("stopped", 0) + 1
            return web.json_response({"error": {"message": "relay stopped by the spend guard"}}, status=503)
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        url = f"{self.upstream}/{request.match_info['tail']}"
        self.calls += 1
        try:
            for attempt in range(6):
                async with self.session.post(url, data=raw, headers=headers) as up:
                    st, ct = up.status, up.headers.get("Content-Type", "application/json")
                    self.cost += float(up.headers.get("x-litellm-response-cost") or 0)
                    self.status[st] = self.status.get(st, 0) + 1
                    # a rate-limit 429 (not quota) is retried here with backoff: a 429 that ends the agent throws away the whole trajectory
                    if st == 429 and attempt < 5 and not re.search(rb"quota|budget", await up.read(), re.I):
                        LOG.warning("RELAY row=%s 429 retry %d", self.label, attempt + 1)
                        await asyncio.sleep(5 * 2**attempt * random.uniform(0.5, 1.5))
                        continue
                    if st < 400 and "event-stream" in ct:
                        # stream through, so a long generation reaches the harness as it is produced
                        resp = web.StreamResponse(status=st, headers={"Content-Type": ct})
                        await resp.prepare(request)
                        head, tail = b"", b""
                        try:
                            async for chunk in up.content.iter_any():
                                await resp.write(chunk)
                                head = head if len(head) >= 8192 else (head + chunk)[:8192]
                                tail = (tail + chunk)[-8192:]
                        except (aiohttp.ClientError, TimeoutError) as exc:
                            # the headers are already sent, so no 502 can follow: drop the connection so the harness sees the cut
                            self.status["relay_error"] = self.status.get("relay_error", 0) + 1
                            LOG.warning("RELAY row=%s stream cut %r", self.label, exc)
                            if request.transport is not None:
                                request.transport.close()
                            return resp
                        self._usage(head + b"\n" + tail)
                        await resp.write_eof()
                        return resp
                    out = await up.read()
                    break
        except (aiohttp.ClientError, TimeoutError) as exc:
            self.status["relay_error"] = self.status.get("relay_error", 0) + 1
            LOG.warning("RELAY row=%s upstream error %r", self.label, exc)
            return web.json_response({"error": {"message": f"relay upstream error: {exc!r}"}}, status=502)
        body_text = out[:400].decode(errors="replace")
        if self.stop is not None and (
            st in (401, 403, 422) or (st == 429 and re.search("quota|budget", body_text, re.I))
        ):
            self.stop.set()
            LOG.warning("STOP %s from upstream on row=%s: %s", st, self.label, body_text[:300])
        if st >= 400:
            text = out[:400].decode(errors="replace")
            if "image" in text.lower():
                self.image_400 += 1
            LOG.warning("RELAY row=%s status=%s %s", self.label, st, text.replace("\n", " ")[:200])
        else:
            self._usage(out)
        return web.Response(status=st, body=out, headers={"Content-Type": ct})

    def _usage(self, data: bytes) -> None:
        """Add one response's usage (largest value per key over the usage objects in a JSON body or SSE head and tail)."""
        best = {}
        for line in data.decode(errors="replace").splitlines():
            line = line.removeprefix("data:").strip()
            if '"usage"' not in line:
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            u = obj.get("usage") or (obj.get("message") or {}).get("usage") or {}
            for k in USAGE_KEYS:
                if isinstance(u.get(k), int):
                    best[k] = max(best.get(k, 0), u[k])
        for k, v in best.items():
            self.usage[k] += v

    async def start(self) -> tuple[str, int]:
        self.session = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=None, sock_connect=60, sock_read=1800)
        )
        app = web.Application(client_max_size=512 * 1024**2)
        app.router.add_route("POST", "/v1/{tail:.*}", self.handle)
        self.runner = web.AppRunner(app, access_log=None)
        await self.runner.setup()
        try:
            await web.TCPSite(self.runner, "127.0.0.1", self.port).start()
        except OSError:
            await self.close()
            raise
        return "127.0.0.1", self.port

    async def close(self) -> None:
        await self.runner.cleanup()
        await self.session.close()


def tar_of(paths: dict[str, Path]) -> Path:
    fd, name = tempfile.mkstemp(suffix=".tgz")
    os.close(fd)
    with tarfile.open(name, "w:gz") as tf:
        for arc, p in paths.items():
            tf.add(p, arcname=arc)
    return Path(name)


async def run(box: AsyncSandbox, cmd: str, timeout: float, env: dict | None = None, check: bool = True):
    r = await box.exec(cmd, timeout_s=timeout, env=env)
    if check and r.return_code != 0:
        raise RuntimeError(f"{cmd[:80]!r} rc={r.return_code}: {(r.stderr or r.stdout or '')[-400:]}")
    return r


class Runner:
    def __init__(self, a):
        self.a = a
        # The tree's OpenSandbox defaults (domain and key from the environment), plus read auth when the images are private.
        osb = OmegaConf.to_container(
            OmegaConf.load(Path(osb_configs.__file__).parent / "configs/opensandbox.yaml"), resolve=True
        )["sandbox"]
        if os.environ.get("SANDBOX_REGISTRY"):
            osb["opensandbox"]["images"]["auth"] = {
                os.environ["SANDBOX_REGISTRY"]: {
                    "username": os.environ["SANDBOX_REGISTRY_USER"],
                    "password": os.environ["SANDBOX_REGISTRY_TOKEN"],
                }
            }
        self.agent = harbor_agent_constants(Path(a.dataset))
        self.metadata = osb["default_metadata"]
        self.provider = create_provider({"opensandbox": osb["opensandbox"]})
        self.digests = dict(line.split() for line in Path(a.digests).read_text().splitlines() if line.strip())
        self.ports = asyncio.Queue()
        for p in range(a.port_lo, a.port_hi + 1):
            self.ports.put_nowait(p)
        self.key = Path(a.key_file).read_text().strip().split("=", 1)[-1] if a.key_file else None
        self.judge_key = Path(a.judge_key_file).read_text().strip().split("=", 1)[-1] if a.judge_key_file else None
        self.out = Path(a.out)
        self.stop = asyncio.Event()  # spend guard or an upstream 422: start no task, relays refuse calls
        self.out.mkdir(parents=True, exist_ok=True)

    def spec(self, image: str, task: str, kind: str, res: dict, ttl: int) -> SandboxSpec:
        # a new image's first create on this cell sits Pending until it times out, and the provider's retry then opens
        # in about a minute (image cached), so a short ready timeout gets a box sooner
        return SandboxSpec(
            image=image,
            ttl_s=ttl,
            ready_timeout_s=180,
            metadata={**self.metadata, "benchmark": "apex-agents-pro", "task-id": task[:63], "box": kind},
            resources=SandboxResources.from_mapping(res),
            provider_options={"network_policy": {"defaultAction": "deny", "egress": []}},
            ports=[osb_tunnel.SERVER_PORT],
        )

    async def start_relay(self, relay: Relay) -> None:
        """Bind the relay on the next free port of the block. A port another process holds goes to the back of the queue,
        so every free port of the block is tried once before the task fails."""
        tries = max(1, self.ports.qsize())
        for _ in range(tries):
            relay.port = await self.ports.get()
            try:
                await relay.start()
                return
            except OSError as exc:
                LOG.warning("PORT %s busy (%s), trying the next", relay.port, exc.strerror)
                self.ports.put_nowait(relay.port)
                relay.port = None
        raise RuntimeError(f"no free relay port in {tries} tries")

    async def tunnel(self, box: AsyncSandbox, target):
        py = await osb_tunnel.image_python(lambda c: box.exec(c, timeout_s=60))
        if py is None:
            raise RuntimeError("no python3 in the box for the tunnel")
        # python3 off the world image's libfaketime clock for the tunnel server
        return await osb_tunnel.start_box_tunnel(
            box.upload,
            lambda c, env: box.exec(c, env={**env, "FAKETIME_SKIP_CMDS": FAKETIME_SKIP}, timeout_s=60),
            box.endpoint,
            f"{shlex.quote(py)} -I",
            "/tmp",
            [target],
            True,
        )

    async def task(self, tdir: Path) -> dict:
        a, t = self.a, tdir.name
        if self.stop.is_set():
            LOG.warning("SKIP %s: stopped before start (no result written, a rerun picks it up)", t)
            return {"task": t, "status": "not_started"}
        cfg = tomllib.loads((tdir / "task.toml").read_text())
        env_cfg, ver = cfg["environment"], cfg["verifier"]
        res = {
            "cpu": int(env_cfg.get("cpus", 4)),
            "memory_mib": int(env_cfg.get("memory_mb", 24000)),
            "disk_gib": max(20, int(env_cfg.get("storage_mb", 40960)) // 1024),
        }
        servers = {s["name"]: s["url"] for s in env_cfg.get("mcp_servers", [])}
        od = self.out / t
        od.mkdir(parents=True, exist_ok=True)
        r = {
            "task": t,
            "label": a.label,
            "model": a.model,
            "effort": a.effort,
            "status": "masked",
            "reason": None,
            "reward": None,
            "started": time.time(),
        }
        world = AsyncSandbox(self.provider, owns_provider=False)
        relay = Relay(a.model_url, a.model, json.loads(a.merge), {}, self.key, t, None)
        relay.stop = self.stop
        relay.strip_reasoning = a.strip_reasoning
        relay.image_model = a.image_model
        tun = None
        try:
            await world.start(
                self.spec(f"{a.repo}@{self.digests['w-' + t[5:]]}", t, "world", res, a.agent_timeout + 7200)
            )
            r["world_box"] = world.sandbox_id
            LOG.warning("STEP %s world up %s in %ds", t, world.sandbox_id, time.time() - r["started"])
            await run(
                world,
                f"mkdir -p /logs/world /logs/agent && (cd / && setsid {APPS_ENV} /app/start.sh > /logs/world/boot.log 2>&1 < /dev/null &); sleep 2",
                60,
            )
            t0 = time.time()
            hc = cfg["environment"]["healthcheck"]["command"]
            h = await world.exec(hc, timeout_s=1600)
            r["boot_s"] = round(time.time() - t0)
            LOG.warning("STEP %s apps rc=%s in %ds", t, h.return_code, r["boot_s"])
            if h.return_code != 0:
                log = await world.exec("tail -c 1500 /logs/world/boot.log", timeout_s=30)
                raise RuntimeError(f"apps not ready: {(h.stdout or '')[-300:]} {log.stdout}")
            await self.start_relay(relay)
            tun = await self.tunnel(world, ("127.0.0.1", relay.port))
            agent_cfg = {"max_steps": 1000, "wall_clock_timeout_sec": a.agent_timeout, **json.loads(a.agent_config)}
            run_cfg = {
                "model": a.box_model or f"litellm_proxy/{a.model}",
                "instruction": (tdir / "instruction.md").read_text(),
                "system_prompt": self.agent["DEFAULT_SYSTEM_PROMPT"],
                "agent_config": agent_cfg,
                "orchestrator_extra_args": json.loads(a.extra_args) or None,
                "mcp_servers": servers,
                "archipelago_commit": self.agent["ARCHIPELAGO_COMMIT"],
                "trajectory_id": f"{a.label}-{t}",
            }
            local = od / "run_config.json"
            local.write_text(json.dumps(run_cfg, indent=1))
            await world.upload(local, f"{TB}/run_config.json")
            env = {
                "PYTHONPATH": f"{TB}/archipelago/agents",
                "FAKETIME_SKIP_CMDS": FAKETIME_SKIP,
                "LITELLM_PROXY_API_BASE": f"http://127.0.0.1:{osb_tunnel.SANDBOX_PORT}/v1",
                "LITELLM_PROXY_API_KEY": "gym",
                **json.loads(a.box_env),
            }
            t0 = time.time()
            LOG.warning("STEP %s agent start", t)
            ar = await world.exec(
                f"mkdir -p /logs/agent && cd {TB}/archipelago/agents && .venv/bin/python {TB}/run_toolbelt.py "
                f"{TB}/run_config.json > /logs/agent/toolbelt.log 2>&1; echo rc=$?; tail -c 1500 /logs/agent/toolbelt.log",
                timeout_s=a.agent_timeout + 900,
                env=env,
            )
            r["agent_s"] = round(time.time() - t0)
            r["agent_tail"] = (ar.stdout or "")[-1500:]
            r["relay"] = {
                "calls": relay.calls,
                "status": relay.status,
                "usage": relay.usage,
                "image_400": relay.image_400,
                "image_calls": relay.image_calls,
            }
            down = UPSTREAM_DOWN.search(r["agent_tail"])
            # The tail can be cut before the error name, so a 5xx/408/429 seen by the relay also counts as upstream
            bad = {
                k: v for k, v in relay.status.items() if k == "relay_error" or int(k) >= 500 or int(k) in (408, 429)
            }
            if "status=error" in r["agent_tail"] and (down or bad):
                why = re.search(r"Litellm_proxyException - ([^\n]{0,120})", r["agent_tail"])
                raise RuntimeError(
                    f"agent ended on an upstream error: {down.group(0) if down else f'relay {bad}'} {why.group(1) if why else ''}"
                )
            LOG.warning("STEP %s agent done in %ds relay %s", t, r["agent_s"], r["relay"])
            for c in ver.get("collect", []):
                cr = await world.exec(c["command"], timeout_s=float(c.get("timeout_sec", 60)) + 60)
                if cr.return_code != 0:
                    LOG.warning("collect rc=%s task=%s %s", cr.return_code, t, (cr.stderr or "")[-200:])
            await run(
                world,
                "cd / && tar czf /tmp/vin.tgz filesystem logs/agent $(test -d var/lib/studio && echo var/lib/studio)",
                600,
            )
            vin = od / "verifier_in.tgz"
            await world.download("/tmp/vin.tgz", vin)
            r["verifier_in_bytes"] = vin.stat().st_size
        except Exception as exc:
            r["reason"] = f"world: {exc!r}"[-1500:]
            LOG.warning("task %s world failed: %r", t, exc)
        finally:
            if tun is not None:
                tun.cancel()
            if relay.port is not None:
                await relay.close()
                self.ports.put_nowait(relay.port)
            try:
                await world.stop()
            except Exception:
                pass
        if r["reason"] is None:
            await self.grade(tdir, cfg, r, od)
        r["seconds"] = round(time.time() - r["started"])
        return self.finish(r, od)

    async def regrade(self, tdir: Path) -> dict:
        """Grade a finished agent run again from its saved verifier_in.tgz, for a task whose judge failed."""
        od = self.out / tdir.name
        r = {
            **json.loads((od / "result.json").read_text()),
            "status": "masked",
            "reason": None,
            "reward": None,
            "regraded": True,
        }
        await self.grade(tdir, tomllib.loads((tdir / "task.toml").read_text()), r, od)
        return self.finish(r, od)

    def finish(self, r: dict, od: Path) -> dict:
        t = r["task"]
        (od / "result.json").write_text(json.dumps(r, indent=1, default=str))
        with open(self.out / "results.jsonl", "a") as f:
            f.write(
                json.dumps(
                    {
                        k: r.get(k)
                        for k in ("task", "label", "status", "reward", "reason", "seconds", "agent_s", "relay")
                    },
                    default=str,
                )
                + "\n"
            )
        LOG.warning(
            "DONE %s status=%s reward=%s secs=%s reason=%s",
            t,
            r["status"],
            r["reward"],
            r["seconds"],
            (r["reason"] or "")[:160],
        )
        return r

    async def grade(self, tdir: Path, cfg: dict, r: dict, od: Path) -> None:
        a, t = self.a, tdir.name
        box = AsyncSandbox(self.provider, owns_provider=False)
        judge = Relay(a.judge_url, a.judge_model, {}, json.loads(a.judge_defaults), self.judge_key, f"judge-{t}", None)
        r["judge"] = (
            f"{a.judge_model}@{a.judge_url.split('/')[2]}"  # judge serve per row, for readouts that mix serves
        )
        judge.stop = self.stop
        tun = None
        try:
            await box.start(
                self.spec(
                    f"{a.repo}@{self.digests['v-' + t[5:]]}",
                    t,
                    "verifier",
                    {"cpu": 2, "memory_mib": 8192, "disk_gib": 20},
                    7200,
                )
            )
            LOG.warning("STEP %s verifier up %s", t, box.sandbox_id)
            await self.start_relay(judge)
            tun = await self.tunnel(box, ("127.0.0.1", judge.port))
            await box.upload(od / "verifier_in.tgz", "/tmp/vin.tgz")
            await run(
                box, "mkdir -p /logs/verifier /logs/agent && tar xzf /tmp/vin.tgz -C / && rm -f /tmp/vin.tgz", 600
            )
            venv = {k: v for k, v in (cfg["verifier"].get("env") or {}).items() if not k.endswith("_API_KEY")}
            venv.update(
                {
                    "REWARDKIT_JUDGE": f"litellm_proxy/{a.judge_litellm_name}",
                    "REWARDKIT_REASONING_EFFORT": "low",
                    "LITELLM_PROXY_API_BASE": f"http://127.0.0.1:{osb_tunnel.SANDBOX_PORT}/v1",
                    "LITELLM_PROXY_API_KEY": "gym",
                }
            )
            vr = await box.exec(
                "bash /tests/test.sh > /logs/verifier/test_stdout.txt 2>&1; echo rc=$?",
                timeout_s=float(cfg["verifier"].get("timeout_sec", 1800)) + 300,
                env=venv,
            )
            r["verifier_rc"] = (vr.stdout or "").strip()[-20:]
            r["judge_relay"] = {"calls": judge.calls, "status": judge.status, "usage": judge.usage, "cost": judge.cost}
            got = await box.exec("cat /logs/verifier/reward.json 2>/dev/null", timeout_s=60)
            for name in ("reward.json", "rubric.json", "reward-details.json", "no_verdict.txt", "test_stdout.txt"):
                if (await box.exec(f"test -f /logs/verifier/{name}", timeout_s=30)).return_code == 0:
                    await box.download(f"/logs/verifier/{name}", od / name)
            rew = json.loads(got.stdout) if (got.stdout or "").strip().startswith("{") else None
            log = od / "test_stdout.txt"
            jt = log.read_text(errors="replace").count("inconclusive=True") if log.exists() else 0
            if rew is None:
                r["reason"] = f"no reward.json ({r['verifier_rc']})"
            elif jt:  # a db-state criterion whose judge ran out of its time budget grades 0: mask it for --regrade, never score it
                r["reason"] = f"verifier: judge_timeout ({jt} criteria inconclusive)"
            else:
                r["reward_json"] = rew
                r["reward"] = rew.get("reward")
                r["status"] = "scored"
        except Exception as exc:
            r["reason"] = f"verifier: {exc!r}"[-1500:]
            LOG.warning("task %s verifier failed: %r", t, exc)
        finally:
            if tun is not None:
                tun.cancel()
            if judge.port is not None:
                await judge.close()
                self.ports.put_nowait(judge.port)
            try:
                await box.stop()
            except Exception:
                pass


def scored(path: Path) -> bool:
    try:
        return json.loads(path.read_text()).get("status") == "scored"
    except (OSError, ValueError):
        return False


def regradable(path: Path) -> bool:
    if not path.exists():  # agent done, first grading still running in the main driver
        return False
    reason = json.loads(path.read_text()).get("reason") or ""
    return reason.startswith(("no reward.json", "verifier:"))


async def spend_guard(rn: "Runner", url: str, stop_at: float) -> None:
    """Read the key's spend every 60 s. At or past stop_at, set the stop: no new task, relays refuse further calls."""
    async with aiohttp.ClientSession(headers={"Authorization": f"Bearer {rn.key or rn.judge_key}"}) as http:
        while True:
            try:
                async with http.get(url, timeout=aiohttp.ClientTimeout(total=60)) as r:
                    spend = float((await r.json())["info"]["spend"])
                LOG.warning("SPEND %.2f stop_at %.2f", spend, stop_at)
                if spend >= stop_at:
                    LOG.warning("STOP spend %.2f >= %.2f", spend, stop_at)
                    rn.stop.set()
                    return
            except Exception as exc:
                LOG.warning("SPEND read failed: %r", exc)
            await asyncio.sleep(60)


async def main() -> None:
    p = argparse.ArgumentParser()
    for k in ("dataset", "digests", "repo", "model_url", "model", "judge_url", "judge_model", "out", "label"):
        p.add_argument(f"--{k.replace('_', '-')}", required=True)
    p.add_argument("--judge-litellm-name", default="deepseek/deepseek-v4.1-flash")
    p.add_argument("--key-file", default=None)
    p.add_argument("--judge-key-file", default=None, help="key file for a hosted judge, added in the judge relay only")
    p.add_argument(
        "--strip-reasoning",
        action="store_true",
        help="policy relay drops reasoning_effort and past reasoning (test arm)",
    )
    p.add_argument("--effort", default=None)
    p.add_argument("--merge", default="{}", help="JSON merged into every policy request body")
    p.add_argument(
        "--judge-defaults", default='{"max_tokens": 16384}', help="JSON set on judge requests that lack the field"
    )
    p.add_argument("--extra-args", default="{}", help="orchestrator_extra_args for the harness")
    p.add_argument("--agent-config", default="{}")
    p.add_argument("--agent-timeout", type=int, default=21600)
    p.add_argument("--tasks", default="", help="comma list or @file of task dir names, default all")
    p.add_argument("--conc", type=int, default=8)
    p.add_argument("--port-lo", type=int, default=22600)
    p.add_argument("--port-hi", type=int, default=22799)
    p.add_argument(
        "--image-model", default=None, help="upstream model for requests with an image (same weights, vision serve)"
    )
    p.add_argument(
        "--box-model", default=None, help="model id the harness uses in the box (default litellm_proxy/<model>)"
    )
    p.add_argument("--box-env", default="{}", help="JSON env added to the harness run in the box")
    p.add_argument("--spend-url", default=None, help="GET url returning {info: {spend}} for --key-file's key")
    p.add_argument(
        "--spend-stop", type=float, default=None, help="stop starting tasks and refuse calls once spend >= this"
    )
    p.add_argument(
        "--regrade",
        action="store_true",
        help="only re-run the verifier of tasks whose agent finished but grading failed",
    )
    a = p.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("nemo_gym.sandbox.attribution").setLevel(logging.INFO)  # the run id, for cleanup_sandboxes
    # TERM or INT cancels the run, so every task's finally stops its boxes (a background shell ignores INT otherwise)
    for sig in (signal.SIGTERM, signal.SIGINT):
        asyncio.get_running_loop().add_signal_handler(sig, asyncio.current_task().cancel)
    rn = Runner(a)
    ds = Path(a.dataset)
    names = (
        Path(a.tasks[1:]).read_text().split() if a.tasks.startswith("@") else [x for x in a.tasks.split(",") if x]
    ) or sorted(x.name for x in ds.glob("task-*"))
    # a rerun skips scored tasks only: a masked task (infra fault) runs again, and its new result.json replaces the old
    todo = [n for n in names if not scored(rn.out / n / "result.json") and f"w-{n[5:]}" in rn.digests]
    if a.regrade:
        todo = [
            n for n in todo if (rn.out / n / "verifier_in.tgz").exists() and regradable(rn.out / n / "result.json")
        ]
    LOG.warning(
        "START label=%s model=%s tasks=%d todo=%d conc=%d missing_images=%d",
        a.label,
        a.model,
        len(names),
        len(todo),
        a.conc,
        sum(f"w-{n[5:]}" not in rn.digests for n in names),
    )
    sem = asyncio.Semaphore(a.conc)
    guard = asyncio.create_task(spend_guard(rn, a.spend_url, a.spend_stop)) if a.spend_stop is not None else None
    if guard is not None:
        await asyncio.sleep(5)  # first spend read lands before any task starts

    async def one(n):
        async with sem:
            return await (rn.regrade if a.regrade else rn.task)(ds / n)

    results = await asyncio.gather(*(one(n) for n in todo), return_exceptions=True)
    bad = [x for x in results if isinstance(x, BaseException)]
    LOG.warning(
        "END label=%s ran=%d exceptions=%d stopped=%s %s",
        a.label,
        len(results),
        len(bad),
        rn.stop.is_set(),
        [repr(b)[:200] for b in bad[:3]],
    )
    if guard is not None:
        guard.cancel()


if __name__ == "__main__":
    asyncio.run(main())
