# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``k3s_box``: a task's Helm chart on single-node rootless k3s inside one box of another provider.

The ``inner`` provider starts one box from ``box_image`` with deny-all egress and at least ``min_disk_gib``. The kit
(``kit/``) runs k3s in the box's own user, mount, network and cgroup namespaces (no privileged flag, no added
capabilities, no host mounts) and serves the task's images from a per-task bundle on its loopback, so the box needs no
egress. ``helm install`` starts the chart, then every exec goes to the chart's main pod through ``kubectl exec`` and
every file transfer through the main container's ``/proc/<pid>/root`` as the box's root. Closing the handle closes the
box, and the cluster with it.

The environment server passes a Helm task's settings as ``provider_options["helm"]``. Any other spec is refused.

``model_route`` (``host:port``, as this process reaches it) gives the main pod one route out, to a model server at
``MODEL_URL``: the host relays the box's connections to it over a WebSocket into the box (``tunnel.py``), the kit's
relay carries them from the cluster to the box, and a NetworkPolicy lets the main pod reach that port. The box keeps
deny-all egress. Charts are expected to restrict their pods' egress already, since the policy only adds an allowance.
"""

import asyncio
import json
import logging
import re
import secrets
import shlex
import tarfile
import tempfile
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from nemo_gym.config.global_config import maybe_get_global_config_dict
from nemo_gym.sandbox.config import resolve_provider_config
from nemo_gym.sandbox.providers.base import (
    SandboxCreateError,
    SandboxExecResult,
    SandboxHandle,
    SandboxSpec,
    SandboxStatus,
    SupportsSandboxBackgroundServices,
    SupportsSandboxEndpoint,
)
from nemo_gym.sandbox.providers.k3s_box.tunnel import BOX_PORT, run_tunnel, ws_url
from nemo_gym.sandbox.providers.registry import create_provider


LOGGER = logging.getLogger(__name__)

KIT_DIR = Path(__file__).parent / "kit"
KIT_SCRIPTS = (
    "up.sh",
    "inner.sh",
    "enter.sh",
    "netsetup.py",
    "bindmounts.py",
    "registry.py",
    "relay.py",
    "tunnel_server.py",
)
# The binaries up.sh installs, by the names `kit_files_dir` holds them under, in up.sh's argument order.
KIT_FILES = ("k3s.bin", "k3s-airgap-images-amd64.tar.zst", "pyroute2_lib.tgz", "helm.bin")
CNI_FILE = "cni-plugins.tgz"
BOX = "/tmp/sre"  # the kit's scripts use this path
KUBE = f"{BOX}/kit/enter.sh env KUBECONFIG=/etc/rancher/k3s/k3s.yaml"
DENY_ALL = {"defaultAction": "deny", "egress": []}
MODEL_PORT = 18003
MODEL_URL = f"http://model.k3s-box.svc.cluster.local:{MODEL_PORT}"
NODE_IP = "10.99.0.2"  # the k3s node's address (kit/netsetup.py)
_MODEL_SOCK = f"{BOX}/model.sock"
# kubectl prints this line and exits with the code when the command in the pod exits non-zero (the inner provider may
# add its own "<Name>Error: <code>" line). A non-zero exit without it is kubectl's own failure (connection, pod gone),
# so the command may not have run.
_REMOTE_EXIT = re.compile(r"\n?command terminated with exit code (\d+)\s*(?:\w+Error: \1\s*)?$")
_TRANSIENT_INSTALL = ("connection refused", "could not get apiserver", "was refused", "i/o timeout")
_DIAGNOSTICS = (
    "export KUBECONFIG=/etc/rancher/k3s/k3s.yaml; kubectl get pods -A -o wide; "
    "kubectl get events -A --sort-by=.lastTimestamp | tail -40; tail -20 /var/log/k3s.log"
)
# Files move as the box's root through /proc/<pid>/root of the main container, not by a process in the pod: charts may
# drop CAP_DAC_OVERRIDE from that container's root (so it cannot enter a folder the task's user keeps private) and may
# reap every process of the task's user once the agent is done (a freezer). Absolute symlinks on a path resolve from
# the box. A written file and new folders get the owner of the deepest folder that existed.
# Usage, in the kit's namespaces: sh -c INSPECT sh <namespace> <pod> [<container>], prints the container's CRI record
INSPECT = (
    'c=${3:-$(kubectl -n "$1" get pod "$2" -o "jsonpath={.spec.containers[0].name}")}; '
    'id=$(kubectl -n "$1" get pod "$2" -o "jsonpath={.status.containerStatuses[?(@.name==\\"$c\\")].containerID}") && '
    'k3s crictl inspect "${id#*://}"'
)
# Usage: sh -c WRITE sh <container root> <path> <mode>, the content on stdin
WRITE = (
    'f=$1$2; e=$(dirname "$f"); until [ -e "$e" ]; do e=$(dirname "$e"); done; o=$(stat -c %u:%g "$e"); '
    'mkdir -p "$(dirname "$f")" && cat > "$f" && chmod "$3" "$f" || exit; '
    'd=$f; while [ "$d" != "$e" ]; do chown "$o" "$d" || exit; d=$(dirname "$d"); done'
)


@dataclass(frozen=True)
class _Pod:
    """``SandboxHandle.raw``: the box and the main pod every call goes to."""

    box: SandboxHandle
    namespace: str
    pod: str
    container: str | None
    env: Mapping[str, str]


def _release_name(name: str) -> str:
    """Harbor's Kubernetes environments name the release ``hb-<task name>``, cut to a 50-character RFC 1123 label."""
    label = re.sub(r"[^a-z0-9-]+", "-", f"hb-{name.rsplit('/', 1)[-1]}".lower()).strip("-")
    return label[:50].strip("-")


class K3sBoxProvider:
    name = "k3s_box"

    def __init__(
        self,
        inner: str | Mapping[str, Any],
        box_image: str,
        kit_files_dir: str,
        image_bundle_dir: str,
        min_disk_gib: int = 75,
        cluster_up_timeout_s: float = 900,
        model_route: str | None = None,
    ) -> None:
        named = maybe_get_global_config_dict() if isinstance(inner, str) else None
        self._inner = create_provider(resolve_provider_config(inner, named))
        if not isinstance(self._inner, SupportsSandboxBackgroundServices):
            raise ValueError(
                f"k3s_box needs an inner provider that keeps background services, not {self._inner.name!r}"
            )
        self._box_image = box_image
        self._kit_files_dir = Path(kit_files_dir)
        self._image_bundle_dir = Path(image_bundle_dir)
        self._min_disk_gib = min_disk_gib
        self._cluster_up_timeout_s = cluster_up_timeout_s
        self._model_target = None
        if model_route:
            if not isinstance(self._inner, SupportsSandboxEndpoint):
                raise ValueError(
                    f"k3s_box model_route needs an inner provider with endpoints, not {self._inner.name!r}"
                )
            host, _, port = model_route.rpartition(":")
            self._model_target = (host, int(port))
        self._tunnels: dict[str, asyncio.Task] = {}

    # ── Lifecycle ────────────────────────────────────────────────────────
    async def create(self, spec: SandboxSpec) -> SandboxHandle:
        helm = spec.provider_options.get("helm")
        if not helm or spec.image:
            raise SandboxCreateError("k3s_box runs Helm chart tasks only (provider_options.helm and no image)")
        bundle = self._image_bundle_dir / f"{Path(helm['task_dir']).name}.tar"
        missing = [p for p in (bundle, *(self._kit_files_dir / f for f in (*KIT_FILES, CNI_FILE))) if not p.is_file()]
        if missing:
            raise SandboxCreateError(f"k3s_box: missing {', '.join(map(str, missing))}")
        if spec.provider_options.get("network_policy") not in (None, DENY_ALL):
            # The box is the network boundary and its images come from the bundle, so it never gets egress.
            LOGGER.info("k3s_box: %s gets a deny-all box, not its requested network policy", helm["task_dir"])
        box_spec = SandboxSpec(
            image=self._box_image,
            ttl_s=spec.ttl_s,
            ready_timeout_s=spec.ready_timeout_s,
            metadata=spec.metadata,
            # Rootless k3s has no overlayfs, so every image layer is copied in full.
            resources=replace(spec.resources, disk_gib=max(self._min_disk_gib, spec.resources.disk_gib or 0)),
            provider_options={"network_policy": DENY_ALL},
            ports=(BOX_PORT,) if self._model_target else (),
        )
        box = await self._inner.create(box_spec)
        try:
            await self._cluster_up(box, bundle, Path(helm["environment_dir"]))
            if self._model_target:
                await self._model_route_up(box)
            pod = await self._start_chart(box, helm)
            if self._model_target:
                await self._allow_model(box, helm)
        except BaseException as exc:
            if not isinstance(exc, asyncio.CancelledError):
                diagnostics = await self._box(box, f"{BOX}/kit/enter.sh sh -c {shlex.quote(_DIAGNOSTICS)}", 120)
                LOGGER.warning("k3s_box: %s did not start: %r\n%s", helm["task_dir"], exc, diagnostics.stdout)
            self._stop_tunnel(box.sandbox_id)
            await self._inner.close(box)
            if isinstance(exc, Exception) and not isinstance(exc, SandboxCreateError):
                raise SandboxCreateError(f"k3s_box: {exc}") from exc
            raise
        handle = _Pod(box=box, namespace=helm["namespace"], pod=pod, container=helm["main_container"], env=spec.env)
        return SandboxHandle(sandbox_id=box.sandbox_id, provider_name=self.name, raw=handle)

    async def _cluster_up(self, box: SandboxHandle, bundle: Path, environment_dir: Path) -> None:
        await self._box_ok(box, f"mkdir -p {BOX}/kit {BOX}/env", 60)
        for script in KIT_SCRIPTS:
            await self._inner.upload_file(box, KIT_DIR / script, f"{BOX}/kit/{script}")
        for name in (*KIT_FILES, CNI_FILE):
            await self._inner.upload_file(box, self._kit_files_dir / name, f"{BOX}/{name}")
        await self._inner.upload_file(box, bundle, f"{BOX}/images.tar")
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / "env.tgz"
            with tarfile.open(local, "w:gz") as tar:
                tar.add(environment_dir, arcname=".")
            await self._inner.upload_file(box, local, f"{BOX}/env.tgz")
        await self._box_ok(box, f"tar -xzf {BOX}/env.tgz -C {BOX}/env && rm {BOX}/env.tgz", 300)
        args = " ".join(f"{BOX}/{name}" for name in KIT_FILES)
        # k3s outlives this call, so it needs the exec that keeps background services.
        result = await self._inner.exec_with_background_services(
            box,
            f"sh {BOX}/kit/up.sh {args} {BOX}/images.tar {BOX}/{CNI_FILE}",
            timeout_s=self._cluster_up_timeout_s,
            user="root",
        )
        if result.error_type is not None or result.return_code != 0:
            raise SandboxCreateError(
                f"rootless k3s did not start (rc={result.return_code}, {result.error_type}): {(result.stdout or '')[-3000:]}"
            )

    async def _model_route_up(self, box: SandboxHandle) -> None:
        """Box side of the tunnel on a unix socket, the relay from the cluster to it, the host side, then the Service."""
        token = secrets.token_urlsafe(32)  # in env, never on a command line a process list shows
        for command, env in (
            (
                f"python3 -I {BOX}/kit/tunnel_server.py {_MODEL_SOCK} > {BOX}/tunnel.log",
                {"K3S_BOX_TUNNEL_TOKEN": token},
            ),
            (
                f"{BOX}/kit/enter.sh python3 -I {BOX}/kit/relay.py tcp2unix 0.0.0.0 {MODEL_PORT} {_MODEL_SOCK} > {BOX}/relay.log",
                None,
            ),
        ):
            result = await self._inner.exec_with_background_services(
                box, f"(setsid {command} 2>&1 < /dev/null &); sleep 1", env=env, timeout_s=60, user="root"
            )
            if result.error_type is not None or result.return_code != 0:
                raise SandboxCreateError(f"model route: {command!r} failed: {result.stderr or result.stdout}")
        await self._box_ok(
            box,
            f"for i in $(seq 40); do grep -q TUNNEL_UP {BOX}/tunnel.log && grep -q RELAY_UP {BOX}/relay.log && exit 0; "
            f"sleep 0.5; done; tail {BOX}/tunnel.log {BOX}/relay.log; exit 1",
            60,
        )
        endpoint = await self._inner.endpoint(box, BOX_PORT)
        connected = asyncio.Event()
        task = asyncio.create_task(
            run_tunnel(ws_url(endpoint.endpoint), dict(endpoint.headers), self._model_target, token, connected)
        )
        self._tunnels[box.sandbox_id] = task
        waiter = asyncio.ensure_future(connected.wait())
        await asyncio.wait({task, waiter}, timeout=120, return_when=asyncio.FIRST_COMPLETED)
        waiter.cancel()
        if not connected.is_set():
            raise SandboxCreateError("model route: the tunnel into the box did not connect in 120 s")
        port = {"name": "http", "port": MODEL_PORT, "protocol": "TCP"}
        await self._kubectl_apply(
            box,
            {"apiVersion": "v1", "kind": "Namespace", "metadata": {"name": "k3s-box"}},
            {
                "apiVersion": "v1",
                "kind": "Service",
                "metadata": {"name": "model", "namespace": "k3s-box"},
                "spec": {"ports": [{**port, "targetPort": MODEL_PORT}]},
            },
            {
                "apiVersion": "v1",
                "kind": "Endpoints",
                "metadata": {"name": "model", "namespace": "k3s-box"},
                "subsets": [{"addresses": [{"ip": NODE_IP}], "ports": [port]}],
            },
        )

    async def _allow_model(self, box: SandboxHandle, helm: Mapping[str, Any]) -> None:
        """Let the main pod reach the model port on the node. Policies add up, so the chart's own stay as they are."""
        selector = helm["main_selector"] or f"app.kubernetes.io/instance={_release_name(helm['task_name'])}"
        labels = dict(part.split("=", 1) for part in selector.split(","))
        await self._kubectl_apply(
            box,
            {
                "apiVersion": "networking.k8s.io/v1",
                "kind": "NetworkPolicy",
                "metadata": {"name": "k3s-box-model", "namespace": helm["namespace"]},
                "spec": {
                    "podSelector": {"matchLabels": labels},
                    "policyTypes": ["Egress"],
                    "egress": [
                        {
                            "to": [{"ipBlock": {"cidr": f"{NODE_IP}/32"}}],
                            "ports": [{"protocol": "TCP", "port": MODEL_PORT}],
                        }
                    ],
                },
            },
        )

    async def _kubectl_apply(self, box: SandboxHandle, *manifests: Mapping[str, Any]) -> None:
        items = shlex.quote(json.dumps({"apiVersion": "v1", "kind": "List", "items": list(manifests)}))
        await self._box_ok(box, f"printf %s {items} | {KUBE} kubectl apply -f -", 120)

    def _stop_tunnel(self, sandbox_id: str) -> None:
        task = self._tunnels.pop(sandbox_id, None)
        if task is not None:
            task.cancel()

    async def _start_chart(self, box: SandboxHandle, helm: Mapping[str, Any]) -> str:
        namespace = shlex.quote(helm["namespace"])
        release = _release_name(helm["task_name"])
        install = [
            f"{KUBE} helm -n {namespace} install {shlex.quote(release)} {shlex.quote(f'{BOX}/env/' + helm['chart_path'])}",
            f"--create-namespace --wait --timeout {shlex.quote(helm['helm_timeout'])}",
            *(f"-f {shlex.quote(f'{BOX}/env/{name}')}" for name in helm["values_files"]),
        ]
        timeout = _duration_s(helm["helm_timeout"]) + 60
        for attempt in range(1, 5):
            result = await self._box(box, " ".join(install), timeout)
            if result.return_code == 0 and result.error_type is None:
                break
            output = f"{result.stdout or ''}{result.stderr or ''}"
            if attempt == 4 or not any(text in output.lower() for text in _TRANSIENT_INSTALL):
                raise SandboxCreateError(f"helm install failed (rc={result.return_code}): {output[-3000:]}")
            # k3s can bounce its API server early on; the failed release is removed before the next try.
            LOGGER.warning(
                "k3s_box: helm install attempt %d hit a transient error, retrying: %s", attempt, output[-500:]
            )
            await self._box(
                box,
                f"{KUBE} helm -n {namespace} uninstall {shlex.quote(release)} --ignore-not-found",
                120,
            )
            await asyncio.sleep(10)
        selector = shlex.quote(helm["main_selector"] or f"app.kubernetes.io/instance={release}")
        ready_s = int(helm["ready_timeout_sec"])
        await self._box_ok(
            box,
            f"{KUBE} kubectl -n {namespace} wait --for=condition=Ready pod -l {selector} --timeout={ready_s}s",
            ready_s + 60,
        )
        pods = (await self._box_ok(box, f"{KUBE} kubectl -n {namespace} get pod -l {selector} -o name", 60)).split()
        if len(pods) != 1:
            raise SandboxCreateError(f"main_selector {selector} must match exactly one pod, matched {pods}")
        return pods[0].removeprefix("pod/")

    async def status(self, handle: SandboxHandle) -> SandboxStatus:
        return await self._inner.status(handle.raw.box)

    async def close(self, handle: SandboxHandle) -> None:
        self._stop_tunnel(handle.sandbox_id)
        await self._inner.close(handle.raw.box)

    async def aclose(self) -> None:
        await self._inner.aclose()

    # ── Commands and files in the main pod ───────────────────────────────
    async def exec(
        self,
        handle: SandboxHandle,
        command: str,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_s: int | float | None = None,
        user: str | int | None = None,
    ) -> SandboxExecResult:
        target: _Pod = handle.raw
        script = f"cd {shlex.quote(cwd)} && {command}" if cwd else command
        argv = ["env", *(f"{k}={v}" for k, v in {**target.env, **(env or {})}.items()), "bash", "-c", script]
        if user is not None and str(user) not in ("root", "0"):
            if isinstance(user, int) or str(user).isdigit():
                raise ValueError(f"k3s_box runs commands as a named user, not uid {user}")
            argv = ["runuser", "-u", str(user), "--", *argv]
        result = await self._box(handle.raw.box, f"{self._kubectl_exec(target)} -- {shlex.join(argv)}", timeout_s)
        if result.error_type is not None or result.return_code == 0:
            return result
        stderr = result.stderr or ""
        remote = _REMOTE_EXIT.search(stderr)
        if remote is None:
            LOGGER.warning(
                "k3s_box: kubectl exec failed in %s (rc=%d): %s", target.pod, result.return_code, stderr[-500:]
            )
            return replace(result, error_type="connection")
        return replace(result, stderr=stderr[: remote.start()], return_code=int(remote.group(1)))

    async def upload_file(self, handle: SandboxHandle, source_path: Path, target_path: str) -> None:
        target: _Pod = handle.raw
        staged = f"{BOX}/stage-{uuid.uuid4().hex}"
        mode = f"{Path(source_path).stat().st_mode & 0o7777:o}"
        await self._inner.upload_file(target.box, Path(source_path), staged)
        try:
            write = shlex.join(["sh", "-c", WRITE, "sh", await self._main_root(target), target_path, mode])
            await self._box_ok(target.box, f"{write} < {staged}", 600)
        finally:
            await self._box(target.box, f"rm -f {staged}", 60)

    async def download_file(self, handle: SandboxHandle, source_path: str, target_path: Path) -> None:
        target: _Pod = handle.raw
        staged = f"{BOX}/fetch-{uuid.uuid4().hex}"
        try:
            read = shlex.join(["cat", "--", await self._main_root(target) + source_path])
            await self._box_ok(target.box, f"{read} > {staged}", 600)
            Path(target_path).parent.mkdir(parents=True, exist_ok=True)
            await self._inner.download_file(target.box, staged, Path(target_path))
        finally:
            await self._box(target.box, f"rm -f {staged}", 60)

    # ── Reattach from another process (the agent server) ─────────────────
    async def serialize_handle(self, handle: SandboxHandle, *, scope: str | None = None) -> dict[str, Any]:
        target: _Pod = handle.raw
        box = await self._inner.serialize_handle(target.box, scope=scope)
        return {
            "box": box,
            "namespace": target.namespace,
            "pod": target.pod,
            "container": target.container,
            "env": dict(target.env),
        }

    async def connect(self, descriptor: Mapping[str, Any]) -> SandboxHandle:
        box = await self._inner.connect(descriptor["box"])
        target = _Pod(box, descriptor["namespace"], descriptor["pod"], descriptor["container"], descriptor["env"])
        return SandboxHandle(sandbox_id=box.sandbox_id, provider_name=self.name, raw=target)

    async def disconnect_handle(self, handle: SandboxHandle) -> None:
        detach = getattr(self._inner, "disconnect_handle", None)
        if detach is not None:
            await detach(handle.raw.box)

    # ── Box commands ─────────────────────────────────────────────────────
    def _kubectl_exec(self, target: _Pod) -> str:
        return f"{KUBE} kubectl -n {shlex.quote(target.namespace)} exec -i {shlex.quote(target.pod)}{self._container(target)}"

    @staticmethod
    def _container(target: _Pod) -> str:
        return f" -c {shlex.quote(target.container)}" if target.container else ""

    async def _main_root(self, target: _Pod) -> str:
        """``/proc/<pid>/root`` of the main container as the box sees it, looked up for each transfer."""
        args = [target.namespace, target.pod, *([target.container] if target.container else [])]
        record = await self._box_ok(target.box, f"{KUBE} {shlex.join(['sh', '-c', INSPECT, 'sh', *args])}", 60)
        return f"/proc/{int(json.loads(record)['info']['pid'])}/root"

    async def _box(self, box: SandboxHandle, command: str, timeout_s: float | None) -> SandboxExecResult:
        return await self._inner.exec(box, command, timeout_s=timeout_s, user="root")

    async def _box_ok(self, box: SandboxHandle, command: str, timeout_s: float) -> str:
        result = await self._box(box, command, timeout_s)
        if result.error_type is not None or result.return_code != 0:
            raise RuntimeError(
                f"{command!r} failed (rc={result.return_code}, {result.error_type}): {result.stderr or result.stdout}"
            )
        return result.stdout or ""


def _duration_s(text: str) -> float:
    """Seconds in a Helm duration such as ``1800s``, ``10m`` or ``1h30m``."""
    parts = re.findall(r"(\d+(?:\.\d+)?)(h|m|s)", text)
    if not parts or "".join(n + u for n, u in parts) != text:
        raise ValueError(f"cannot read Helm duration {text!r}")
    return sum(float(n) * {"h": 3600, "m": 60, "s": 1}[u] for n, u in parts)
