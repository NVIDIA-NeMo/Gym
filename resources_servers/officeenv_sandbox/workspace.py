# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""OfficeEnv workspace declarations and the files placed into each task image."""

import ipaddress
import re
import shlex
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from nemo_gym.core import EpisodeId, TaskId
from nemo_gym.sandbox import AsyncSandbox, SandboxAccess, SandboxConfig


GUIDE_NAME = "README.md"
CREDENTIALS_PATH = "/etc/company-api.env"
API_URL_ENV, API_TOKEN_ENV = "COMPANY_API_URL", "COMPANY_API_TOKEN"
# The most bytes of text a sandboxed episode's answers carry inline, and its calls take pasted, by default
# (sandbox_config.inline_file_bytes); and in place of none: as much text as the file API takes, while other files still
# move through the workspace, which the episode's trace needs
DEFAULT_INLINE_FILE_BYTES = 8192
UNLIMITED_INLINE_FILE_BYTES = 20_000_000
# At shutdown, of Gym's run-wide grace (server_shutdown_timeout_seconds: how long its run command waits for the servers
# it signalled to stop before it kills them, 1 s unless the config sets it), the part kept for uvicorn's own wait
# (0.5 s) and the exit; the sandboxes get the rest (LentSandboxes.release_all)
SHUTDOWN_MARGIN_S = 2.0
# What an episode image may have besides the shell, curl and Python 3.12 with pandas and openpyxl (sandbox/Dockerfile),
# by the names sandbox_config.provides and a row's sandbox_needs use, as the workspace guide names it to the model
# (sandbox/Dockerfile.documents installs both).
ToolSet = Literal["documents", "office"]
TOOL_SETS: dict[str, str] = {
    "documents": "python-docx, python-pptx, pypdf, pdfplumber and reportlab for Python, and Poppler's pdftotext, "
    "pdfinfo and pdftoppm",
    "office": "LibreOffice without a display, which converts documents (soffice --headless --convert-to pdf <file>, "
    "or docx, xlsx, pptx) and recalculates a workbook's formulas as it converts it",
}
INSTALLED = "bash, curl and Python 3.12 with pandas and openpyxl"
NEEDS_KEY = "sandbox_needs"  # the row's list of TOOL_SETS its task needs in its sandbox


class SandboxImage(BaseModel):
    """An episode image and what it has besides the shell, curl and Python with pandas and openpyxl (TOOL_SETS)."""

    image: str = Field(description="The image's reference, as the sandbox provider pulls it")
    provides: list[ToolSet] = Field(
        default_factory=list,
        description="The tool sets the image has (TOOL_SETS), which a row's sandbox_needs are matched against",
    )


class OfficeEnvSandboxConfig(SandboxConfig):
    """The sandbox lent to each episode session."""

    image: str | None = Field(default=None, description="OCI image, e.g. one built from sandbox/Dockerfile")
    provides: list[ToolSet] = Field(
        default_factory=list,
        description="What `image` has besides the shell, curl and Python with pandas and openpyxl: documents "
        "(python-docx, python-pptx, pypdf, pdfplumber, reportlab and Poppler's tools) and office (LibreOffice without "
        "a display); sandbox/Dockerfile.documents adds both to an image",
    )
    images: list[SandboxImage] = Field(
        default_factory=list,
        description="More images and what each provides, for rows whose sandbox_needs `image` does not provide: such "
        "a row's episode gets the first of these that provides them all, and a row none provides is refused "
        "(400 unsupported_needs)",
    )
    workdir: str = "/workspace"
    start_timeout_s: float = Field(
        default=1800,
        gt=0,
        allow_inf_nan=False,
        description="Seconds a sandbox's start may take (the provider's create, the files the seed delivers and the "
        "sandbox's setup) before its seed fails (LentSandboxes' start_timeout_s). A create cut at this limit before "
        "the provider returned the sandbox's id is logged at ERROR for a reaper. Keep it above the time the "
        "provider's creates can take: on a busy OpenSandbox cell they have taken up to 2,430 s",
    )
    host_relay: str | None = Field(
        default=None,
        description="Host alias the sandbox forwards this server's and the model servers' loopback ports to "
        "(colima: host.lima.internal), for servers that bind loopback on a workstation; off by default. Needs "
        "trusted_workstation",
    )
    trusted_workstation: bool = Field(
        default=False,
        description="Accept host_relay, knowing what it lets a sandbox do: relayed connections reach this server from "
        "the host's loopback, which the caller check takes for Gym's own servers, so code in a sandbox can call the "
        "routes kept for Gym (seeding, closing, verification, the task state, the tools outside its grant) for any "
        "session. Set it only on a single-user workstation",
    )
    block_internet: bool = Field(
        default=False,
        description="Refuse the sandbox every outbound connection except to this server and the model servers "
        "(OpenSandbox's egress policy, which this sets as provider_options.network_policy); OpenSandbox only",
    )
    inline_file_bytes: int | None = Field(
        default=DEFAULT_INLINE_FILE_BYTES,
        ge=0,
        description="Workspace mode's inline limit (officeenv.files.Workspace.inline_bytes): file content stays out "
        "of the conversation, a download saved in the workspace and answered with its path, carrying the content "
        "only for a text file of at most this many bytes, and a call that pastes binary content, or text over this "
        "many bytes, is refused with the way to send the file by its path. None: text of up to 20 MB goes inline; "
        "other files still move through the workspace",
    )
    mcp_tool_prefix: str = Field(
        default="",
        description="How the harness names this server's MCP tools, for the workspace guide: Pi lists them as "
        "'<mcp_server_name>_<tool>', Hermes as 'mcp_<mcp_server_name>_<tool>', Codex as "
        "'mcp__<mcp_server_name>__<tool>'",
    )

    @model_validator(mode="after")
    def _one_egress_policy(self) -> "OfficeEnvSandboxConfig":
        if self.block_internet and "network_policy" in self.provider_options:
            raise ValueError("block_internet sets provider_options.network_policy; set one or the other")
        if self.block_internet and self.host_relay:
            raise ValueError("block_internet is OpenSandbox's egress policy; host_relay serves a workstation's Docker")
        return self

    @model_validator(mode="after")
    def _relay_on_a_trusted_workstation(self) -> "OfficeEnvSandboxConfig":
        if self.host_relay and not self.trusted_workstation:
            raise ValueError(
                "host_relay lets code in a sandbox call the routes kept for Gym (its connections reach this server "
                "from the host's loopback): set trusted_workstation: true to accept that, on a single-user "
                "workstation only"
            )
        return self

    def image_for(self, needs: list[str]) -> SandboxImage | None:
        """The first configured image that provides all of ``needs``, ``image`` before ``images``; None if none does."""
        first = [SandboxImage(image=self.image, provides=self.provides)] if self.image else []
        return next((each for each in first + self.images if set(needs) <= set(each.provides)), None)


def api_credentials(url: str, token: str) -> str:
    """The file at CREDENTIALS_PATH: the episode's API URL and token, set and exported by a shell that sources it."""
    return f"{API_URL_ENV}={shlex.quote(url)}\n{API_TOKEN_ENV}={shlex.quote(token)}\nexport {API_URL_ENV} {API_TOKEN_ENV}\n"


RELAY_SOURCE = (Path(__file__).parent / "sandbox" / "relay.py").read_text(encoding="utf-8")
RELAY_PATH = "/usr/local/lib/net-relay/relay.py"
RELAY_LOG = "/tmp/net-relay.log"


def _without_comments(script: str) -> str:
    """A script as the sandbox gets it: its comment lines dropped (the shebang kept), so reading a command shows what
    it runs, not a description of the server behind it."""
    lines = script.splitlines()
    return "\n".join(line for n, line in enumerate(lines) if n == 0 or not line.lstrip().startswith("#")) + "\n"


# The command every app of a `cli` episode is linked to (sandbox/app_command.sh), and the User-Agent it sends, without
# which CLI_ROUTE refuses the call.
APP_COMMAND_SOURCE = _without_comments(
    (Path(__file__).parent / "sandbox" / "app_command.sh").read_text(encoding="utf-8")
)
APP_COMMAND_PATH = "/usr/local/lib/company-cli/app"
APP_COMMAND_DIR = "/usr/local/bin"
CLI_USER_AGENT = "{app}-cli/1.0"


def link_app_commands(apps: tuple[str, ...]) -> str:
    """The command that makes a `cli` episode's apps commands: the app command, made executable, linked under each
    app's name. `ln` refuses a name the image already has there, so a sandbox where an app would not be its command
    fails to start."""
    links = " && ".join(f"ln -s {APP_COMMAND_PATH} {shlex.quote(f'{APP_COMMAND_DIR}/{app}')}" for app in apps)
    return f"chmod 755 {APP_COMMAND_PATH} && mkdir -p {APP_COMMAND_DIR} && {links}"


async def run_setup(sandbox: AsyncSandbox, command: str) -> None:
    """Run one setup command in a started sandbox before it is lent, failing the seed if it fails."""
    done = await sandbox.exec(command, cwd="/", timeout_s=60)
    if done.error_type is not None or done.return_code != 0:
        raise RuntimeError(f"Sandbox setup failed: {done.error_type} {(done.stderr or '')[-500:]}")


def _model_servers(named_configs: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Every model server's config in Gym's merged config: the servers a sandboxed harness calls for completions."""
    servers = []
    for block in named_configs.values():
        models = block.get("responses_api_models") if isinstance(block, Mapping) else None
        servers += [
            server
            for server in (models.values() if isinstance(models, Mapping) else ())
            if isinstance(server, Mapping)
        ]
    return servers


def relay_ports(named_configs: Mapping[str, Any], *, own_port: int) -> list[int]:
    """This server's port and every model server's: what a sandboxed harness connects to."""
    ports = {own_port} | {
        server["port"] for server in _model_servers(named_configs) if isinstance(server.get("port"), int)
    }
    return sorted(ports)


def _reachable_from_a_sandbox(host: str) -> bool:
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return host.lower().rstrip(".") != "localhost"
    return not (address.is_loopback or address.is_unspecified)


def egress_urls(own_urls: list[str], named_configs: Mapping[str, Any]) -> list[str]:
    """What a sandbox without the internet may still reach: this server at ``own_urls`` (MCP and the file API) and
    the model servers, read from Gym's config. A model server on loopback is left out: no sandbox reaches it."""
    urls = list(own_urls)
    for server in _model_servers(named_configs):
        host = server.get("host")
        if isinstance(host, str) and _reachable_from_a_sandbox(host):
            urls.append(f"http://{host}:{server.get('port')}")
    return urls


async def start_relay(sandbox: AsyncSandbox, host: str, ports: list[int]) -> None:
    """Start the loopback relay in the sandbox and wait until it listens."""
    command = " ".join(shlex.quote(part) for part in ["python3", RELAY_PATH, host, *map(str, ports)])
    started = await sandbox.exec(f"nohup {command} > {RELAY_LOG} 2>&1 &", timeout_s=30)
    if started.error_type is not None or started.return_code != 0:
        raise RuntimeError(f"Could not start the sandbox relay: {started.error_type} {started.stderr or ''}")
    ready = await sandbox.exec(
        f"for i in $(seq 100); do grep -q 'relay ready' {RELAY_LOG} && exit 0; sleep 0.1; done; cat {RELAY_LOG}; exit 1",
        timeout_s=30,
    )
    if ready.error_type is not None or ready.return_code != 0:
        raise RuntimeError(f"The sandbox relay did not start: {ready.error_type} {ready.stdout or ''}")


class WorkspaceClaim(BaseModel):
    resources_session_id: str
    episode_id: EpisodeId


class WorkspaceStart(WorkspaceClaim):
    claim_id: str
    task_id: TaskId
    image: str
    guide: str
    cli_apps: tuple[str, ...] | None

    @field_validator("cli_apps")
    @classmethod
    def command_names(cls, apps: tuple[str, ...] | None) -> tuple[str, ...] | None:
        if apps and any(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", app) is None for app in apps):
            raise ValueError("OfficeEnv app names must be command names")
        return apps


class WorkspaceGrant(BaseModel):
    access: SandboxAccess
    files_token: str = Field(repr=False)
