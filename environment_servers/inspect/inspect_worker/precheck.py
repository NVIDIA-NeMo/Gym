# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The pre-run check: every reason an Inspect task stops before its first model call, or runs with a notice.

Standard library only, so the environment server, the worker and the tests share one implementation. The check is
the record of what Gym supports; there is no separate support matrix.
"""

import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any


# The ``inspect_ai`` versions this server was tested on. Below the floor a run stops; above the ceiling it runs
# with a notice. Both move with the dependency-upgrade checks, and the docs page repeats them.
SUPPORTED_FLOOR = "0.3.292"
TESTED_CEILING = "0.3.292"

# The curated suite: its tasks need no trust flag to run on the host.
CURATED_PACKAGES = ("inspect_evals",)
# Wraps Harbor tasks as Inspect tasks; Gym runs those directly.
HARBOR_WRAPPER_PACKAGE = "inspect_harbor"

# Inspect model providers whose requests the worker's settings send to Gym.
ROUTED_PROVIDER_PREFIXES = ("openai/", "openai-api/gym", "mockllm/")

STOP_CODES = (
    "inspect_ai_below_floor",
    "sandbox_required",
    "model_not_routed",
    "dataset_access_required",
    "dataset_not_listable",
    "untrusted_package",
    "sandbox_worker_unavailable",
)
NOTICE_CODES = ("eval_names_judge", "inspect_ai_above_tested", "harbor_wrapped_task")


@dataclass(frozen=True)
class Finding:
    """One outcome of the check: a stable ``code``, what was found, and what to do about it."""

    code: str
    message: str
    fix: str = ""

    def text(self) -> str:
        return f"{self.message} {self.fix}".strip()

    def as_dict(self) -> dict[str, str]:
        return asdict(self)


def version_tuple(version: str) -> tuple[int, ...]:
    """The numeric release of a version string; a suffix such as ``.dev1`` or ``+local`` is ignored."""
    parts: list[int] = []
    for part in version.split("."):
        match = re.match(r"\d+", part)
        if match is None:
            break
        parts.append(int(match.group()))
    return tuple(parts)


def is_routed_model(model_name: str) -> bool:
    """Whether a request to this Inspect model goes to the address Gym gave the worker."""
    return model_name.startswith(ROUTED_PROVIDER_PREFIXES) or "/" not in model_name


def is_curated(spec: dict[str, Any]) -> bool:
    return spec.get("kind") == "package" and spec.get("package") in CURATED_PACKAGES


def check_version(inspect_version: str) -> tuple[list[Finding], list[Finding]]:
    """The version outcomes alone, for a worker that has not loaded a task yet."""
    stops: list[Finding] = []
    notices: list[Finding] = []
    installed = version_tuple(inspect_version)
    if installed < version_tuple(SUPPORTED_FLOOR):
        stops.append(
            Finding(
                "inspect_ai_below_floor",
                f"inspect_ai {inspect_version} is below the supported floor {SUPPORTED_FLOOR}.",
                f"Install a supported version: pip install 'inspect_ai>={SUPPORTED_FLOOR}'.",
            )
        )
    elif installed > version_tuple(TESTED_CEILING):
        notices.append(
            Finding(
                "inspect_ai_above_tested",
                f"inspect_ai {inspect_version} is above the tested range ({SUPPORTED_FLOOR} to {TESTED_CEILING}); "
                "this is an untested version.",
            )
        )
    return stops, notices


def redact_credentials(text: str) -> str:
    """``text`` without the user name and password or token of any URL in it.

    A ``worker_packages`` entry can be an address with a credential in it, and a stop's message reaches the
    terminal, logs and failure rows. Kept the same as ``nemo_gym.data.tasks.inspect.worker_env.redact_credentials``;
    this module uses only the standard library, so it cannot import that one.
    """
    return re.sub(r"(?<=://)[^/\s'\"]+@", "***@", text)


def _unreviewed_requirements(worker_packages: Sequence[str]) -> list[str]:
    """The ``worker_packages`` entries that are not a release of a curated package from the package index."""
    unreviewed = []
    for requirement in worker_packages:
        name = re.split(r"[\[<>=!~;@ ]", requirement.strip(), maxsplit=1)[0]
        # A URL, a path or a direct reference installs code the index does not vouch for, whatever its name.
        direct = "@" in requirement or "/" in requirement
        if direct or re.sub(r"[-_.]+", "_", name).lower() not in CURATED_PACKAGES:
            unreviewed.append(requirement)
    return unreviewed


def check_settings(
    spec: dict[str, Any], *, worker_location: str, trusted: bool, worker_packages: Sequence[str] = ()
) -> list[Finding]:
    """The stops known before any eval code is imported or installed: where the worker runs, and whether the
    task's package and the packages the run adds to the worker environment are trusted."""
    stops: list[Finding] = []
    unreviewed = _unreviewed_requirements(worker_packages)
    if worker_location != "host":
        stops.append(
            Finding(
                "sandbox_worker_unavailable",
                "Inspect workers run on the host only in this release; a worker in a sandbox is not available yet.",
                "Set worker_location: host to run the eval's code on this machine.",
            )
        )
    elif not is_curated(spec) and not trusted:
        source = spec.get("package") if spec.get("kind") == "package" else spec.get("file")
        stops.append(
            Finding(
                "untrusted_package",
                f"{source!r} is outside the curated suite ({', '.join(CURATED_PACKAGES)}) and the worker runs on "
                "the host, so its code would run on this machine unreviewed.",
                "Review the code, then set trust_unreviewed_packages: true.",
            )
        )
    elif unreviewed and not trusted:
        stops.append(
            Finding(
                "untrusted_package",
                f"worker_packages names {', '.join(redact_credentials(entry) for entry in unreviewed)}, outside "
                f"the curated suite ({', '.join(CURATED_PACKAGES)}). Installing a package runs its build code on this machine, and "
                "the worker can import it.",
                "Review the code, then set trust_unreviewed_packages: true.",
            )
        )
    return stops


def check_task(
    spec: dict[str, Any],
    facts: dict[str, Any],
    *,
    mapped_roles: list[str],
    has_judge_model_server: bool,
) -> tuple[list[Finding], list[Finding]]:
    """The outcomes that need the loaded task: its sandbox, its model roles, and how it is packaged."""
    stops: list[Finding] = []
    notices: list[Finding] = []
    if facts.get("sandbox"):
        stops.append(
            Finding(
                "sandbox_required",
                f"Task {facts.get('name')!r} needs a sandbox (a task or sample sandbox, files or a setup script), "
                "which Gym cannot provide to Inspect tasks yet.",
                "Run it with `inspect eval` until sandboxed Inspect tasks are supported.",
            )
        )
    for role, named in sorted((facts.get("model_roles") or {}).items()):
        if role in mapped_roles:
            continue
        # A role holds one model name, or a list of them: one model that is not routed stops the run.
        models = [named] if isinstance(named, str) else list(named)
        unrouted = [name for name in models if not is_routed_model(name)]
        model = ", ".join(models)
        if unrouted:
            stops.append(
                Finding(
                    "model_not_routed",
                    f"The task sets its {role!r} model role to {', '.join(repr(name) for name in unrouted)}, whose "
                    "requests cannot be routed through Gym's Model Server.",
                    f"Map the role to a Model Server: model_roles: {{{role}: {{type: responses_api_models, "
                    "name: <model server>}}.",
                )
            )
        elif not has_judge_model_server:
            stops.append(_no_judge_server(f"model role {role!r} ({model})"))
        else:
            notices.append(
                Finding(
                    "eval_names_judge",
                    f"The eval names its own model for role {role!r} ({model}); the call is routed through Gym's "
                    "judge Model Server.",
                )
            )
    if spec.get("package") == HARBOR_WRAPPER_PACKAGE:
        notices.append(
            Finding(
                "harbor_wrapped_task",
                "This is a Harbor task wrapped for Inspect.",
                "`gym eval run harbor:<ref>` runs it directly and is the recommended path.",
            )
        )
    return stops, notices


def _no_judge_server(what: str) -> Finding:
    return Finding(
        "model_not_routed",
        f"The eval calls {what}, and no judge Model Server is configured, so the call cannot be routed through Gym.",
        "Set judge_model_server: {type: responses_api_models, name: <model server>}.",
    )


def unrouted_call(model_name: str) -> Finding:
    """A model call found while the eval ran that Gym's Model Server would not see; it stops the run."""
    if is_routed_model(model_name):
        return _no_judge_server(f"model {model_name!r} by name")
    return Finding(
        "model_not_routed",
        f"The eval called model {model_name!r}, whose requests cannot be routed through Gym's Model Server.",
        "Point the eval at a routed model with a task argument or a model role.",
    )


def judge_notice(model_name: str) -> Finding:
    return Finding(
        "eval_names_judge",
        f"The eval names its own judge model ({model_name}); the call is routed through Gym's judge Model Server.",
    )
