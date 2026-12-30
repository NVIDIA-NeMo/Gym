# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Prepare a Harbor taskset for ``gym eval run`` and ``gym dataset validate``.

A target is a task folder, a folder of task folders, a ``harbor:`` reference (fetched first) or the name of a
committed entry under ``environments/harbor/`` (resolved to the folder its pull filled, never fetched here;
``gym dataset pull``, :func:`pull_dataset`, is the fetch). Preparation writes, under ``results/harbor/<taskset>/``:

- ``tasks.jsonl``: one materialized row per loadable task;
- ``skipped.json``: omitted task IDs and reasons (empty when all tasks load);
- ``run_config_<agent>.yaml``: the agent and environment server blocks.

Beside the task folders it reconciles ``manifest.toml`` (:mod:`nemo_gym.data.tasks.harbor.manifest`) before
anything is built or pushed: a fetched dataset whose folders no longer match the manifest is refused, a
local folder gets one. The dataset digest goes into the rows and the run config.

This module only prepares.
:func:`nemo_gym.cli.eval.run_target` runs a prepared taskset with end-to-end rollout collection.
:func:`nemo_gym.cli.eval.validate_target` runs it to validate the tasks.
"""

import argparse
import fnmatch
import json
import logging
import shlex
from collections.abc import Collection, Mapping
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

from nemo_gym import component_search_roots
from nemo_gym._moved_paths import moved_names_getattr
from nemo_gym.config.global_config import ABSOLUTE_IP_ROUTE_FALLBACK_KEY_NAME, FORWARD_CONFIGURATION_REFUSALS_KEY_NAME
from nemo_gym.data.tasks.harbor.build_options import (
    BuildOptions,
    _block_from_overrides,
)
from nemo_gym.data.tasks.harbor.build_plan import (
    DEFAULT_PLATFORM,
)
from nemo_gym.data.tasks.harbor.compose_overlay import HarborComposeOverlay
from nemo_gym.data.tasks.harbor.dataset_config import DATASET_FILE, GymDatasetConfig, read_dataset_config
from nemo_gym.data.tasks.harbor.entries import (
    DatasetEntry,
    PullPlan,
    entry_at,
    entry_target,
    plan_pull,
    prepare_destination,
)
from nemo_gym.data.tasks.harbor.errors import HarborTaskError
from nemo_gym.data.tasks.harbor.hub import (
    REGISTRY_SOURCE,
    HubError,
    HubRef,
    declares_recorded_fetch,
    expected_folder,
    fetch_ref,
    is_hub_ref,
    resolved_folder,
)
from nemo_gym.data.tasks.harbor.image_configs import (
    load_compose_document,
    record_base_images,
    record_compose_images,
)
from nemo_gym.data.tasks.harbor.manifest import (
    LOCAL_SOURCE,
    MANIFEST_FILE,
    Manifest,
    ManifestError,
    check_manifest,
    check_task_manifest,
    dataset_digest,
    dataset_files_digest,
    dataset_toml_digest,
    gym_layer_change,
    refresh_gym_layer,
    report_rewrite,
)
from nemo_gym.data.tasks.harbor.materialize import (
    ENVIRONMENT_SERVER_INSTANCE,
    agent_instance,
    run_config,
    write_rows,
)
from nemo_gym.data.tasks.harbor.package_store import PACKAGE_STORE_SOURCE
from nemo_gym.data.tasks.harbor.parameterized import is_template_folder, render_template_folder
from nemo_gym.data.tasks.harbor.prepare_builds import _build_dockerfiles
from nemo_gym.data.tasks.harbor.records import read_built_images, read_image_configs, recorded_service_images
from nemo_gym.data.tasks.harbor.registry import (
    RegistryClient,
    platform_pair,
)
from nemo_gym.data.tasks.harbor.task import HarborTask, discover_tasks, is_task_folder, iter_task_folders
from nemo_gym.data.tasks.harbor.task_data import check_task_folders, check_tasks, load_task_data_schema
from nemo_gym.sandbox.compose_fields import DEFAULT_PLATFORM


logger = logging.getLogger(__name__)

DEFAULT_OUTPUT_ROOT = Path("results/harbor")
# The command-line setting that moves a task TARGET's rows, run config and skipped list elsewhere than
# ``DEFAULT_OUTPUT_ROOT``. A submitted run sets it to a folder in its job directory: the driver works in a fresh
# checkout on every allocation, so a default relative to the working directory would put the rows at a different
# absolute path each time, and the run config that names them would no longer match a saved run.
HARBOR_OUTPUT_ROOT_KEY = "harbor_output_root"
IMAGES_FILE = "images.json"
ENVIRONMENT_SERVER_CONFIG = "environment_servers/harbor/configs/harbor.yaml"
# The benchmark config key that hands `gym eval prepare/run --benchmark` to a Harbor target (see `harbor_benchmark`).
HARBOR_TARGET_KEY = "harbor_target"
ORACLE_AGENT = "harbor_oracle_agent"
# A harness that calls the Gym model server from inside the task sandbox, where 127.0.0.1 is the container
# itself, needs the model server to advertise the node's IP (`use_absolute_ip`). The harness declares that on
# the agent class its entrypoint runs (`calls_model_from_sandbox: ClassVar[bool] = True`), read from source
# like `ray_enabled`; an agent whose config declares `SANDBOX_MODEL_BASE_URL_KEY` routes its model calls
# through the sandbox too. Only the model server is moved (`absolute_ip_server_types`): the head server, whose
# config endpoint returns the merged configuration, the agent and the environment server stay on loopback as
# on any other run; a deployment that needs more sets `absolute_ip_server_types` or `default_host` itself.
SANDBOX_MODEL_BASE_URL_KEY = "sandbox_model_base_url"
CALLS_MODEL_FROM_SANDBOX_KEY = "calls_model_from_sandbox"
USE_ABSOLUTE_IP_KEY = "use_absolute_ip"
ABSOLUTE_IP_SERVER_TYPES_KEY = "absolute_ip_server_types"
SANDBOX_REACHABLE_SERVER_TYPES = ("responses_api_models",)
# Harnesses whose `report_outcome` passes on the provider's refusal text. For them a task-folder run sets
# `forward_configuration_refusals`: `openai_model` forwards a 400 that names invalid run settings (an output limit
# above the model's cap, a parameter the model does not accept), and the harness reports it as an ungraded
# `model_request_rejected`. Any other harness, and any other run (a Harbor-backed `--benchmark` run included), handles
# that refusal as it always has.
CONFIGURATION_REFUSAL_HARNESSES = frozenset({"opencode_agent", "pi_agent"})
SANDBOX_PROVIDER_CONFIG = "nemo_gym/sandbox/providers/{provider}/configs/{provider}.yaml"
# `--max-output-tokens` sets `responses_create_params.max_output_tokens`, which a materialized task row cannot take:
# the harness sends its own requests. A task-folder run hands the value to the harness's own output limit instead,
# for harnesses whose config declares one (such as OpenCode, Pi, Kilo and OpenClaw).
MAX_OUTPUT_TOKENS_OVERRIDE = "responses_create_params.max_output_tokens"
HARNESS_OUTPUT_LIMIT_FIELD = "max_output_tokens"
# Harness-specific settings a Harbor run needs; keyed by the agent implementation folder.
AGENT_OVERRIDES: dict[str, dict[str, Any]] = {
    # Hermes borrows the task sandbox and drives it through its terminal toolset. vLLM-only
    # `chat_template_kwargs` are off so OpenAI-compatible model servers accept its requests;
    # override `chat_template_kwargs_enabled` in the run config when serving with vLLM.
    "hermes_agent": {
        "sandbox_provider": None,
        "enabled_toolsets": ["terminal"],
        "chat_template_kwargs_enabled": False,
    },
    # Without a resources server, its episode sessions are process-local, so the harness must run as one worker.
    # Its shipped template leaves `resources_server.name` unset for benchmark composition;
    # here the environment server drives it, so the generated instance declares none (and is not a composition source).
    "terminus_2_sandboxed_agent": {"num_workers": 1, "resources_server": None},
}


@dataclass(frozen=True)
class PreparedTaskset:
    taskset: str
    folder: Path
    tasks: list[HarborTask]
    rows_path: Path
    output_dir: Path
    skipped: dict[str, str] = field(default_factory=dict)
    # Every distinct image a run of the prepared tasks starts, for pre-pulling (``run_images``): the task images,
    # the separate verifiers' (declared or built from tests/Dockerfile, the steps' own included) and the Compose
    # services' as recorded.
    images: tuple[str, ...] = ()
    # The image each task starts in each role (``run_image_pins``), which a resume compares.
    image_pins: dict[str, dict[str, str]] = field(default_factory=dict)
    # What each task starts with beyond those references, as the records next to the tasks say
    # (``run_image_identities``), which a resume compares too; ``None`` when an image's identity is not recorded.
    image_identities: dict[str, dict[str, Any]] | None = field(default_factory=dict)
    # The dataset's identity (``manifest.toml``'s ``[dataset].digest``) and the digest of its
    # ``dataset.toml``, recorded in every row and in the run config.
    dataset_digest: str | None = None
    dataset_toml_digest: str | None = None
    # The ``[gym]`` table of the dataset's ``dataset.toml`` (empty without one): what the generated
    # ``datasets:`` entry and the run's defaults are built from.
    dataset: GymDatasetConfig = field(default_factory=GymDatasetConfig)
    # The dataset label every row carries as ``task_source``: the dataset folder's name, which is the taskset
    # unless the target is a single task folder inside a dataset (a parent with a ``dataset.toml`` or a
    # ``manifest.toml``, whose table and images it uses); a task folder whose parent is no dataset is labelled
    # by its own name (see ``_dataset_label``); a template's rows carry the template's name, not the ``rendered``
    # folder's. ``None`` (a hand-built taskset) labels the rows with the taskset.
    task_source: str | None = None
    # Where the dataset came from (``manifest.toml``'s ``[dataset].source``: ``harbor-registry``,
    # ``harbor-package-store``, ``git`` or ``local``), for the run summary.
    dataset_source: str | None = None


@dataclass(frozen=True)
class AgentSelection:
    config_path: Path
    instance_name: str
    impl_name: str
    # The harness calls the model server from inside the task sandbox (see ``runs_in_sandbox``).
    runs_in_sandbox: bool = False
    # The harness's config declares ``max_output_tokens`` (see ``declares_config_field``).
    has_output_limit: bool = False
    # A Harbor-backed benchmark's own top-level settings besides its agent instance: the shipped
    # ``harbor_environment_server`` instance's settings (such as a longer episode bound), ``builds:`` and sandbox
    # blocks, and the keys they interpolate. ``build_run`` loads them after the server's and the sandbox provider's
    # own configs, whichever harness runs.
    benchmark_settings: dict[str, Any] | None = field(default=None, hash=False)


def _write_skipped(output_dir: Path, errors: dict[str, HarborTaskError]) -> None:
    (output_dir / "skipped.json").write_text(
        json.dumps({task_id: str(error) for task_id, error in errors.items()}, indent=2) + "\n"
    )


def prepare_target(
    target: str,
    *,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    render_root: Path | None = None,
    refresh_registry: bool = False,
    exclude: list[str] | None = None,
    only: list[str] | None = None,
    build: BuildOptions | None = None,
    sandbox_provider: str | None = None,
    gpu_sandbox_provider: str | None = None,
    compose_platform: str = DEFAULT_PLATFORM,
    volume_sources: dict[str, str] | None = None,
    gpu_volume_sources: dict[str, str] | None = None,
    shared_storage: bool | None = None,
    gpu_shared_storage: bool | None = None,
    compose_overlay: HarborComposeOverlay | None = None,
    rows_name: str = "tasks.jsonl",
    registry_credentials: Mapping[str, tuple[str, str]] | None = None,
    agent: str | None = None,
    allow_unsupported_pairing: bool = False,
) -> PreparedTaskset:
    """Fetch (for hub references) and load the tasks, then write the rows file.

    A task folder that does not load is skipped with a warning (and listed in
    ``PreparedTaskset.skipped``) so the rest of the dataset still prepares; so is a task whose
    image fails to build or whose Compose file does not resolve, with the build's or the
    resolver's reason. A dataset that ships ``task_data.py`` is refused as a whole, with the task
    named, when a task's ``task_data.json`` does not satisfy its ``TaskData`` or when the module does
    not import (:mod:`nemo_gym.data.tasks.harbor.task_data`); both are checked before any image is
    recorded or built, and the loaded tasks are checked again before a row is written.

    Tasks matching an ``exclude`` glob, or not matching an ``only`` glob, are left out of the
    rows and listed on stdout. Dockerfiles outside pull and overlay mode are built once and
    recorded before the tasks load, as ``build`` (the ``builds:`` configuration block) says; the
    default builds locally with docker, and pushes with the first tool on PATH when a repository
    is named. Compose service fields are checked against ``sandbox_provider`` and ``gpu_sandbox_provider``,
    the provider names of the ``sandbox:`` and GPU blocks, which decide the ``tmpfs``, ``ulimits``, ``sysctls``
    and ``security_opt`` each service's provider can apply, and against ``compose_platform``, the deployment's (see
    ``nemo_gym.data.tasks.harbor.image_configs.check_task_compose_fields``). Compose ``volumes`` are checked against ``volume_sources``, the deployment's mapping of
    external volumes and foreign bind sources to shared storage (see ``nemo_gym.sandbox.config``); a task that
    declares GPUs is checked against ``gpu_volume_sources`` when given, the mapping of the block the server runs
    such tasks on; ``shared_storage`` and ``gpu_shared_storage`` say whether each block's provider has the shared
    storage named volumes and shared logs binds need, so a task that needs it is left out at prepare, naming the
    setting, when the block has none (``None``: unknown, decided at seed). ``compose_overlay`` is the job-level Compose overlay (the server's ``compose_overlay`` block):
    its files are merged onto every task's Compose document, a plain image task included, and its images recorded
    with the tasks'. ``rows_name`` names the rows file inside the taskset's output folder: a run scopes it to its
    agent, so two agents prepared with different selections on one taskset keep their own rows. ``registry_credentials``
    (registry host or image prefix to username and password, :func:`nemo_gym.cli.eval.registry_credentials_from_overrides`) are what the base images
    and the Compose images are read from their registries with; without them a private image stops the
    preparation with the registry's refusal.
    A template target (:func:`~nemo_gym.data.tasks.harbor.parameterized.is_template_folder`) is rendered into
    ``<render_root>/<taskset>/rendered/`` first, ``output_root`` when ``render_root`` is not given. The rendered
    folder is the dataset root (its ``manifest.toml``, ``compose-images.json`` and ``built-images.json`` live in it),
    so every command that prepares one template must render it into one place: ``gym dataset validate`` keeps its
    rows and results under ``results/harbor/validation/`` but renders where ``gym eval run`` does, and an image built
    for the template under one command is reused, not rebuilt and pushed, under the other.

    Before any image is recorded, built or pushed, ``manifest.toml`` beside the task folders is
    reconciled with their digests (:func:`~nemo_gym.data.tasks.harbor.manifest.check_manifest`): a fetched
    dataset whose folders changed is refused, a local folder gets a manifest. The digests hashed for
    that check are reused for the tasks that do not load; the loader's own folder digests are checked
    against them. Selection does not enter the dataset digest; it covers every task folder, so two runs of
    different subsets still name one dataset. A task folder that cannot be hashed (a file under it escapes
    it through a link, or cannot be read) is recorded in the manifest by name without a digest and does
    not enter the dataset digest; the loader refuses it, so it is skipped like any task that does not load,
    and selection applies to it as to any other task.

    ``agent`` is the harness the run selected (its implementation name, what ``--agent`` resolves to). It is
    checked against the dataset's ``[gym] allowed_agents`` as soon as ``dataset.toml`` is at hand, after a
    hub fetch and before any manifest check, image record, build or server start; a harness the dataset does
    not admit is refused with both named. ``None`` skips the check (the oracle's validation run, which plays
    the reference solution and not a model), and so does ``allow_unsupported_pairing``, the run's pairing override
    (``--allow-unsupported-pairing`` or ``NEMO_GYM_ALLOW_UNSUPPORTED_PAIRING``, :func:`nemo_gym.cli.eval.pairing_override_from_overrides`):
    the collector's guard waives the same list at dispatch under it, so an explicit experimental run proceeds
    without editing the dataset's declaration. An ``example`` dataset (``[gym] type``) is refused at the same
    point whatever the harness, before anything is written: that type marks committed smoke-test samples,
    which neither ``gym eval run`` nor ``gym dataset validate`` runs.
    """
    build = build or BuildOptions()
    entry: DatasetEntry | None = None
    if is_hub_ref(target):
        pulled = pull_dataset(target, refresh_registry=refresh_registry)
        print(pulled.fetched_line())
        if pulled.superseded is not None:
            print(pulled.superseded_line())
        folder, entry = pulled.folder, pulled.plan.entry
    elif (entry := entry_target(target)) is not None:
        folder = entry_folder(entry)
    else:
        folder = Path(target).expanduser().resolve()
        entry = entry_at(folder)
        if entry is not None:
            # The path names a committed entry's pull elsewhere than its folder (a moved NEMO_GYM_DATASETS_DIR, or an
            # entry committed outside the working root): the copy of the entry's Gym layer beside the tasks is kept
            # current, or refused as edited in place, exactly as the pull and the entry's name do, so the manifest
            # check below never absorbs an edit of the copy that the next pull would then overwrite with the entry's
            # file.
            prepare_destination(entry, create=False)
    taskset = folder.name
    template = folder if folder.is_dir() and is_template_folder(folder) else None
    if template is not None:
        # A parameterized dataset: the template and its rows become plain task folders under the taskset's output
        # folder, and everything below (manifest, images, loading, rows) reads those files, as the servers will.
        rendered = render_template_folder(template, Path(render_root or output_root) / taskset / "rendered")
        print(f"Rendered {len(iter_task_folders(rendered))} task(s) from {template} into {rendered}")
        folder = rendered
    # Dataset-level files (dataset.toml, the recorded image configurations, the built images) live at the
    # dataset root, which is where the loader and the environment server read them from for nested tasks.
    dataset_root = folder.parent if is_task_folder(folder) else folder
    # A dataset.toml that does not parse is reported per task by the loader below, with every task skipped;
    # the admission check needs a readable table, and the prepared taskset keeps the one it read.
    dataset = _readable_dataset_config(dataset_root)
    # Both refusals come here, where the table is first in hand: before the manifest check, the image records,
    # the builds and the rows file, so a run that cannot happen leaves nothing behind.
    if dataset is not None:
        refuse_example_dataset(dataset)
        if agent is not None and not allow_unsupported_pairing:
            refuse_disallowed_agent(dataset, agent)
    exclude = exclude or []
    # The refusal of a hand-edited fetched dataset comes first, so no image of unverified content is
    # built, pushed or recorded. A single task folder has no manifest of its own (see _dataset_identity).
    digests: dict[str, str] = {}
    try:
        identity = check_manifest(folder, digests=digests) if folder.is_dir() and not is_task_folder(folder) else None
    except ManifestError as exc:
        raise with_entry_hint(exc, entry, folder) from exc
    # The dataset's TaskData (task_data.py beside dataset.toml) is imported once here, before any image is
    # recorded or built: a module that does not import refuses the dataset now, and so does a task folder whose
    # task_data.json the model refuses (the fields need no loaded task, and a dataset refused as a whole should not
    # first resolve, build and push every image). Every loaded task's fields are checked again below, before a row
    # is written. Duplicate task IDs are rejected by the folder walk itself, as they are for the image records.
    task_data_schema = load_task_data_schema(dataset_root) if dataset_root.is_dir() else None
    if task_data_schema is not None and folder.is_dir():
        check_task_folders(task_data_schema, [folder] if is_task_folder(folder) else iter_task_folders(folder))

    def selected(task_id: str) -> bool:
        return selection_reason(task_id, exclude, only) is None

    # A single task folder inside a fetched dataset is held here to the manifest its dataset folder's check holds it
    # to (the nearest fetched one within that check's discovery range: at most MAX_DISCOVERY_DEPTH levels up, through
    # visible folders that are not links), before any image is recorded or built (check_task_manifest): preparing
    # one task of a fetched dataset is no way around the check its dataset folder gets. Its identity then carries
    # the fetch's source (see _dataset_identity); a task no such manifest holds is held to nothing.
    parent = check_task_manifest(folder, digests=digests) if is_task_folder(folder) else None

    # Dockerfile ENV, WORKDIR and USER resolve from the base image's configuration, so it is recorded
    # before the tasks load; a base image the registry cannot resolve stops the preparation here. Only
    # the selected tasks' images are recorded, so an image a left-out task uses cannot stop it. A target
    # that is itself a task folder always loads (discover_tasks raises for it); selection applies after.
    # A missing or unreadable target is reported by discover_tasks below, in its own words. Duplicate
    # task IDs are rejected by the folder walk itself, before any registry or docker work. Images are
    # recorded for the platform the sandboxes run, ``builds.platform`` (linux/amd64 unless set), as the
    # built ones are.
    # One registry client for the base images and the Compose images, for the platform the images are recorded for
    # and with the deployment's credentials; None keeps the recorder's own anonymous client.
    client = (
        RegistryClient(dict(registry_credentials), platform=platform_pair(build.platform))
        if registry_credentials
        else None
    )
    images = (
        record_base_images(
            folder, select=None if is_task_folder(folder) else selected, platform=build.platform, client=client
        )
        if folder.is_dir()
        else None
    )
    if images is not None:
        print(f"Base image configurations recorded in {images}")
    unbuilt: dict[str, str] = {}
    if folder.is_dir():
        unbuilt = _build_dockerfiles(folder, build, select=None if is_task_folder(folder) else selected)
    output_dir = Path(output_root) / taskset
    output_dir.mkdir(parents=True, exist_ok=True)
    errors: dict[str, HarborTaskError] = {}
    try:
        loaded = discover_tasks(folder, skipped=errors)
    except HarborTaskError:
        if not unbuilt:
            # Keep the omitted IDs and reasons even when no task in the dataset loads.
            _write_skipped(output_dir, errors)
            raise
        # Nothing loaded, and the builds that failed are the reason to report below, not the loader's message.
        loaded = []
    # A task whose image failed to build is left out with the build's reason; the loader's own message for it
    # (its Dockerfile needs a build that is not recorded) says less.
    for task_id, reason in unbuilt.items():
        errors[task_id] = HarborTaskError(reason)
    loaded = [task for task in loaded if task.task_id not in unbuilt]
    _write_skipped(output_dir, errors)
    _check_dataset_task_keys(folder, loaded, errors)
    identity = _dataset_identity(folder, loaded, identity, digests, parent=parent)
    tasks, skipped = select_tasks(loaded, exclude, only)
    # A left-out task that did not load (its base image was not recorded) is left out, not reported as broken.
    for task_id in [task_id for task_id in errors if not selected(task_id)]:
        skipped.append((task_id, selection_reason(task_id, exclude, only)))
        del errors[task_id]
    _write_skipped(output_dir, errors)
    for task_id, error in errors.items():
        logger.warning("Skipping task %s: %s", task_id, error)
    for task_id, reason in sorted(skipped):
        print(f"Skipping {task_id}: {reason}")
    if not tasks:
        raise _no_runnable_task(folder, errors)
    # A task whose fields do not satisfy the dataset's TaskData refuses the whole dataset, named: the rows would
    # carry data the dataset's own verifier cannot read. Selection does not narrow the check; the dataset is one unit.
    check_tasks(task_data_schema, loaded)
    # A Compose file that does not resolve, a field the sandbox Compose adapter would refuse at seed, or volumes the
    # group cannot run, leaves its task out the same way, with the field named, as an unloadable task is, not as a
    # seed failure of every episode; the others' images are still recorded.
    unresolved: dict[str, str] = {}
    images = record_compose_images(
        tasks,
        dataset_root,
        client=client,
        skipped=unresolved,
        platform=build.platform,
        sandbox_provider=sandbox_provider,
        gpu_sandbox_provider=gpu_sandbox_provider,
        compose_platform=compose_platform,
        volume_sources=volume_sources,
        gpu_volume_sources=gpu_volume_sources,
        shared_storage=shared_storage,
        gpu_shared_storage=gpu_shared_storage,
        overlay=compose_overlay,
    )
    if unresolved:
        for task_id, reason in unresolved.items():
            errors[task_id] = HarborTaskError(reason)
            logger.warning("Skipping task %s: %s", task_id, reason)
        tasks = [task for task in tasks if task.task_id not in unresolved]
        _write_skipped(output_dir, errors)
        if not tasks:
            raise _no_runnable_task(folder, errors)
    if images is not None:
        print(f"Compose image configurations recorded in {images}")
    rows_path = output_dir / rows_name
    # A template's rows are labelled by the template (the taskset), not by the `rendered` folder they were loaded
    # from, which every parameterized dataset shares: the label is what groups and filters rows and results.
    task_source = dataset.name or (taskset if template is not None else _dataset_label(folder, dataset_root))
    write_rows(tasks, taskset, rows_path, dataset_digest=identity.digest, task_source=task_source)
    skipped_note = f", skipped {len(errors)}" if errors else ""
    print(f"Materialized {len(tasks)} task(s) from {folder} into {rows_path}{skipped_note}")
    print(f"Dataset digest {identity.digest} ({identity.source})")
    # Every distinct image a run starts, for pre-pulling onto the sandbox hosts before it: the task images, the
    # Compose sidecars' (as recorded, the pinned reference the sandbox gets) and the separate verifiers'.
    image_configs = read_image_configs(dataset_root)
    pins, references = _run_image_pins_and_references(tasks, image_configs, overlay=compose_overlay)
    built = {
        image
        for entry in read_built_images(dataset_root).values()
        for image in recorded_service_images(entry).values()
    }
    distinct = tuple(sorted({image for roles in pins.values() for image in roles.values()}))
    (output_dir / IMAGES_FILE).write_text(json.dumps(list(distinct), indent=2) + "\n")
    if distinct:
        print(f"Images: {len(distinct)} distinct, listed in {output_dir / IMAGES_FILE}")
        for image in distinct:
            print(f"  {image}")
    return PreparedTaskset(
        taskset=taskset,
        folder=folder,
        tasks=tasks,
        rows_path=rows_path,
        output_dir=output_dir,
        skipped={task_id: str(error) for task_id, error in errors.items()},
        images=distinct,
        image_pins=pins,
        image_identities=run_image_identities(tasks, image_configs, references, built_images=built),
        dataset_digest=identity.digest,
        dataset_toml_digest=identity.dataset_toml_digest,
        dataset=dataset or GymDatasetConfig(),
        task_source=task_source,
        dataset_source=identity.source,
    )


def entry_folder(entry: DatasetEntry) -> Path:
    """The folder a committed entry's target resolves to: where its pull landed (:attr:`DatasetEntry.destination`).

    Nothing is fetched here: ``gym dataset validate <entry>`` and ``gym eval run <entry>`` read what
    ``gym dataset pull <entry>`` left, and the manifest check that follows refuses a folder that no longer
    matches that pull. For an entry that declares a source, the folder must hold that pull's record: task folders
    with no ``manifest.toml``, or with one that records another source (``local``, or the other hub fetcher's) or a
    fetch of another reference than the entry declares now (its ``source`` changed since the pull), are
    refused with the pull to run, never run as a local dataset under the entry's name, since nothing then ties them
    to the declared reference (the pull of a package-store entry keeps and records the folders that still match the
    store, and re-records the reference when only that changed; the registry fetch says in its own words what to move
    aside). When the pull lands elsewhere than the entry's folder (``NEMO_GYM_DATASETS_DIR``, or an entry committed
    outside the working root) the copy of the entry's Gym layer beside the tasks is brought up to date, or refused,
    exactly as the pull would (:func:`~nemo_gym.data.tasks.harbor.entries.prepare_destination`), so the two commands never
    disagree about one folder. A folder without a pulled task names the pull to run (or, for an entry that declares
    no source, says the
    task folder path is the target). Tasks are looked for as the loader finds them (:func:`iter_task_folders`:
    nested under group folders too), so a layout the folder's path prepares, the entry's name prepares as well.
    """
    folder = prepare_destination(entry, create=False)
    if folder.is_dir() and iter_task_folders(folder):
        if entry.source is not None:
            _check_fetch_record(entry, folder)
        return folder
    if entry.source is None:
        raise HarborTaskError(
            f"Entry {entry.name} has no task folders in {folder} and declares no [gym] source in "
            f"{entry.folder / DATASET_FILE} to pull; pass the folder that holds its tasks instead"
        )
    raise HarborTaskError(
        f"Entry {entry.name} has no task folders in {folder} yet; run `gym dataset pull {entry.name}` "
        f"to fetch {entry.source}"
    )


def _check_fetch_record(entry: DatasetEntry, folder: Path) -> None:
    """Refuse ``folder``'s task folders as ``entry``'s pull unless its manifest records a fetch of the entry's source.

    The manifest's ``source`` says which fetcher wrote it and its ``ref`` which reference the fetch was made from
    (:func:`~nemo_gym.data.tasks.harbor.hub.declares_recorded_fetch` reads the declaration against it); both are checked
    offline, so an entry whose ``source`` moved to another tag since the pull names the pull instead of running the
    tasks of the tag it had. A manifest that records no reference (written before it was recorded) names the pull
    too, and the pull records it without fetching a folder that still matches.
    """
    try:
        recorded = Manifest.read(folder)
    except ManifestError:
        # Malformed, or written by a newer Gym: the manifest check that follows refuses it in its own words.
        return
    if recorded is None:
        raise HarborTaskError(
            f"Entry {entry.name}'s folder {folder} holds task folders but no fetch record ({MANIFEST_FILE}), so they "
            f"cannot be run as its pull of {entry.source}; run `gym dataset pull {entry.name}` to fetch it"
        )
    expected = PACKAGE_STORE_SOURCE if HubRef.parse(entry.source).is_package else REGISTRY_SOURCE
    if recorded.source != expected:
        raise HarborTaskError(
            f"Entry {entry.name}'s folder {folder} holds task folders whose {MANIFEST_FILE} records source "
            f"{recorded.source!r}, not a fetch of {entry.source} ({expected}); delete, or move aside, the task folders "
            f"and {MANIFEST_FILE} there and run `gym dataset pull {entry.name}`"
        )
    if recorded.ref is None or not declares_recorded_fetch(entry.source, recorded.ref):
        held = (
            f"a fetch of {recorded.ref}" if recorded.ref is not None else "a fetch whose reference it does not record"
        )
        raise HarborTaskError(
            f"Entry {entry.name}'s folder {folder} holds task folders whose {MANIFEST_FILE} records {held}, not of "
            f"{entry.source}, which {entry.folder / DATASET_FILE} declares now; run `gym dataset pull {entry.name}` to "
            f"fetch it (a folder holding another version's tasks is refused there, with what to move aside)"
        )


# How check_manifest's refusal of an interrupted fetch ends (nemo_gym.data.tasks.harbor.manifest).
_FETCH_AGAIN = "run the fetch again"


def with_entry_hint(exc: Exception, entry: DatasetEntry | None, folder: Path) -> Exception:
    """The fetchers' and the manifest check's refusals name the dataset folder and say to delete it, or move it aside,
    and run again. When that folder is a committed entry's own (not the hub's folder, nor the entry's pull elsewhere
    than its folder, under a moved ``NEMO_GYM_DATASETS_DIR`` or for an entry committed outside the working root,
    which hold nothing git tracks), the same refusal says what to delete there: the pulled task folders and
    ``manifest.toml``, not the README, YAML files and ``dataset.toml`` the entry commits, and that another version is
    pulled by changing ``source`` in that ``dataset.toml``. The manifest check's refusal
    of an interrupted fetch (``run the fetch again``) names the pull to run again instead, wherever the folder is:
    the fetch finishes it, and deleting what it landed would throw the partial fetch away. Returns ``exc`` itself for
    every other folder, and when the message does not name the folder."""
    if entry is None or str(folder) not in str(exc):
        return exc
    if str(exc).endswith(_FETCH_AGAIN):
        return type(exc)(f"{str(exc).removesuffix(_FETCH_AGAIN)}run `gym dataset pull {entry.name}` again")
    if folder != entry.folder:
        return exc
    return type(exc)(
        f"{exc}. {folder} is the committed entry {entry.name}'s own folder: delete, or move aside, only the pulled "
        f"task folders and {MANIFEST_FILE} in it; its README, YAML files and {DATASET_FILE} are the entry's and stay "
        f"(to pull another version, change `source` in that {DATASET_FILE})"
    )


@dataclass(frozen=True)
class PulledDataset:
    """What ``gym dataset pull`` fetched: the reference, where it landed and the manifest left there, current."""

    target: str
    plan: PullPlan
    folder: Path
    manifest: Manifest
    # The folder's manifest read the same before the fetch: nothing was downloaded, replaced or rewritten.
    unchanged: bool
    # The hub's own folder for the reference (``terminal-bench-4.0.0/``), still present beside the entry the
    # reference now lands in: a fetch from before the entry declared it, which nothing reads any more.
    superseded: Path | None = None

    @property
    def entry(self) -> str | None:
        return self.plan.entry.name if self.plan.entry is not None else None

    @property
    def task_count(self) -> int:
        return len(self.manifest.tasks)

    def fetched_line(self) -> str:
        where = f" (entry {self.entry})" if self.entry is not None else ""
        return f"Fetched {self.plan.ref} into {self.folder}{where}"

    def superseded_line(self) -> str:
        return (
            f"Note: {self.superseded} holds an earlier fetch of {self.plan.ref}; fetches of it now land in "
            f"{self.folder} and nothing reads the old folder, so it can be moved aside or deleted"
        )

    def text(self) -> str:
        """The command's report: where the dataset landed, how many tasks, its digest and the next command."""
        suffix = ", unchanged since the last pull" if self.unchanged else ""
        next_target = self.entry if self.entry is not None else shlex.quote(str(self.folder))
        lines = [
            self.fetched_line().replace("Fetched", "Pulled", 1),
            f"{self.task_count} task(s), dataset digest {self.manifest.digest} ({self.manifest.source}){suffix}",
        ]
        if self.superseded is not None:
            lines.append(self.superseded_line())
        lines.append(f"Next: gym dataset validate {next_target} --sandbox <provider>")
        return "\n".join(lines)


def pull_dataset(target: str, *, refresh_registry: bool = False) -> PulledDataset:
    """Fetch ``target`` (a ``harbor:`` reference or a committed entry's name) and report where it landed.

    The destination comes from :func:`~nemo_gym.data.tasks.harbor.entries.plan_pull`: the entry that declares the
    reference as its source (its own folder, or ``<datasets dir>/<entry>/`` with its ``dataset.toml`` placed first
    when ``NEMO_GYM_DATASETS_DIR`` or an entry committed outside the working root moved the destination,
    :attr:`~nemo_gym.data.tasks.harbor.entries.DatasetEntry.destination`), else the hub's own folder under the datasets
    dir. The fetch is the one every
    ``gym eval run harbor:...`` makes, so a stale, edited or foreign folder is refused in the same words (a refusal
    naming a committed entry's own folder says what to delete there, :func:`with_entry_hint`); nothing is prepared,
    built or run. The manifest left after the fetch gives the task count and the dataset digest; its Gym-layer
    digests are first brought up to date with the folder (:func:`~nemo_gym.data.tasks.harbor.manifest.refresh_gym_layer`),
    since a fetch that downloads nothing rewrites nothing and would otherwise report the digest of a ``dataset.toml``
    that changed since the last pull, which the next prepare would then rewrite. ``unchanged`` compares the manifest
    on disk before anything was touched with the one reported; a registry reference whose version the registry picks
    is resolved first (:func:`~nemo_gym.data.tasks.harbor.hub.resolved_folder`) so that folder is known. When the Gym
    layer's digests moved while the task record stayed (the entry's ``dataset.toml`` changed, or one written by hand
    into a hub folder), the rewrite is announced in the manifest check's words whichever step applied it: the
    refresh above, or the fetch itself, which rewrites the manifest without a word when every folder is in place
    (the package store's does). A hub folder the reference landed in before an entry declared it
    (``terminal-bench-4.0.0/`` beside ``terminal_bench_4/``) is left alone and named in the report, since nothing
    reads it any more. ``refresh_registry`` downloads the registry again instead of reading
    ``.harbor/registry.json``; it is :func:`prepare_target`'s pass-through, and deleting that cache file does the
    same for the command.
    """
    plan = plan_pull(target)
    if plan is None:
        raise HubError(
            f"{target!r} is neither a `harbor:` reference nor a committed entry under environments/harbor/; "
            "pass `harbor:<org>/<name>[@<tag> | @sha256:<digest>]`, `harbor:<dataset>[@<version>]` or an entry name"
        )
    hub_folder = expected_folder(plan.ref)
    if hub_folder is None:
        # The registry picks the version: resolve it now, against the cache the fetch reads (refreshed here when
        # asked, once), so the folder's manifest can be read before the fetch.
        hub_folder = resolved_folder(plan.ref, refresh_registry=refresh_registry)
        refresh_registry = False
    target_folder = plan.folder if plan.folder is not None else hub_folder
    before = _manifest_before(target_folder)
    # prepare_destination announces the refresh it makes itself; the fetch is measured from what it found.
    folder = prepare_destination(plan.entry) if plan.entry is not None else None
    staged = _manifest_before(target_folder)
    try:
        fetched = fetch_ref(plan.ref, folder=folder, refresh_registry=refresh_registry)
    except (HubError, ManifestError) as exc:
        raise with_entry_hint(exc, plan.entry, folder) from exc
    landed = _manifest_before(fetched)
    manifest = refresh_gym_layer(fetched)
    if manifest is None:
        raise HubError(f"{fetched} has no {MANIFEST_FILE} after the fetch; run the pull again")
    if (
        staged is not None
        and landed is not None
        and landed.text() == manifest.text()
        and staged.digest != landed.digest
        and (staged.source, staged.tasks) == (landed.source, landed.tasks)
    ):
        # The fetch rewrote the manifest with the same task record and the digest moved: only the Gym layer changed,
        # and the refresh above found nothing left to do, so it is announced here (a rewrite that only re-recorded
        # the reference moves no digest and announces nothing: the pull's report names the reference).
        report_rewrite(fetched, staged, landed, gym_layer_change(staged, landed))
    superseded = hub_folder if plan.entry is not None and hub_folder.is_dir() else None
    return PulledDataset(
        target=target,
        plan=plan,
        folder=fetched,
        manifest=manifest,
        unchanged=before is not None and before.text() == manifest.text(),
        superseded=superseded if superseded != fetched else None,
    )


def _manifest_before(folder: Path | None) -> Manifest | None:
    """The manifest in ``folder`` as it stands, or ``None``; the fetch itself reports an unreadable one."""
    if folder is None or not folder.is_dir():
        return None
    try:
        return Manifest.read(folder)
    except ManifestError:
        return None


def pull_target(args: argparse.Namespace, overrides: list[str]) -> None:
    """Entry point for ``gym dataset pull <target>``."""
    if overrides:
        args._parser.error(f"`gym dataset pull` takes no configuration overrides: {' '.join(overrides)}")
    try:
        pulled = pull_dataset(args.target)
    except (HubError, ManifestError, HarborTaskError, ValueError, OSError) as exc:
        args._parser.error(str(exc))
    print(pulled.text())


def _dataset_label(folder: Path, dataset_root: Path) -> str:
    """The dataset label the rows of ``folder`` carry as ``task_source``.

    A dataset folder target is labelled by its own name, the taskset. A single task folder target is labelled by
    its parent's name when the parent is a dataset: it holds a ``dataset.toml`` or a ``manifest.toml``, so the
    table, image records and digests the preparation uses are the parent's, and two single-task runs of one
    dataset carry one label. A task folder whose parent holds neither is a standalone task (the parent is only
    the directory that happens to hold it: a scratch folder, a user's home) and is labelled by its own name, as a
    hand-built taskset is, so two unrelated task folders prepared from one parent do not share a label.
    """
    if folder == dataset_root:
        return dataset_root.name
    if (dataset_root / DATASET_FILE).is_file() or (dataset_root / MANIFEST_FILE).is_file():
        return dataset_root.name
    return folder.name


def _readable_dataset_config(dataset_root: Path) -> GymDatasetConfig | None:
    """The dataset's ``[gym]`` table, or ``None`` when ``dataset.toml`` does not parse (the loader reports that)."""
    try:
        return read_dataset_config(dataset_root)
    except ValueError:
        return None


def refuse_example_dataset(dataset: GymDatasetConfig) -> None:
    """Refuse a dataset whose ``[gym] type`` is ``example``: that type marks committed smoke-test samples, which
    no split runs.

    ``prepare_target`` raises it as soon as ``dataset.toml`` is read, before any manifest check, image record,
    build or rows file; ``build_run`` raises it again as a backstop for a hand-built :class:`PreparedTaskset`.
    """
    if dataset.effective_type != "example":
        return
    raise HarborTaskError(
        f'{dataset.path or DATASET_FILE} [gym] type = "example" marks smoke-test samples, which '
        "`gym eval run` and `gym dataset validate` do not run; set type to benchmark, validation or train"
    )


def refuse_disallowed_agent(dataset: GymDatasetConfig, agent: str) -> None:
    """Refuse a harness the dataset's ``[gym] allowed_agents`` does not admit, naming the harness and the list.

    Raised before any fetch result is built on, any image recorded or built, or any server or sandbox started.
    """
    if dataset.admits(agent):
        return
    admitted = ", ".join(dataset.allowed_agents or ())
    raise ValueError(
        f"{dataset.path or DATASET_FILE} [gym] allowed_agents admits {admitted}, not `--agent {agent}`. "
        f"Run it with one of those harnesses, or add {agent!r} to allowed_agents in the dataset."
    )


def run_images(
    tasks: list[HarborTask], image_configs: Mapping[str, Any], *, overlay: HarborComposeOverlay | None = None
) -> tuple[str, ...]:
    """Every distinct image a run of ``tasks`` starts, sorted (the images of ``run_image_pins``)."""
    pins = run_image_pins(tasks, image_configs, overlay=overlay)
    return tuple(sorted({image for roles in pins.values() for image in roles.values()}))


def run_image_pins(
    tasks: list[HarborTask], image_configs: Mapping[str, Any], *, overlay: HarborComposeOverlay | None = None
) -> dict[str, dict[str, str]]:
    """The image each task starts, by task id and role: the task's image (``task``), its separate verifier's
    (``verifier``, ``[verifier.environment].docker_image`` as ``verifier.environment``), each step's separate
    verifier's (``steps.<name>.verifier``) and every Compose service's (``services.<name>``, the job-level
    ``overlay``'s services included), the last as the recorded configuration pins it (``compose-images.json``, what
    ``resolve_compose`` hands the sandbox), else as written when it has no record."""
    pins, _ = _run_image_pins_and_references(tasks, image_configs, overlay=overlay)
    return pins


def _run_image_pins_and_references(
    tasks: list[HarborTask], image_configs: Mapping[str, Any], *, overlay: HarborComposeOverlay | None
) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]]]:
    """Return the pull targets and the original references used to look up each role's launch configuration."""
    pins: dict[str, dict[str, str]] = {}
    references: dict[str, dict[str, str]] = {}
    for task in tasks:
        roles: dict[str, str] = {}
        if task.image:
            roles["task"] = task.image
        if task.verifier_image:
            # The separate verifier's sandbox starts this image: the one prepare built from tests/Dockerfile
            # (recorded under the tests/ digest, never a Compose service, so nothing below would name it) or the
            # declared one, which the check below names too (HarborTask.verifier_image covers both).
            roles["verifier"] = task.verifier_image
        for turn in task.turns:
            # A step that verifies separately starts its own verifier image (the server runs the turn with it in
            # place of the task's, `_turn_task`): a declared [steps.verifier.environment].docker_image, the task's
            # declared one, or the tests/ build the task's own shared verifier never asked for. A shared step, or a
            # separate one that inherits the task image, has none.
            if turn.verifier_image:
                roles[f"steps.{turn.name}.verifier"] = turn.verifier_image
        verifier_environment = task.config.verifier.environment
        if (
            not task.config.is_shared_verifier
            and verifier_environment is not None
            and verifier_environment.docker_image
        ):
            roles["verifier.environment"] = verifier_environment.docker_image
        references[task.task_id] = roles.copy()
        if task.image_record_ref:
            references[task.task_id]["task"] = task.image_record_ref
        document = load_compose_document(task, overlay=overlay)
        services = dict((document or {}).get("services") or {})
        if document is not None:
            # A `main` that names no image starts the task's, pinned like any service (resolve_compose).
            services["main"] = {"image": task.image, **(services.get("main") or {})}
        for name, service in services.items():
            reference = (service or {}).get("image")
            if reference:
                # resolve_compose looks up the original reference. Different tags can share one index pin.
                references[task.task_id][f"services.{name}"] = reference
                record = image_configs.get(reference)
                roles[f"services.{name}"] = (
                    str(record.get("image") or reference) if isinstance(record, dict) else reference
                )
        pins[task.task_id] = roles
    return pins, references


# The task fields the loader resolves from the records next to the tasks, beside task.toml's own settings: the
# Dockerfile's WORKDIR, ENV and USER against its base image's recorded configuration, and what Docker starts the
# image with (entrypoint, healthcheck, shell).
LAUNCH_FIELDS = (
    "workdir",
    "env",
    "user",
    "sandbox_user",
    "overlay",
    "overlay_workdirs",
    "entrypoint",
    "entrypoint_user",
    "entrypoint_workdir",
    "image_shell",
    "image_healthcheck",
)


def run_image_identities(
    tasks: list[HarborTask],
    image_configs: Mapping[str, Any],
    references: Mapping[str, Mapping[str, str]],
    *,
    built_images: Collection[str],
) -> dict[str, dict[str, Any]] | None:
    """What each task starts with beyond the pull targets of :func:`run_image_pins`, which no task
    digest covers because it comes from the records next to the tasks (``compose-images.json``,
    ``built-images.json``), and a new checkout resolves them again: by task id, the settings the task resolved from
    them (``launch``, :data:`LAUNCH_FIELDS`) and, by role, the final record for each original image reference
    (``records``: its ``config_digest`` and configuration).

    ``None`` when the identity of an image prepare built (``built_images``) is not established: a tag without a
    registry digest whose record names no ``config_digest``. A resume then refuses a moved folder.
    """
    identities: dict[str, dict[str, Any]] = {}
    for task in tasks:
        launch: dict[str, Any] = {name: getattr(task, name) for name in LAUNCH_FIELDS}
        # Discovery precedes Compose recording. The server loads verifier and step images from the final records.
        records: dict[str, dict[str, Any]] = {}
        for role, image in references[task.task_id].items():
            record = image_configs.get(image)
            config_digest = record.get("config_digest") if isinstance(record, dict) else None
            if image in built_images and "@" not in image and not config_digest:
                return None
            if isinstance(record, dict):
                records[role] = {"config_digest": config_digest, "config": record.get("config")}
        # Plain JSON (the dataclass fields as mappings), as the run config's digest hashes it.
        identities[task.task_id] = json.loads(json.dumps({"launch": launch, "records": records}, default=asdict))
    return identities


def _listed(reasons: Mapping[str, object]) -> str:
    """``reasons`` (task id to why it was left out) as indented lines; a reason that starts with its task id says it once."""
    return "".join(f"\n  {task_id}: {str(reason).removeprefix(f'{task_id}: ')}" for task_id, reason in reasons.items())


def _no_runnable_task(folder: Path, errors: Mapping[str, object]) -> ValueError:
    """The error of a preparation that keeps no task, listing every task left out and why."""
    return ValueError(f"No runnable task left in {folder}" + (f"; left out:{_listed(errors)}" if errors else ""))


def _dataset_identity(
    folder: Path,
    loaded: list[HarborTask],
    checked: Manifest | None,
    digests: dict[str, str],
    *,
    parent: Manifest | None = None,
) -> Manifest:
    """The dataset's manifest, reconciled with the loaded tasks' folder digests.

    A folder of task folders carries ``manifest.toml``, reconciled by ``check_manifest`` before the
    builds (``checked``, with the folder ``digests`` it hashed). The loader hashed the folders that loaded
    again, with the same function (``HarborTask.folder_digest``); a digest that differs means a folder
    changed under the preparation, so the manifest is reconciled once more with the loader's digests (and
    a fetched dataset refused). The manifest records folder digests only: ``HarborTask.digest``, the one
    rows carry, also folds in the ``dataset.toml`` settings, which the manifest covers once through
    ``dataset_toml_digest``, so a settings edit changes the dataset digest but is not a task file edit.
    A single task folder names no dataset folder of its own (its parent is whatever holds it), so its
    identity is computed in memory over that one task, with the ``dataset.toml`` beside it, and nothing
    is written (``checked`` is ``None`` exactly then). When a fetched dataset's check reaches the task (its
    manifest is the nearest fetched one within discovery range, wherever under that folder the task sits),
    ``parent`` is that manifest, which ``check_task_manifest`` held the folder to before the builds: the identity
    is that same in-memory one with the fetch's source instead of ``local`` (still over the ``dataset.toml`` beside
    the task: the manifest holds the task's content, not the settings a nested task is prepared with), and a
    folder that changed under the preparation is held to the manifest once more with the loader's digest, as a
    dataset folder is.
    """
    if parent is not None:
        hashed = {task.task_id: task.folder_digest for task in loaded}
        if any(digests.get(name) != digest for name, digest in hashed.items()):
            check_task_manifest(folder, digests=hashed)
        return replace(_dataset_identity(folder, loaded, None, digests), source=parent.source)
    if checked is None:
        hashed = {task.task_id: task.folder_digest for task in loaded}
        toml_digest = dataset_toml_digest(folder.parent)
        files_digest = dataset_files_digest(folder.parent)
        return Manifest(
            source=LOCAL_SOURCE,
            digest=dataset_digest(hashed, toml_digest, files_digest),
            dataset_toml_digest=toml_digest,
            tasks={name: {"digest": digest} for name, digest in hashed.items()},
            dataset_files_digest=files_digest,
        )
    if all(digests.get(task.task_id) == task.folder_digest for task in loaded):
        return checked
    return check_manifest(folder, digests={task.task_id: task.folder_digest for task in loaded})


def _check_dataset_task_keys(folder: Path, loaded: list[HarborTask], errors: dict[str, HarborTaskError]) -> None:
    """Refuse a ``[gym.tasks."<id>"]`` table that names no task folder: a misspelt id would otherwise apply to nothing.

    A target that is itself a task folder is prepared without its siblings, so the check is skipped for it.
    """
    if is_task_folder(folder):
        return
    try:
        dataset = read_dataset_config(folder)
    except ValueError:
        return  # already reported per task by the loader
    unknown = set(dataset.tasks) - {task.task_id for task in loaded} - set(errors)
    if unknown:
        raise ValueError(f"{folder / DATASET_FILE} [gym.tasks] names unknown tasks: {sorted(unknown)}")


def runs_in_sandbox(impl_name: str, impl_config: Any) -> bool:
    """Whether the harness behind ``impl_name`` calls the model server from inside the task sandbox.

    The harness says so itself: ``calls_model_from_sandbox = True`` on the agent class its entrypoint runs, read
    from the entrypoint source (no agent module is imported here), or ``sandbox_model_base_url`` in its config.
    """
    from nemo_gym.server_runtime.entrypoint_flags import entrypoint_class_flag

    config = impl_config if isinstance(impl_config, dict) else {}
    if SANDBOX_MODEL_BASE_URL_KEY in config:
        return True
    entrypoint = config.get("entrypoint") or "app.py"
    for root in component_search_roots():
        path = root / "responses_api_agents" / impl_name / entrypoint
        if path.is_file():
            return entrypoint_class_flag(path, CALLS_MODEL_FROM_SANDBOX_KEY) is True
    return False


def declares_config_field(impl_name: str, impl_config: Any, field: str) -> bool:
    """Whether a class in the harness's entrypoint declares ``field`` (``field: int = ...``), read from source."""
    import ast

    config = impl_config if isinstance(impl_config, dict) else {}
    entrypoint = config.get("entrypoint") or "app.py"
    for root in component_search_roots():
        path = root / "responses_api_agents" / impl_name / entrypoint
        if not path.is_file():
            continue
        try:
            tree = ast.parse(path.read_text())
        except (OSError, SyntaxError, UnicodeDecodeError):
            return False
        return any(
            isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name) and item.target.id == field
            for node in tree.body
            if isinstance(node, ast.ClassDef)
            for item in node.body
        )
    return False


def harness_output_limit(overrides: list[str], agent: AgentSelection) -> int | None:
    """The ``--max-output-tokens`` value for the harness's own limit, or ``None`` when the command sets none.

    Raises ``ValueError`` for a value that is not a positive integer, or for a harness with no such setting. The
    command line merges the last override of a key last, and puts a flag's translation before the raw overrides, so
    the effective limit is the last one given.
    """
    value = _override_value(list(reversed(overrides)), MAX_OUTPUT_TOKENS_OVERRIDE)
    if value is None or agent.impl_name == ORACLE_AGENT:
        return None
    try:
        limit = int(value)
    except ValueError:
        limit = 0
    if limit <= 0:
        raise ValueError(f"--max-output-tokens must be a positive integer; got {value!r}")
    if not agent.has_output_limit:
        raise ValueError(
            f"--max-output-tokens: {agent.impl_name} has no `{HARNESS_OUTPUT_LIMIT_FIELD}` setting, so its "
            "output limit cannot be set for a task-folder run; set the limit in the harness's own config"
        )
    return limit


def select_tasks(
    tasks: list[HarborTask], exclude: list[str], only: list[str] | None = None
) -> tuple[list[HarborTask], list[tuple[str, str]]]:
    """Split tasks into the ones to run and ``(task_id, reason)`` pairs left out."""
    kept: list[HarborTask] = []
    skipped: list[tuple[str, str]] = []
    for task in tasks:
        reason = selection_reason(task.task_id, exclude, only)
        if reason is None:
            kept.append(task)
        else:
            skipped.append((task.task_id, reason))
    return kept, skipped


def selection_reason(task_id: str, exclude: list[str], only: list[str] | None = None) -> str | None:
    """Why ``--only-tasks``/``--exclude-tasks`` leave ``task_id`` out, or ``None`` when they keep it."""
    if only and not any(fnmatch.fnmatchcase(task_id, pattern) for pattern in only):
        return "not in --only-tasks"
    pattern = next((pattern for pattern in exclude if fnmatch.fnmatchcase(task_id, pattern)), None)
    if pattern is not None:
        return f"excluded by --exclude-tasks {pattern!r}"
    return None


def resolve_agent(agent: str) -> AgentSelection:
    """Map ``--agent NAME[/FLAVOR]`` to ``responses_api_agents/<NAME>/configs/<FLAVOR>.yaml``.

    ``NAME`` may omit a trailing ``_agent`` or ``_sandboxed_agent`` (``simple`` selects ``simple_agent``).
    A short name that matches two harnesses, such as ``hermes`` (``hermes_agent`` and
    ``hermes_sandboxed_agent``) or ``terminus_2``, is refused with both full names, so a run never
    lands on the wrong harness by default.
    """
    name, _, flavor = agent.partition("/")
    candidates = [name] if name.endswith("_agent") else [name, f"{name}_agent", f"{name}_sandboxed_agent"]
    matches: list[Path] = []
    for root in component_search_roots():
        for folder_name in candidates:
            path = root / "responses_api_agents" / folder_name / "configs" / f"{flavor or folder_name}.yaml"
            if path.is_file() and path.resolve() not in matches:
                matches.append(path.resolve())
    if not matches:
        raise ValueError(f"No agent config found for `--agent {agent}` (looked for {' or '.join(candidates)})")
    folders = {path.parents[1].name for path in matches}
    if len(folders) > 1:
        options = " or ".join(f"`--agent {folder}`" for folder in sorted(folders))
        raise ValueError(f"`--agent {agent}` is ambiguous; use {options}")
    path = matches[0]
    config = yaml.safe_load(path.read_text()) or {}
    instances = [key for key, value in config.items() if isinstance(value, dict)]
    if len(instances) != 1 or "responses_api_agents" not in config[instances[0]]:
        raise ValueError(f"{path} must define exactly one responses_api_agents instance")
    impls_config = config[instances[0]]["responses_api_agents"]
    impls = list(impls_config)
    if len(impls) != 1:
        raise ValueError(f"{path} must define exactly one agent implementation")
    return AgentSelection(
        config_path=path,
        instance_name=instances[0],
        impl_name=impls[0],
        runs_in_sandbox=runs_in_sandbox(impls[0], impls_config[impls[0]]),
        has_output_limit=declares_config_field(impls[0], impls_config[impls[0]], HARNESS_OUTPUT_LIMIT_FIELD),
    )


def _includes_set_harbor_target(path: Path) -> bool:
    """Whether a config that does not set ``harbor_target`` itself includes one that does. A config whose includes
    cannot be loaded counts as not, so the composed-server path reports it as before."""
    from nemo_gym.config.config_types import ConfigError
    from nemo_gym.config.global_config import GlobalConfigDictParser

    try:
        _, closure = GlobalConfigDictParser().load_extra_config_paths([str(path.resolve())])
    except (ConfigError, OSError, yaml.YAMLError):
        return False
    return any(HARBOR_TARGET_KEY in entry for entry in closure)


@dataclass(frozen=True)
class HarborBenchmark:
    """A benchmark config backed by a Harbor target: ``gym eval run --benchmark`` runs ``target`` with ``agent``."""

    config_path: Path
    target: str
    agent: AgentSelection


def harbor_benchmark(config_path: str | Path) -> HarborBenchmark | None:
    """Read a benchmark config's ``harbor_target``; ``None`` for a benchmark that composes its own servers.

    A Harbor-backed benchmark config names its target (a task folder, a committed entry such as
    ``terminal_bench_4``, or a ``harbor:`` reference) and, with the configs its ``config_paths`` include, defines
    exactly one agent instance: the harness the benchmark runs by default, with its benchmark settings. The run
    config's agent inherits that instance, as it inherits the shipped config ``--agent`` names, so the instance
    is defined directly (an ``_inherit_from`` instance is refused: the run's agent would inherit an unresolved
    source). The other top-level keys of the file and the configs it includes are the agent's
    ``benchmark_settings``, such as the shipped ``harbor_environment_server`` instance's settings, which also apply
    to a harness ``--agent-type`` swaps in; keys only a config that defines the agent instance contributes (the
    harness's shipped config, not an included Harbor-backed benchmark) stay with that harness. Another resources or environment server instance, in the file
    or any config it includes, would start beside the taskset's and is refused. ``harbor_target`` is read from the
    file itself: a config whose includes set it but which does not is refused, so a variant of a Harbor-backed
    preset repeats it rather than falling through to the composed-server path.
    """
    from omegaconf import OmegaConf

    from nemo_gym.config.global_config import (
        CONFIG_PATHS_KEY_NAME,
        INHERIT_FROM_KEY_NAME,
        ConfigPathNotFoundError,
        GlobalConfigDictParser,
    )

    path = Path(config_path)
    config = yaml.safe_load(path.read_text()) or {}
    if not isinstance(config, dict):
        return None
    if HARBOR_TARGET_KEY not in config:
        if config.get(CONFIG_PATHS_KEY_NAME) and _includes_set_harbor_target(path):
            raise ValueError(
                f"{path} includes a config that sets `{HARBOR_TARGET_KEY}`, but does not set it itself; set "
                f"`{HARBOR_TARGET_KEY}` in the benchmark file itself (a variant of a Harbor-backed preset repeats it)"
            )
        return None
    target = config[HARBOR_TARGET_KEY]
    if not isinstance(target, str) or not target.strip():
        raise ValueError(f"{path}: `{HARBOR_TARGET_KEY}` must name a Harbor task folder, entry or reference")
    # The file with every config it includes, merged as the run merges them (an includer wins), unresolved.
    try:
        _, closure = GlobalConfigDictParser().load_extra_config_paths([str(path.resolve())])
    except ConfigPathNotFoundError as error:
        raise ValueError(f"{path}: {error}") from error
    effective = OmegaConf.to_container(OmegaConf.merge(*closure), resolve=False)
    # The file is merged last (an includer follows everything it pulled in).
    included = [OmegaConf.to_container(entry, resolve=False) for entry in closure[:-1]]
    agents = [name for name, value in effective.items() if isinstance(value, dict) and "responses_api_agents" in value]
    if len(agents) != 1:
        raise ValueError(
            f"{path} sets `{HARBOR_TARGET_KEY}`, so it and the configs it includes must define exactly one "
            f"responses_api_agents instance (the harness the benchmark runs); found {len(agents)}"
        )
    servers = [
        name
        for name, value in effective.items()
        if isinstance(value, dict)
        and name != ENVIRONMENT_SERVER_INSTANCE
        and any(key in value for key in ("resources_servers", "environment_servers"))
    ]
    if servers:
        raise ValueError(
            f"{path} sets `{HARBOR_TARGET_KEY}`: the run composes the Harbor environment server, so it and the "
            f"configs it includes cannot define {', '.join(servers)}"
        )
    instance = effective[agents[0]]
    if INHERIT_FROM_KEY_NAME in instance:
        raise ValueError(
            f"{path}: the agent instance `{agents[0]}` sets `{INHERIT_FROM_KEY_NAME}`; define it directly instead "
            "(include the harness's shipped config and set its settings under the shipped instance name)"
        )
    impls = instance["responses_api_agents"]
    if not isinstance(impls, dict) or len(impls) != 1:
        raise ValueError(f"{path} must define exactly one agent implementation under {agents[0]}")
    impl_name, impl_config = next(iter(impls.items()))
    server_settings = effective.get(ENVIRONMENT_SERVER_INSTANCE)
    if server_settings is not None and not isinstance(server_settings, dict):
        raise ValueError(f"{path}: `{ENVIRONMENT_SERVER_INSTANCE}` must be a mapping of the server's settings")
    # A key only the harness's shipped config sets (a config that also defines the agent instance) is the harness's,
    # not the benchmark's; every other key, from the file or an include, travels with whichever harness runs. An
    # included Harbor-backed benchmark (it sets `harbor_target`) also defines the agent, but its settings are the
    # benchmark's: a variant that includes a preset keeps the preset's server settings.
    harnesses = [entry for entry in included if agents[0] in entry and HARBOR_TARGET_KEY not in entry]
    benchmark_sources = [
        config,
        *(entry for entry in included if agents[0] not in entry or HARBOR_TARGET_KEY in entry),
    ]
    harness_only = {
        key for entry in harnesses for key in entry if not any(key in source for source in benchmark_sources)
    }
    settings = {
        key: value
        for key, value in effective.items()
        if key not in (HARBOR_TARGET_KEY, CONFIG_PATHS_KEY_NAME, agents[0]) and key not in harness_only
    }
    return HarborBenchmark(
        config_path=path.resolve(),
        target=target.strip(),
        agent=AgentSelection(
            config_path=path.resolve(),
            instance_name=agents[0],
            impl_name=impl_name,
            runs_in_sandbox=runs_in_sandbox(impl_name, impl_config),
            has_output_limit=declares_config_field(impl_name, impl_config, HARNESS_OUTPUT_LIMIT_FIELD),
            benchmark_settings=settings or None,
        ),
    )


def resolve_sandbox_config(provider: str) -> Path:
    relative = SANDBOX_PROVIDER_CONFIG.format(provider=provider)
    for root in component_search_roots():
        path = root / relative
        if path.is_file():
            return path.resolve()
    raise ValueError(f"No sandbox provider config found for `--sandbox {provider}` (expected {relative})")


def _config_path(relative: str) -> Path:
    for root in component_search_roots():
        path = root / relative
        if path.is_file():
            return path.resolve()
    raise ValueError(f"Missing built-in config {relative}")


def _has_override(overrides: list[str], key: str) -> bool:
    return _override_value(overrides, key) is not None


def output_root_from_overrides(overrides: list[str]) -> Path:
    """Where a task TARGET's output goes: ``+harbor_output_root=...`` when the command sets it, else ``results/harbor``.

    Read as the other settings the command names are (:func:`_block_from_overrides`), so a Hydra-quoted value
    (``'/tmp/prepared rows'``) is the path it spells and not a name that includes its quotes.
    """
    value = _block_from_overrides(overrides, HARBOR_OUTPUT_ROOT_KEY)
    if value is None or value == "":
        return DEFAULT_OUTPUT_ROOT
    if not isinstance(value, str):
        raise ValueError(f"`{HARBOR_OUTPUT_ROOT_KEY}` must be a path string")
    return Path(value)


def _override_value(overrides: list[str], key: str) -> str | None:
    for token in overrides:
        name, _, value = token.lstrip("+").partition("=")
        if name == key:
            return value
    return None


def build_run(
    prepared: PreparedTaskset,
    agent: AgentSelection,
    *,
    sandbox: str | None,
    overrides: list[str],
    benchmark_run: bool = False,
) -> tuple[Path, list[str]]:
    """Write ``run_config.yaml`` and return it with the Hydra overrides for collection.

    The files and their order are :func:`write_run_configs`'; this adds the command-line overrides and the split.

    The dataset's ``[gym]`` table sets the run's defaults: the split the collector runs is the entry's
    ``type`` (``+split=`` on the command line still wins), and the run config's top-level ``num_repeats``
    is ``[gym.defaults].num_repeats``, below every config file and command-line override, so
    ``+num_repeats=`` replaces it. The count lives at the run level and not in the entry: collate would
    duplicate rows by an entry count and the collector would multiply on top, and the metrics sidecar
    beside the rows records the entry, so a moving entry count would conflict run to run. The oracle's
    validation run is not an evaluation: ``validate_target`` adds ``+num_repeats=1`` unless the command
    line sets a count, so each reference solution plays once. An ``example`` dataset is refused here again
    (:func:`refuse_example_dataset`; ``prepare_target`` refused it before anything was written), so a hand-built
    taskset of smoke-test samples does not run either.

    The entry carries the dataset's ``allowed_agents``, and the collector's pairing guard checks the agent
    block's harness against it at dispatch. The oracle plays the reference solution, not a model, and is
    always admitted (``prepare_target`` checks no agent for it), so its run config carries the entry without
    the list: the list speaks of model harnesses, and the guard would otherwise refuse the validation run.

    A task-folder run on a laptop also falls back to the default route's address for the model server
    (``absolute_ip_route_fallback``) and asks for a harness's configuration refusals
    (``forward_configuration_refusals``). A Harbor-backed ``--benchmark`` run (``benchmark_run``) sets neither and
    behaves as any other benchmark run; a run ``gym eval submit`` sends to a cluster turns both off on its command line
    (``render_target_args``).
    """
    output_limit = harness_output_limit(overrides, agent)
    config_path, config_paths = write_run_configs(
        prepared, agent, sandbox=sandbox, benchmark_run=benchmark_run, output_limit=output_limit
    )
    split = prepared.dataset.effective_type
    # Later config files win: explicit user overlays must follow component/provider defaults.
    tokens = [f"+config_paths=[{','.join(json.dumps(str(path), ensure_ascii=False) for path in config_paths)}]"]
    if output_limit is not None:
        # A config-file overlay loads after the generated YAML above and would replace the limit there; a command-line
        # override is merged last, so the requested limit wins over an overlay's value. It comes before the raw
        # overrides below, as every translated flag does, so an explicit override of the generated agent's own limit
        # still wins over the flag.
        tokens.append(
            f"++{agent_instance(prepared.taskset)}.responses_api_agents.{agent.impl_name}."
            f"{HARNESS_OUTPUT_LIMIT_FIELD}={output_limit}"
        )
    # The output root was read above (`output_root_from_overrides`); it is not a run setting. The harness got the
    # output limit above; the collector refuses request overrides for task rows.
    tokens += [
        token
        for token in overrides
        if not token.startswith("+agent_name=")
        and token.lstrip("+").partition("=")[0] not in (HARBOR_OUTPUT_ROOT_KEY, MAX_OUTPUT_TOKENS_OVERRIDE)
    ]
    if not _has_override(tokens, "split"):
        tokens.append(f"+split={split}")
    return config_path, tokens


def write_run_configs(
    prepared: PreparedTaskset,
    agent: AgentSelection,
    *,
    sandbox: str | None,
    benchmark_run: bool,
    output_limit: int | None = None,
) -> tuple[Path, list[Path]]:
    """Write the run config (and the benchmark settings file, when the agent has some) of a prepared taskset.

    Returns the run config's path and the configuration files that start the run, in the order they merge: the
    run config, the agent's config, the Harbor environment server's, the sandbox provider's when ``sandbox`` is
    given, and the benchmark settings. Later files win. See :func:`build_run` for what the run config holds,
    `benchmark_run` included; `output_limit` is the harness's output limit the command line asked for, if any.
    """
    refuse_example_dataset(prepared.dataset)
    dataset = prepared.dataset
    if agent.impl_name == ORACLE_AGENT and dataset.allowed_agents is not None:
        dataset = dataset.model_copy(update={"allowed_agents": None})
    agent_overrides = dict(AGENT_OVERRIDES.get(agent.impl_name) or {})
    if output_limit is not None:
        agent_overrides[HARNESS_OUTPUT_LIMIT_FIELD] = output_limit
    config = run_config(
        taskset=prepared.taskset,
        folder=prepared.folder,
        tasks=prepared.tasks,
        rows_path=prepared.rows_path,
        agent_instance_name=agent.instance_name,
        agent_impl=agent.impl_name,
        agent_overrides=agent_overrides or None,
        dataset_digest=prepared.dataset_digest,
        dataset_toml_digest=prepared.dataset_toml_digest,
        dataset=dataset,
        # Without the identity of every image the run config records no images digest, so a moved folder refuses.
        image_pins=prepared.image_pins if prepared.image_identities is not None else None,
        image_identities=prepared.image_identities,
    )
    # Defaults belong below explicit config files and command-line overrides.
    config["output_jsonl_fpath"] = str(prepared.output_dir / "rollouts.jsonl")
    config["num_repeats"] = prepared.dataset.defaults.num_repeats
    if agent.runs_in_sandbox:
        config[USE_ABSOLUTE_IP_KEY] = True
        config[ABSOLUTE_IP_SERVER_TYPES_KEY] = list(SANDBOX_REACHABLE_SERVER_TYPES)
        if not benchmark_run:
            config[ABSOLUTE_IP_ROUTE_FALLBACK_KEY_NAME] = True
    if not benchmark_run and agent.impl_name in CONFIGURATION_REFUSAL_HARNESSES:
        config[FORWARD_CONFIGURATION_REFUSALS_KEY_NAME] = True
    # One file per agent, so a validate and an eval run on the same taskset do not overwrite each other.
    config_path = prepared.output_dir / f"run_config_{agent.instance_name}.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))

    config_paths = [config_path.resolve(), agent.config_path, _config_path(ENVIRONMENT_SERVER_CONFIG)]
    if sandbox is not None:
        config_paths.append(resolve_sandbox_config(sandbox))
    if agent.benchmark_settings:
        # The server's and the provider's own configs follow the agent's and would override a benchmark's settings
        # for them; a swapped-in harness's config does not carry them at all.
        settings_path = prepared.output_dir / f"benchmark_settings_{agent.instance_name}.yaml"
        settings_path.write_text(yaml.safe_dump(agent.benchmark_settings, sort_keys=False))
        config_paths.append(settings_path.resolve())
    return config_path, config_paths


# Names that moved to other modules stay importable from here until their removal release; see nemo_gym/_moved_paths.py.
__getattr__ = moved_names_getattr(__name__)
