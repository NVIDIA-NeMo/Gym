# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Terminal-Bench-Science on the pinned Harbor-package runtime shared with TB4."""

import json
import shlex
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import yaml
from fastapi import HTTPException
from omegaconf import OmegaConf

from benchmarks.terminal_bench_science import prepare as preparation
from nemo_gym.client import SESSION_ID_KEY, ServerClient
from nemo_gym.config import ROLLOUT_INDEX_KEY_NAME, TASK_INDEX_KEY_NAME, AggregateMetricsRequest, global_config
from nemo_gym.core import NeMoGymResponse
from nemo_gym.data import TaskDataValidator, load_task_data_schema
from nemo_gym.sandbox import (
    AsyncSandboxCompose,
    OpenSandboxProvider,
    SandboxExecResult,
    create_provider,
    resolve_provider_config,
)
from resources_servers.terminal_bench_4 import environment as environment_module
from resources_servers.terminal_bench_4 import shared_logs as shared_logs_module
from resources_servers.terminal_bench_4.app import TerminalBench4Config, TerminalBench4ResourcesServer
from resources_servers.terminal_bench_4.compose_config import prebuilt_compose, resolve_compose
from resources_servers.terminal_bench_4.environment import Environment
from resources_servers.terminal_bench_4.models import (
    AgentTermination,
    SandboxedVerifyRequest,
    SeedSessionResponse,
    TerminalBench4RunRequest,
)
from resources_servers.terminal_bench_4.shared_logs import SharedLogs
from resources_servers.terminal_bench_4.task import TaskSettings


SERVER_DIR = Path(__file__).resolve().parents[1]
REPOSITORY = SERVER_DIR.parents[1]
BENCHMARK_DIR = preparation.BENCHMARK_DIR
# Harbor registry terminal-bench-science/terminal-bench-science@v0.1 (also tagged 0.1.0), revision 10.
DATASET_REF = "sha256:91531bf50016a7c64f6cc60794a17c64c6b2c14858a8ae0de39ca16f2abd611a"
DOMAIN_COUNTS = {
    "life-sciences": 19,
    "physical-sciences": 17,
    "earth-sciences": 8,
    "mathematical-sciences": 17,
    "engineering-sciences": 9,
}
COMPOSE_TASKS = {
    "inverse-lithography",
    "longitudinal-clinical-agent",
    "noisy-blackbox-optimization",
    "protein-active-learning",
    "tamp-skill-planning",
}


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.fixture
def output(tmp_path, monkeypatch) -> Path:
    path = tmp_path / "benchmark.jsonl"
    monkeypatch.setattr(preparation, "OUTPUT_PATH", path)
    return path


def test_manifest_pins_the_v0_1_release():
    manifest = preparation.load_manifest()
    assert manifest["dataset"] == "terminal-bench-science/terminal-bench-science"
    assert (manifest["version"], manifest["ref"]) == ("v0.1", DATASET_REF)
    assert (manifest["source_tag"], manifest["source_commit"]) == (
        "v0.1.0",
        "f81afac4f11048e77a15dfc8fb1dbfb897fea0ce",  # pragma: allowlist secret
    )
    assert all(task["ref"].startswith("sha256:") and len(task["ref"]) == 71 for task in manifest["tasks"])
    assert len({task["ref"] for task in manifest["tasks"]}) == 70
    assert Counter(task["domain"] for task in manifest["tasks"]) == DOMAIN_COUNTS
    assert {task["name"] for task in manifest["tasks"] if task["category"] == "compose"} == COMPOSE_TASKS


def test_prepared_rows_are_validated_identities_for_all_70_tasks(output):
    rows = read_rows(preparation.prepare())
    manifest = preparation.load_manifest()
    refs = {"terminal-bench-science/" + task["name"]: task["ref"] for task in manifest["tasks"]}
    assert len(rows) == len(refs) == 70
    assert [row["task_name"] for row in rows] == list(refs)
    validator = TaskDataValidator("terminal_bench_4", load_task_data_schema(SERVER_DIR), "test.jsonl")
    for index, row in enumerate(rows):
        validator.validate_row(index, row)
        assert row["task_id"] == row["task_name"]
        assert (row["task_ref"], row["dataset_ref"]) == (refs[row["task_name"]], DATASET_REF)
        assert row["responses_create_params"] == {"input": []}
    assert validator.report.clean, validator.report.summary()


def test_selections_combine_and_reject_unknown_values(output):
    assert len(read_rows(preparation.prepare(category="compose"))) == 5
    assert len(read_rows(preparation.prepare(category="cpu"))) == 65
    life = read_rows(preparation.prepare(domain="life-sciences"))
    assert len(life) == 19 and {row["domain"] for row in life} == {"life-sciences"}
    assert len(read_rows(preparation.prepare(domain="life-sciences", category="compose"))) == 2
    named = read_rows(preparation.prepare(task_names=["leaky-bloch-meep", "3x2pt-inference"]))
    assert [row["task_name"] for row in named] == [
        "terminal-bench-science/3x2pt-inference",
        "terminal-bench-science/leaky-bloch-meep",
    ]
    for kwargs, message in [
        ({"task_names": ["missing"]}, "Unknown Terminal-Bench-Science task"),
        ({"category": "gpu"}, "Unknown Terminal-Bench-Science category"),
        ({"domain": "social-sciences"}, "Unknown Terminal-Bench-Science domain"),
        ({"task_names": []}, "empty"),
        ({"task_names": ["inverse-lithography"], "category": "cpu"}, "empty"),
    ]:
        with pytest.raises(ValueError, match=message):
            preparation.prepare(**kwargs)


def test_manifest_task_count_is_enforced(tmp_path, monkeypatch):
    manifest = preparation.load_manifest()
    manifest["tasks"] = manifest["tasks"][:69]
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(preparation, "BENCHMARK_DIR", tmp_path)
    with pytest.raises(ValueError, match="70 unique tasks"):
        preparation.load_manifest()


def test_example_rows_are_prepared_single_container_tasks_from_every_domain():
    examples = read_rows(BENCHMARK_DIR / "data/example.jsonl")
    manifest = preparation.load_manifest()
    tasks = {task["name"]: task for task in manifest["tasks"]}
    assert len(examples) == 5
    assert {row["domain"] for row in examples} == DOMAIN_COUNTS.keys()
    for row in examples:
        task = tasks[row["task_name"].split("/", 1)[1]]
        assert task["category"] == "cpu"
        assert row == preparation.task_row(manifest, task)


def benchmark_config(**overrides):
    config = OmegaConf.merge(
        OmegaConf.load(BENCHMARK_DIR / "resources.yaml"),
        OmegaConf.load(BENCHMARK_DIR / "miniswe_legacy_agent.yaml"),
        overrides,
    )
    del config["config_paths"]
    return config


def test_profile_defaults_match_terminal_bench_4_and_harbor():
    config = benchmark_config()
    agent = config.terminal_bench_science_miniswe.responses_api_agents.miniswe_sandboxed_agent
    assert agent.resources_server.name == "terminal_bench_science"
    benchmark = next(dataset for dataset in agent.datasets if dataset.type == "benchmark")
    # One trial per task, as terminal_bench_4/miniswe; ++num_repeats=3 runs the official protocol.
    assert benchmark.num_repeats == 1
    # Harbor's mini-swe-agent: no step cap, 30-second command timeout, task-owned 8-hour budget.
    assert (agent.harness.step_limit, agent.harness.step_timeout_sec, agent.agent_max_timeout_sec) == (0, 30, None)
    resources = config.terminal_bench_science.resources_servers.terminal_bench_4
    environment = resources.environment
    # Seeded sessions outlive the 8-hour agent budget; commands outlive the 12000-second verifier.
    assert resources.seeded_session_timeout_sec > 28800
    assert environment.default_exec_timeout_s > 12000
    assert environment.compose_image_configs == "benchmarks/terminal_bench_science/compose-images.json"
    assert OmegaConf.to_container(environment.task_images, resolve=True) == {
        "agent": None,
        "verifier": None,
        "service": None,
        "by_task": {},
    }


@pytest.mark.parametrize(
    "overrides,from_agent,timeouts",
    [
        ({}, True, {"finite-free-stam": 1800, "gen-turan-paths": 1800, "certified-sparse-regression": 7200}),
        (
            {"tbsci_verifier_resources_from_agent": False, "tbsci_verifier_timeout_overrides": {}},
            False,
            {},
        ),
    ],
)
def test_verifier_resources_and_timeouts_are_adapted_and_overridable(overrides, from_agent, timeouts):
    config = benchmark_config(**overrides)
    resources = OmegaConf.to_container(config.terminal_bench_science.resources_servers.terminal_bench_4, resolve=True)
    environment = TerminalBench4Config.model_validate(resources | {"host": "", "port": 0, "name": "tbsci"}).environment
    assert environment.verifier_resources_from_agent is from_agent
    assert environment.verifier_timeout_overrides == timeouts
    names = {task["name"] for task in preparation.load_manifest()["tasks"]}
    assert set(timeouts) <= names


def test_image_overrides_reach_the_validated_resources_config(tmp_path):
    images = {"mendota-ice-phenology": {"agent": "mirror.invalid/ice@sha256:1"}}
    config = benchmark_config(
        tbsci_agent_image="registry.invalid/tbsci/{task}:environment-{digest}",
        tbsci_verifier_image="registry.invalid/tbsci/{task}:tests-{digest}",
        tbsci_task_images=images,
        tbsci_jobs_dir=str(tmp_path / "jobs"),
        tbsci_max_steps=3,
    )
    agent = config.terminal_bench_science_miniswe.responses_api_agents.miniswe_sandboxed_agent
    assert agent.harness.step_limit == 3
    assert agent.artifacts_dir == str(tmp_path / "jobs/agent")
    resources = OmegaConf.to_container(config.terminal_bench_science.resources_servers.terminal_bench_4, resolve=True)
    validated = TerminalBench4Config.model_validate(resources | {"host": "", "port": 0, "name": "tbsci"})
    by_task = validated.environment.task_images.by_task
    assert {name: refs.model_dump(exclude_defaults=True) for name, refs in by_task.items()} == images
    task = SimpleNamespace(name="terminal-bench-science/leaky-bloch-meep", ref="sha256:" + "c" * 64)
    assert (
        validated.environment.task_images.resolve(task, "verifier")
        == "registry.invalid/tbsci/leaky-bloch-meep:tests-" + "c" * 64
    )
    assert validated.artifacts_dir == tmp_path / "jobs"


def test_oracle_runner_builds_a_local_docker_resources_server(tmp_path, monkeypatch):
    from benchmarks.terminal_bench_science import oracle

    monkeypatch.setattr(global_config, "_GLOBAL_CONFIG_DICT", None)
    images = tmp_path / "images.json"
    images.write_text(json.dumps({"symbolic-regression": {"verifier": "local/sr-tests"}}))
    args = SimpleNamespace(
        agent_image="local/{task}:environment",
        verifier_image="local/{task}:tests",
        service_image=None,
        images=images,
        output=tmp_path / "run",
        concurrency=1,
        split_sandbox_endpoints=False,
        task_cache=tmp_path / "packages",
        local_docker=True,
    )
    config = oracle.resources_server(args).config
    assert config.manifest_path == Path("benchmarks/terminal_bench_science/manifest.json")
    assert (config.artifacts_dir, config.task_download_dir) == (tmp_path / "run/resources", tmp_path / "packages")
    assert set(config.environment.sandbox_provider) == {"docker"}
    assert config.environment.efs_logs_host_path is None
    # Docker containers live exactly sandbox_ttl_s; it must cover the 8-hour agent budget plus verification.
    assert config.environment.sandbox_ttl_s > 28800 + 12000
    task = SimpleNamespace(name="terminal-bench-science/symbolic-regression", ref="sha256:" + "d" * 64)
    assert config.environment.task_images.resolve(task, "agent") == "local/symbolic-regression:environment"
    assert config.environment.task_images.resolve(task, "verifier") == "local/sr-tests"


@pytest.mark.parametrize(
    ("chmod_code", "setsid_code", "error_type", "return_code", "reason"),
    [
        (0, 0, None, 0, "completed"),
        (0, 0, None, 3, "nonzero_exit"),
        (0, 0, "timeout", 124, "timeout"),
        (0, 0, "provider_error", 125, "infrastructure_error"),
        (1, 0, None, 0, "infrastructure_error"),
        (0, 1, None, 0, "infrastructure_error"),
    ],
)
async def test_oracle_reports_how_the_reference_solution_ended(
    monkeypatch, chmod_code, setsid_code, error_type, return_code, reason
):
    from benchmarks.terminal_bench_science import oracle

    # The sandbox reports a timeout or a provider failure in error_type, not by raising.
    solution = SandboxExecResult(stdout=None, stderr="lost", return_code=return_code, error_type=error_type)
    setup = [SandboxExecResult("", "", chmod_code), SandboxExecResult("", "", setsid_code)]
    sandbox = SimpleNamespace(exec=AsyncMock(side_effect=[*setup, solution]))
    provider = SimpleNamespace(aclose=AsyncMock())
    monkeypatch.setattr(oracle, "create_provider", lambda _config: provider)
    monkeypatch.setattr(oracle, "resolve_provider_config", lambda config: config)
    monkeypatch.setattr(oracle.AsyncSandbox, "connect", AsyncMock(return_value=sandbox))
    monkeypatch.setattr(oracle, "upload_dir", AsyncMock())
    seed = SimpleNamespace(
        session_id="session",
        termination=None,
        sandbox_provider={},
        sandbox_descriptor={},
        user="agent",
        agent_timeout_sec=28800,
    )
    server = SimpleNamespace(seed_session=AsyncMock(return_value=seed), verify=AsyncMock(return_value=MagicMock()))
    server.verify.return_value.model_dump.return_value = {}
    task_package = SimpleNamespace(path=Path("/task"), config=SimpleNamespace(solution={}))
    loader = SimpleNamespace(load=AsyncMock(return_value=task_package))
    manifest = {"dataset": "terminal-bench-science/terminal-bench-science", "ref": "sha256:" + "a" * 64}
    task = {"name": "symbolic-regression", "ref": "sha256:" + "d" * 64, "domain": "math", "category": "cpu"}

    await oracle.run_task(server, loader, manifest, task, SimpleNamespace())

    termination = server.verify.await_args.args[1].termination
    assert termination.reason == reason
    provider.aclose.assert_awaited_once()
    if not (chmod_code or setsid_code):
        # Its own process group, listed where quiesce_agent stops the agent's groups before collection.
        command = sandbox.exec.await_args.args[0]
        assert command.startswith("setsid --fork --wait bash -c ")
        assert "echo $$ >> /tmp/session.pids; exec /solution/solve.sh" in command


async def test_oracle_refuses_unknown_tasks_and_a_used_output_directory(tmp_path):
    from benchmarks.terminal_bench_science import oracle

    args = SimpleNamespace(env_file=None, output=tmp_path, tasks=["symbolic-regresion"])
    with pytest.raises(SystemExit, match="Unknown Terminal-Bench-Science task names: \\['symbolic-regresion'\\]"):
        await oracle.main(args)
    (tmp_path / "oracle.jsonl").write_text("{}\n")
    with pytest.raises(SystemExit, match="already exists"):
        await oracle.main(args)


def test_compose_image_records_cover_every_compose_task_image():
    records = json.loads((BENCHMARK_DIR / "compose-images.json").read_text())
    assert {key.split("/")[0] for key in records} == COMPOSE_TASKS
    assert {key for key in records if key.endswith("/main")} == {task + "/main" for task in COMPOSE_TASKS}
    # Five main images plus fabricator, broker, public-evaluator, assay, submission and sim.
    assert len(records) == 11
    for key, record in records.items():
        assert (record["os"], record["architecture"]) == ("linux", "amd64")
        # Deployments build these images, so services keep the configured references.
        assert "image" not in record and record["dockerfile"].startswith("environment/")
        assert record["config"]["Cmd"] and record["config"]["WorkingDir"].startswith("/")
    assert records["protein-active-learning/submission"]["config"]["User"] == "submission"


# Published v0.1 Compose files with Docker isolation the sandboxes cannot enforce.
COMPOSE_FILES = {
    "noisy-blackbox-optimization": """
services:
  public-evaluator:
    build: {context: "${CONTEXT_DIR}/public_evaluator"}
    command: ["python", "/srv/server.py"]
    init: true
    expose: ["8080"]
    cpus: ${CPUS:-4}
    mem_limit: ${MEMORY:-4096M}
    pids_limit: 128
    read_only: true
    tmpfs: ["/tmp:rw,noexec,nosuid,size=128m"]
    cap_drop: [ALL]
    cap_add: [KILL, SETGID, SETUID]
    security_opt: ["no-new-privileges:true"]
    healthcheck: {test: ["CMD", "python", "-c", "print()"], interval: 5s, timeout: 3s, retries: 20}
""",
    "protein-active-learning": """
services:
  main:
    build: {context: ., dockerfile: Dockerfile}
    depends_on: {assay: {condition: service_healthy}, submission: {condition: service_healthy}}
    working_dir: /app
    command: ["sleep", "infinity"]
    networks: [default, task]
  assay:
    build: {context: assay, dockerfile: Dockerfile}
    expose: ["8080"]
    healthcheck: {test: ["CMD", "python3", "-c", "print()"], interval: 2s, timeout: 3s, retries: 20}
    networks: [task]
  submission:
    build: {context: submission, dockerfile: Dockerfile}
    depends_on: {assay: {condition: service_healthy}}
    expose: ["8081"]
    healthcheck: {test: ["CMD", "python3", "-c", "print()"], interval: 2s, timeout: 3s, retries: 20}
    networks: [task]
networks:
  default: {}
  task: {internal: true}
""",
}


@pytest.mark.parametrize("task", sorted(COMPOSE_FILES))
async def test_profile_runs_published_compose_isolation_through_the_sandbox_adapter(tmp_path, task):
    environment = benchmark_config().terminal_bench_science.resources_servers.terminal_bench_4.environment
    source = yaml.safe_load(COMPOSE_FILES[task])
    with pytest.raises(NotImplementedError):
        # The adapter's field check reads the deployment platform and the per-service providers before it refuses
        # `build:`; a bare fake has neither.
        AsyncSandboxCompose._validate(SimpleNamespace(document=source, platform="linux/amd64", service_providers={}))
    images = {name: f"registry/{name}" for name in source["services"] if name != "main"}
    records = json.loads((BENCHMARK_DIR / "compose-images.json").read_text())
    document = resolve_compose(
        prebuilt_compose(source, images, {"CPUS": "4", "MEMORY": "4096M"}, environment.compose_ignored_settings),
        "registry/main",
        records,
        task=task,
    )
    path = tmp_path / "compose.yaml"
    path.write_text(yaml.safe_dump(document))
    provider = OmegaConf.to_container(environment.sandbox_provider, resolve=True)
    compose = AsyncSandboxCompose(provider, path)
    compose.document = compose._load()
    order = compose._validate()
    await compose._prepare()
    assert set(order) == set(source["services"]) | {"main"}
    plans = compose._plans
    assert plans["main"]["spec"].image == "registry/main"
    if task == "noisy-blackbox-optimization":
        evaluator = plans["public-evaluator"]
        assert (evaluator["command"], evaluator["spec"].workdir) == ("python /srv/server.py", "/srv")
        assert (evaluator["spec"].resources.cpu, evaluator["spec"].ports) == (4.0, (8080,))
        # The evaluator's added capabilities are probed instead of dropped.
        assert document["services"]["public-evaluator"]["cap_add"] == ["KILL", "SETGID", "SETUID"]
    else:
        assert plans["submission"]["command"] == "python3 /service/submission_server.py"
        assert plans["assay"]["user"] == "root"


@pytest.mark.parametrize("task", ["leaky-bloch-meep", "protein-active-learning"])
async def test_every_trial_sandbox_asks_for_single_process_oom_kills(tmp_path, monkeypatch, task):
    # Without this label an OpenSandbox sandbox over its memory limit ends as a whole;
    # Docker, where the leaderboard ran, kills only the largest process.
    services = {"assay": "registry/assay", "submission": "registry/submission"}
    images = {"agent": "registry/main", "verifier": "registry/verifier", "services": services}
    resources = OmegaConf.to_container(
        benchmark_config(tbsci_task_images={task: images}).terminal_bench_science.resources_servers.terminal_bench_4,
        resolve=True,
    )
    config = TerminalBench4Config.model_validate(resources | {"host": "", "port": 0, "name": "tbsci"}).environment
    package = tmp_path / "package"
    for directory in ("environment", "tests"):
        (package / directory).mkdir(parents=True)
        (package / directory / "Dockerfile").write_text("FROM scratch")
    if task in COMPOSE_FILES:
        (package / "environment/docker-compose.yaml").write_text(COMPOSE_FILES[task])
    definition = SimpleNamespace(
        name=f"terminal-bench-science/{task}",
        ref="sha256:" + "e" * 64,
        path=package,
        config=TaskSettings.model_validate(
            {
                "environment": {"cpus": 2, "memory_mb": 4096},
                "verifier": {"environment": {"network_mode": "no-network"}},
            }
        ),
    )
    specs = {}
    box = MagicMock(start=AsyncMock(), exec=AsyncMock(return_value=SimpleNamespace(return_code=0, stderr="")))

    def sandbox(role):
        def create(_provider, spec, **_):
            specs[role] = spec
            return box

        return create

    class PlannedCompose(AsyncSandboxCompose):
        # The adapter creates each service sandbox from its prepared plan's spec.
        async def start(self):
            self.document = self._load()
            self._validate()
            await self._prepare()
            specs.update({f"service {name}": plan["spec"] for name, plan in self._plans.items()})
            self.services = dict.fromkeys(self._plans, box)

    monkeypatch.setattr(environment_module, "AsyncSandboxCompose", PlannedCompose)
    agent = Environment(definition, config, "episode", tmp_path / "trial")
    monkeypatch.setattr(shared_logs_module, "AsyncSandbox", sandbox("logs helper"))
    SharedLogs(agent)
    monkeypatch.setattr(environment_module, "AsyncSandbox", sandbox("agent"))
    await agent.start()
    monkeypatch.setattr(environment_module, "AsyncSandbox", sandbox("verifier"))
    await Environment(definition, config, "episode__verifier__trial", tmp_path / "trial", verifier=True).start()

    roles = {"logs helper", "verifier"} | (
        {"service main", "service assay", "service submission"} if task in COMPOSE_FILES else {"agent"}
    )
    assert set(specs) == roles
    assert specs["verifier"].provider_options["network_policy"]["defaultAction"] == "deny"
    # The OpenSandbox provider sends the spec's metadata, plus attribution keys, with each create request.
    sent = []

    async def create_with_retries(_provider, spec):
        sent.append(spec.metadata)

    monkeypatch.setattr(OpenSandboxProvider, "_create_with_retries", create_with_retries)
    provider = create_provider(resolve_provider_config(agent.provider_config))
    for role, spec in specs.items():
        await provider.create(spec)
        assert sent[-1]["nemo.nvidia.com/oom-kill"] == "process", role
        assert sent[-1]["nemo.nvidia.com/resources"] == "custom", role
        assert sent[-1]["nemo.nvidia.com/s3-hostpath"] == "false", role
    await provider.aclose()


@pytest.fixture
def server(tmp_path, monkeypatch) -> TerminalBench4ResourcesServer:
    # Servers run from their own directory, so the relative manifest must not depend on the cwd.
    monkeypatch.chdir(tmp_path)
    resources = OmegaConf.to_container(
        benchmark_config(
            tbsci_jobs_dir=str(tmp_path / "jobs")
        ).terminal_bench_science.resources_servers.terminal_bench_4,
        resolve=True,
    )
    config = TerminalBench4Config.model_validate(resources | {"host": "", "port": 0, "name": "terminal_bench_science"})
    return TerminalBench4ResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))


def seed_body(task_name: str, ref: str, dataset_ref: str = DATASET_REF) -> TerminalBench4RunRequest:
    return TerminalBench4RunRequest(
        responses_create_params={"input": []},
        task_name=task_name,
        task_ref=ref,
        dataset_ref=dataset_ref,
        rollout_id="rollout-1",
        client_session_id="client-1",
    )


async def test_seed_accepts_only_pinned_tbsci_identities(server, monkeypatch):
    assert server.config.manifest_path == Path("benchmarks/terminal_bench_science/manifest.json")
    ref = next(task["ref"] for task in preparation.load_manifest()["tasks"] if task["name"] == "leaky-bloch-meep")

    async def prepared(self, session):
        session.seed_response = SeedSessionResponse(session_id=session.session_id, task_id=session.request.task_name)

    monkeypatch.setattr(TerminalBench4ResourcesServer, "_prepare_session", prepared)
    for body in [
        seed_body("terminal-bench/leaky-bloch-meep", ref),
        seed_body("terminal-bench-science/leaky-bloch-meep", "sha256:" + "0" * 64),
        seed_body("terminal-bench-science/leaky-bloch-meep", ref, dataset_ref="sha256:" + "0" * 64),
    ]:
        with pytest.raises(HTTPException) as error:
            await server.seed_session(SimpleNamespace(session={SESSION_ID_KEY: "cookie"}), body)
        assert error.value.status_code == 422
    seeded = await server.seed_session(
        SimpleNamespace(session={SESSION_ID_KEY: "cookie"}), seed_body("terminal-bench-science/leaky-bloch-meep", ref)
    )
    assert seeded.task_id == "terminal-bench-science/leaky-bloch-meep"


def finished_session(server, verifier_result, termination="completed"):
    session = server._new_session("identity", "owner", seed_body("terminal-bench-science/x", "sha256:1"), "tb4-1")
    session.termination = AgentTermination(reason=termination)
    session.verify_body = SandboxedVerifyRequest(
        session_id="tb4-1",
        termination=session.termination,
        responses_create_params={"input": []},
        response=NeMoGymResponse(
            id="resp",
            created_at=0,
            model="policy",
            object="response",
            output=[],
            tool_choice="auto",
            tools=[],
            parallel_tool_calls=False,
        ),
    )
    session.result = {"verifier_result": verifier_result} if verifier_result is not None else {}
    return session


def counts(passed, total, skipped=0):
    # What TB4's verifier reads from the CTRF summary every Terminal-Bench-Science verifier writes.
    return {
        "num_tests_passed": passed,
        "num_tests_total": total,
        "num_tests_failed": total - passed - skipped,
        "num_tests_skipped": skipped,
    }


@pytest.mark.parametrize(
    "verifier_result,reward,partial_credit,completed",
    [
        ({"rewards": {"reward": 0}, **counts(3, 4)}, 0.0, 0.75, True),
        ({"rewards": {"reward": 1}, **counts(5, 5)}, 1.0, 1.0, True),
        # pytest exits 0 with skipped tests; an official pass keeps full credit.
        ({"rewards": {"reward": 1}, **counts(4, 5, skipped=1)}, 1.0, 1.0, True),
        ({"rewards": {"reward": 1}}, 1.0, 1.0, True),
        ({"rewards": {"reward": 0}, **counts(0, 0)}, 0.0, 0.0, True),
        (None, 0.0, 0.0, False),
    ],
)
def test_partial_credit_is_reported_beside_the_binary_reward(
    server, verifier_result, reward, partial_credit, completed
):
    response = server._verified_response(finished_session(server, verifier_result), {})
    assert (response.reward, response.partial_credit, response.evaluation_completed) == (
        reward,
        partial_credit,
        completed,
    )
    expected = verifier_result or {}
    assert (response.num_tests_passed, response.num_tests_total) == (
        expected.get("num_tests_passed"),
        expected.get("num_tests_total"),
    )
    assert (response.infrastructure_error is None) == completed


async def test_aggregate_metrics_expose_mean_partial_credit(server):
    responses = []
    for task, rows in enumerate([[(1.0, 1.0), (0.0, 0.5), (1.0, 1.0)], [(0.0, 0.25), (0.0, 0.0), (0.0, 0.0)]]):
        for index, (reward, partial_credit) in enumerate(rows):
            responses.append(
                {
                    TASK_INDEX_KEY_NAME: task,
                    ROLLOUT_INDEX_KEY_NAME: index,
                    "reward": reward,
                    "partial_credit": partial_credit,
                }
            )
    metrics = await server.aggregate_metrics(AggregateMetricsRequest(verify_responses=responses))
    # Official score: binary reward averaged over every trial (3 per task).
    assert metrics.key_metrics["mean/reward"] == pytest.approx(2 / 6)
    assert metrics.key_metrics["mean/partial_credit"] == pytest.approx(2.75 / 6)


@pytest.mark.parametrize(
    ("task", "package_timeout", "applied"),
    [
        ("certified-sparse-regression", 3600, 7200),
        ("finite-free-stam", 600, 1800),
        # An override equal to the package's value changes nothing and is not reported.
        ("finite-free-stam", 1800, 1800),
        ("leaky-bloch-meep", 10800, 10800),
    ],
)
async def test_finalize_session_runs_the_verifier_with_the_profile_timeout(
    server, tmp_path, monkeypatch, task, package_timeout, applied
):
    from resources_servers.terminal_bench_4 import lifecycle

    run_verifier = AsyncMock(return_value={"rewards": {"reward": 1}})
    monkeypatch.setattr(lifecycle, "run_verifier", run_verifier)
    for step in ("download_dir", "collect", "restore", "cleanup"):
        monkeypatch.setattr(lifecycle, step, AsyncMock())
    session = SimpleNamespace(
        session_id="session",
        termination=AgentTermination(reason="completed", exit_code=0),
        config=server.config,
        task=SimpleNamespace(
            name=f"terminal-bench-science/{task}",
            config=SimpleNamespace(
                environment=SimpleNamespace(build_timeout_sec=600),
                verifier=SimpleNamespace(timeout_sec=package_timeout),
            ),
        ),
        environment=SimpleNamespace(main=object(), closed=False, quiesce_agent=AsyncMock(), stop=AsyncMock()),
        verifier_environment=SimpleNamespace(start=AsyncMock(), efs_logs_fallback=None),
        shared_logs=None,
        directory=tmp_path,
        diagnostics=[],
        result={},
        subphase=None,
        persist=lambda: None,
    )

    await lifecycle.finalize_session(session, grade=True)

    assert "exception_info" not in session.result
    assert run_verifier.await_args.kwargs["timeout_sec"] == applied
    assert [d for d in session.diagnostics if d.get("operation") == "verifier_timeout_override"] == (
        []
        if applied == package_timeout
        else [
            {"operation": "verifier_timeout_override", "package_timeout_sec": package_timeout, "timeout_sec": applied}
        ]
    )


@pytest.mark.parametrize(
    ("override", "setting"),
    [
        ({"tbsci_verifier_timeout_overrides": {"finite-free-stamp": 1800}}, "verifier_timeout_overrides"),
        ({"tbsci_task_images": {"symbolic-regresion": {"agent": "registry.invalid/sr"}}}, "task_images.by_task"),
        (
            {
                "terminal_bench_science": {
                    "resources_servers": {
                        "terminal_bench_4": {
                            "environment": {
                                "compose_service_overrides": {"protein-active-learnin": {"submission": {"user": None}}}
                            }
                        }
                    }
                }
            },
            "compose_service_overrides",
        ),
    ],
)
def test_per_task_settings_must_name_manifest_tasks(tmp_path, monkeypatch, override, setting):
    monkeypatch.chdir(tmp_path)
    resources = OmegaConf.to_container(
        benchmark_config(
            tbsci_jobs_dir=str(tmp_path / "jobs"), **override
        ).terminal_bench_science.resources_servers.terminal_bench_4,
        resolve=True,
    )
    config = TerminalBench4Config.model_validate(resources | {"host": "", "port": 0, "name": "terminal_bench_science"})
    with pytest.raises(ValueError, match=f"environment.{setting} names tasks that manifest.json lacks: \\['"):
        TerminalBench4ResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))


def exec_limit_server(tmp_path, monkeypatch, exec_limit_sec):
    monkeypatch.chdir(tmp_path)
    resources = OmegaConf.to_container(
        benchmark_config(
            tbsci_jobs_dir=str(tmp_path / "jobs")
        ).terminal_bench_science.resources_servers.terminal_bench_4,
        resolve=True,
    )
    resources["environment"]["default_exec_timeout_s"] = exec_limit_sec
    config = TerminalBench4Config.model_validate(resources | {"host": "", "port": 0, "name": "terminal_bench_science"})
    return TerminalBench4ResourcesServer(config=config, server_client=MagicMock(spec=ServerClient))


@pytest.mark.parametrize("exec_limit_sec", [7199, 1800])
def test_server_start_rejects_a_verifier_override_longer_than_the_exec_limit(tmp_path, monkeypatch, exec_limit_sec):
    with pytest.raises(ValueError, match=r"certified-sparse-regression: .*\(7200 s\).*at least 7200"):
        exec_limit_server(tmp_path, monkeypatch, exec_limit_sec)


@pytest.mark.parametrize(
    ("exec_limit_sec", "package_timeout", "rejected"),
    [
        (7200, 7201, True),
        # A package without its own [verifier].timeout_sec has the 600 s default budget.
        (7200, None, False),
        (7200, 7200, False),
        (64800, 10800, False),
    ],
)
async def test_seed_rejects_a_task_whose_verifier_budget_outlasts_the_exec_limit(
    tmp_path, monkeypatch, exec_limit_sec, package_timeout, rejected
):
    from resources_servers.terminal_bench_4 import lifecycle

    server = exec_limit_server(tmp_path, monkeypatch, exec_limit_sec)
    ref = next(task["ref"] for task in preparation.load_manifest()["tasks"] if task["name"] == "leaky-bloch-meep")
    verifier = {"environment": {"docker_image": "v"}} | ({"timeout_sec": package_timeout} if package_timeout else {})
    task = SimpleNamespace(
        name="terminal-bench-science/leaky-bloch-meep",
        config=TaskSettings.model_validate({"environment": {"docker_image": "a"}, "verifier": verifier}),
    )
    monkeypatch.setattr(server._loader, "load", AsyncMock(return_value=task))
    sandboxes = []

    def environment(*args, **kwargs):
        sandboxes.append(kwargs)
        raise RuntimeError("stopped after the exec-limit check")

    monkeypatch.setattr(lifecycle, "Environment", environment)

    seeded = await server.seed_session(
        SimpleNamespace(session={SESSION_ID_KEY: "cookie"}), seed_body("terminal-bench-science/leaky-bloch-meep", ref)
    )

    # A seed with a termination is never handed to the agent, so no policy call is made for it.
    assert seeded.termination.reason == "infrastructure_error"
    session = server._sessions[seeded.session_id]
    if not rejected:
        assert sandboxes and seeded.termination.detail == "RuntimeError: stopped after the exec-limit check"
        return
    assert sandboxes == []
    assert seeded.termination.detail == (
        "ExecLimitConfigurationError: terminal-bench-science/leaky-bloch-meep: environment.default_exec_timeout_s "
        "(7200 s) is shorter than the verifier budget (7201 s) and could end the verifier command early. Set "
        "environment.default_exec_timeout_s to at least 7201."
    )
    session.verify_body = SandboxedVerifyRequest(
        session_id=session.session_id,
        termination=seeded.termination,
        responses_create_params={"input": []},
        response=NeMoGymResponse(
            id="resp",
            created_at=0,
            model="policy",
            object="response",
            output=[],
            tool_choice="auto",
            tools=[],
            parallel_tool_calls=False,
        ),
        agent_started=False,
    )
    await server._finalize_session(session)
    verified = session.verified_response.model_dump()
    assert verified["_ng_failure_class"] == "infrastructure_error"
    assert verified["_ng_failure_type"] == "ExecLimitConfigurationError"
    # Resume gates a terminal failure instead of retrying it.
    assert verified["_ng_failure_terminal"] is True
    assert verified["reward"] == 0.0 and verified["evaluation_completed"] is False


@pytest.mark.parametrize("timeout_sec", [28800.0, 3600.0])
def test_codex_rows_embed_the_official_instruction(tmp_path, monkeypatch, timeout_sec):
    from benchmarks.terminal_bench_science import prepare_codex

    monkeypatch.setattr(prepare_codex, "OUTPUT_PATH", tmp_path / "benchmark_codex.jsonl")
    loaded = []

    async def load(names_and_refs, download_dir):
        loaded.extend(names_and_refs)
        return [
            SimpleNamespace(
                instruction=f"Solve {name}.", config=SimpleNamespace(agent=SimpleNamespace(timeout_sec=timeout_sec))
            )
            for name, _ in names_and_refs
        ]

    monkeypatch.setattr(prepare_codex, "_load_tasks", load)
    selection = ["mri-harmonization", "eeg-erp-recovery"]
    if timeout_sec != prepare_codex.AGENT_TIMEOUT_SEC:
        with pytest.raises(ValueError, match="agent budget"):
            prepare_codex.prepare(task_names=selection)
        return
    rows = read_rows(prepare_codex.prepare(task_names=selection))
    identities = {
        row["task_name"]: row
        for row in (preparation.task_row(preparation.load_manifest(), t) for t in preparation.load_manifest()["tasks"])
    }
    assert [(row["task_name"], row["task_ref"]) for row in rows] == loaded
    for row in rows:
        assert row["responses_create_params"] == {"input": [{"role": "user", "content": f"Solve {row['task_name']}."}]}
        assert {key: value for key, value in row.items() if key != "responses_create_params"} == {
            key: value for key, value in identities[row["task_name"]].items() if key != "responses_create_params"
        }


def test_codex_rows_are_prepared_in_the_server_environment_when_pathspec_is_missing(tmp_path, monkeypatch):
    from benchmarks.terminal_bench_science import prepare_codex
    from nemo_gym import PARENT_DIR
    from nemo_gym.server_runtime.supervisor import server_venv as setup_command

    monkeypatch.setattr(prepare_codex, "_needs_server_environment", lambda: True)
    monkeypatch.chdir(tmp_path)
    runs = []

    def run_command(command, working_dir_path, **kwargs):
        runs.append((command, working_dir_path, kwargs))
        return SimpleNamespace(wait=lambda: 0)

    monkeypatch.setattr(setup_command, "run_command", run_command)
    selection = ["mri-harmonization", "eeg-erp-recovery"]
    assert prepare_codex.prepare(task_names=selection, task_download_dir="packages") == prepare_codex.OUTPUT_PATH

    [(command, working_dir, kwargs)] = runs
    in_manifest_order = [
        task["name"] for task in preparation.select_tasks(preparation.load_manifest(), task_names=selection)
    ]
    python = prepare_codex.SERVER_DIR / ".venv" / "bin" / "python"
    assert command.endswith(
        f" && {python} -m benchmarks.terminal_bench_science.prepare_codex --task-names {' '.join(in_manifest_order)} "
        f"--task-download-dir {tmp_path / 'packages'}"
    )
    _, setup_command, _ = command.split(" && ", 2)
    setup_args = shlex.split(setup_command)
    assert Path(setup_args[1]).name == "venv_setup.py"
    assert setup_args[setup_args.index("--venv") + 1] == str(python.parent.parent)
    install_args = shlex.split(setup_args[setup_args.index("--command") + 1])
    assert Path(install_args[1]).name == "_locked_env.py"
    assert install_args[install_args.index("--project") + 1] == str(prepare_codex.SERVER_DIR)
    assert install_args[install_args.index("--venv") + 1] == str(python.parent.parent)
    assert (working_dir, kwargs["project_root"]) == (prepare_codex.SERVER_DIR, PARENT_DIR)
    assert kwargs["extra_env"] == {prepare_codex.IN_SERVER_ENVIRONMENT_ENV_VAR: "1"}


def test_codex_rows_fail_when_the_server_environment_run_fails(monkeypatch):
    from benchmarks.terminal_bench_science import prepare_codex
    from nemo_gym.server_runtime.supervisor import server_venv as setup_command

    monkeypatch.setattr(prepare_codex, "_needs_server_environment", lambda: True)
    monkeypatch.setattr(setup_command, "run_command", lambda *args, **kwargs: SimpleNamespace(wait=lambda: 3))
    with pytest.raises(RuntimeError, match=r"server's environment failed \(exit 3\)"):
        prepare_codex.prepare(task_names=["mri-harmonization"])
    # An unknown task fails here, before any hand-off.
    with pytest.raises(ValueError):
        prepare_codex.prepare(task_names=["no-such-task"])


def test_codex_rows_hand_off_only_once_and_only_without_pathspec(monkeypatch):
    import importlib.util

    from benchmarks.terminal_bench_science import prepare_codex

    monkeypatch.delenv(prepare_codex.IN_SERVER_ENVIRONMENT_ENV_VAR, raising=False)
    assert importlib.util.find_spec("pathspec") is not None  # these tests run in the server's environment
    assert not prepare_codex._needs_server_environment()
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, package=None: None)
    assert prepare_codex._needs_server_environment()
    monkeypatch.setenv(prepare_codex.IN_SERVER_ENVIRONMENT_ENV_VAR, "1")
    assert not prepare_codex._needs_server_environment()


def test_codex_profile_composes_borrowing_resources_codex_and_the_environment_server():
    config = OmegaConf.load(BENCHMARK_DIR / "codex.yaml")
    resources = config.terminal_bench_science_codex_resources_server.resources_servers.terminal_bench_4
    agent = config.terminal_bench_science_codex_agent.responses_api_agents.codex_agent
    environment = config.terminal_bench_science_codex.environment_servers.single_agent_turn_legacy
    assert resources.sandbox_provider_ref == "terminal_bench_science_sandbox"
    assert list(config.terminal_bench_science_sandbox) == ["opensandbox"]
    assert resources.datasets[0].num_repeats == 1
    assert environment.resources_server.name == "terminal_bench_science_codex_resources_server"
    assert environment.agent_server.name == "terminal_bench_science_codex_agent"
    assert agent.inherit_sandbox_environment is True
    assert (agent.timeout, agent.codex_version) == (28800, "0.155.1")
    assert (agent.verify_after_agent_error, agent.raise_oom_score_adj) == (True, True)


def test_miniswe_profile_runs_the_harbor_entry_with_mini_swe():
    from nemo_gym.data.tasks.harbor.prepare import harbor_benchmark

    benchmark = harbor_benchmark(BENCHMARK_DIR / "miniswe.yaml")
    assert benchmark.target == "terminal_bench_science"
    assert (benchmark.agent.instance_name, benchmark.agent.impl_name) == ("mini_swe_agent",) * 2


# The README's vllm_model settings for Codex in front of a chat-completions server.
CODEX_VLLM_MODEL_OPTIONS = {
    "custom_tool_strategy": "function_bridge",
    "drop_custom_tools": False,
    "drop_hosted_tools": True,
    "forward_unvalidated_reasoning_effort": True,
    "drop_unrepresentable_request_fields": True,
    "inline_tool_output_images": True,
    "stream_keepalive_s": 15,
}


def test_codex_deepseek_flash_config_matches_the_reference_codex_launch(monkeypatch):
    run_config = OmegaConf.load(BENCHMARK_DIR / "codex_deepseek_flash.yaml")
    assert list(run_config.config_paths) == [
        "benchmarks/terminal_bench_science/codex.yaml",
        "responses_api_models/vllm_model/configs/vllm_model.yaml",
    ]
    # A run config's own values win over the files it loads.
    config = OmegaConf.merge(OmegaConf.load(BENCHMARK_DIR / "codex.yaml"), run_config)
    agent = OmegaConf.to_container(config.terminal_bench_science_codex_agent.responses_api_agents.codex_agent)
    resolved = OmegaConf.to_container(
        config.terminal_bench_science_codex_agent.responses_api_agents.codex_agent, resolve=True
    )
    # Codex 0.154.0, no catalog, effort max, the full 8-hour budget, the task's environment.
    assert {key: resolved[key] for key in ("model", "codex_version", "reasoning_effort", "timeout")} == {
        "model": "deepseek-flash",
        "codex_version": "0.154.0",
        "reasoning_effort": "max",
        "timeout": 28800,
    }
    assert resolved["model_server_forwards_reasoning_effort"] is True
    assert resolved["inherit_sandbox_environment"] is True
    # Codex's own feature defaults, as a plain `codex exec` launch has them.
    assert agent["features"] == {"multi_agent": None, "code_mode": None}
    # vllm_model is the policy model server and turns Codex's requests into chat completions.
    loaded = _load_run_config(BENCHMARK_DIR / "codex_deepseek_flash.yaml")
    assert list(loaded.policy_model.responses_api_models) == ["vllm_model"]
    model = OmegaConf.to_container(loaded.policy_model.responses_api_models.vllm_model)
    assert (model["base_url"], model["model"]) == ("${policy_base_url}", "${policy_model_name}")
    assert {key: model[key] for key in CODEX_VLLM_MODEL_OPTIONS} == CODEX_VLLM_MODEL_OPTIONS
    assert config.policy_model_name == "deepseek-flash"
    # The key comes from the environment variable the run names, POLICY_API_KEY by default.
    monkeypatch.setenv("POLICY_API_KEY", "default-variable")
    monkeypatch.setenv("DEEPSEEK_ENDPOINT_KEY", "named-variable")
    assert config.policy_api_key == "default-variable"
    assert OmegaConf.merge(config, {"tbsci_model_api_key_env": "DEEPSEEK_ENDPOINT_KEY"}).policy_api_key == (
        "named-variable"
    )


def _load_run_config(path: Path):
    """A run config merged the way Gym loads it: its config_paths first, then its own values."""
    run_config = OmegaConf.load(path)
    parts = [_load_run_config(REPOSITORY / part) for part in run_config.pop("config_paths", [])]
    return OmegaConf.merge(*parts, run_config)


def test_codex_profile_passes_codex_provider_retries_through():
    config = _load_run_config(BENCHMARK_DIR / "codex.yaml")
    path = "terminal_bench_science_codex_agent.responses_api_agents.codex_agent"
    keys = ("request_max_retries", "stream_max_retries", "stream_idle_timeout_ms")
    # Codex's own retry defaults and the CLI's 300-second idle timer, as in the reference runs.
    assert [OmegaConf.select(config, f"{path}.{key}") for key in keys] == [None, None, 300000]
    overrides = {
        "tbsci_codex_request_max_retries": 8,
        "tbsci_codex_stream_max_retries": 10,
        "tbsci_stream_idle_timeout_ms": 90000000,
    }
    tuned = OmegaConf.merge(config, overrides)
    assert [OmegaConf.select(tuned, f"{path}.{key}") for key in keys] == [8, 10, 90000000]


def test_pi_profile_runs_pi_in_the_task_sandbox_on_a_direct_endpoint(monkeypatch):
    config = OmegaConf.load(BENCHMARK_DIR / "pi.yaml")
    assert list(config.config_paths) == [
        "benchmarks/terminal_bench_science/resources.yaml",
        "responses_api_agents/pi_agent/configs/pi_agent.yaml",
        "environment_servers/single_agent_turn_legacy/configs/single_agent_turn_legacy.yaml",
    ]
    resources = config.terminal_bench_science_pi_resources_server.resources_servers.terminal_bench_4
    environment = config.terminal_bench_science_pi.environment_servers.single_agent_turn_legacy
    assert resources.sandbox_provider_ref == "terminal_bench_science_sandbox"
    assert list(config.terminal_bench_science_sandbox) == ["opensandbox"]
    assert config.terminal_bench_science_sandbox.opensandbox.operations.background_exec is True
    assert resources.datasets[0].num_repeats == 1
    assert resources.datasets[0].jsonl_fpath == "benchmarks/terminal_bench_science/data/benchmark_codex.jsonl"
    assert environment.resources_server.name == "terminal_bench_science_pi_resources_server"
    assert environment.agent_server.name == "terminal_bench_science_pi_agent"

    monkeypatch.delenv("POLICY_API_KEY", raising=False)
    resolved = OmegaConf.to_container(
        OmegaConf.merge(config, {"tbsci_pi_base_url": "http://gateway.example:16100/v1"}), resolve=True
    )
    agent = resolved["terminal_bench_science_pi_agent"]["responses_api_agents"]["pi_agent"]
    assert agent["resources_server"]["name"] == "terminal_bench_science_pi_resources_server"
    # Pi calls the endpoint's chat completions itself: DeepSeek V4.1 Flash at effort max by default.
    assert (agent["model_server"], agent["model_base_url"]) == (None, "http://gateway.example:16100/v1")
    assert (agent["model"], agent["pi_version"], agent["model_api_key"]) == ("deepseek-flash", "0.80.10", "EMPTY")
    assert (agent["thinking"], agent["thinking_level_map"]) == ("max", {"max": "max"})
    assert agent["provider_compat"]["supportsReasoningEffort"] is True
    assert agent["provider_compat"]["maxTokensField"] == "max_tokens"
    assert (agent["context_window"], agent["max_output_tokens"], agent["timeout"]) == (1048576, 393216, 28800)
    # As a plain launch in the task container runs Pi: its own tools and prompt, no startup network checks.
    assert agent["sandbox_runtime_guards"] is False
    assert agent["sandbox_env"]["PI_OFFLINE"] == "1"
    assert (agent["sandbox_logs_dir"], agent["log_requests"]) == ("/logs/agent", True)
    assert agent["session_prompt_cache_key"] is True
    assert (agent["verify_after_agent_error"], agent["raise_oom_score_adj"]) == (True, True)
    assert agent["settings"] == {"retry": {"maxRetries": 10}}
    assert agent["concurrency"] >= 210

    # The key comes from the variable the run names, POLICY_API_KEY by default.
    monkeypatch.setenv("PI_ENDPOINT_KEY", "named-variable")
    named = OmegaConf.merge(config, {"tbsci_model_api_key_env": "PI_ENDPOINT_KEY"})
    assert named.terminal_bench_science_pi_agent.responses_api_agents.pi_agent.model_api_key == "named-variable"
    manifest = yaml.safe_load((BENCHMARK_DIR / "pi" / "manifest.yaml").read_text())
    assert (manifest["config_path"], manifest["agent_server"]) == ("../pi.yaml", "pi_agent")
    assert manifest["dataset_owner"] == "terminal_bench_science_pi_resources_server"


def test_opencode_profile_runs_opencode_in_the_task_sandbox_on_a_direct_endpoint(monkeypatch):
    config = OmegaConf.load(BENCHMARK_DIR / "opencode.yaml")
    # Not opencode_agent.yaml: its command restrictions and tool settings are Gym policy.
    assert list(config.config_paths) == [
        "benchmarks/terminal_bench_science/resources.yaml",
        "environment_servers/single_agent_turn_legacy/configs/single_agent_turn_legacy.yaml",
    ]
    resources = config.terminal_bench_science_opencode_resources_server.resources_servers.terminal_bench_4
    environment = config.terminal_bench_science_opencode.environment_servers.single_agent_turn_legacy
    assert resources.sandbox_provider_ref == "terminal_bench_science_sandbox"
    assert list(config.terminal_bench_science_sandbox) == ["opensandbox"]
    assert config.terminal_bench_science_sandbox.opensandbox.operations.background_exec is True
    assert resources.datasets[0].num_repeats == 1
    assert resources.datasets[0].jsonl_fpath == "benchmarks/terminal_bench_science/data/benchmark_codex.jsonl"
    assert environment.resources_server.name == "terminal_bench_science_opencode_resources_server"
    assert environment.agent_server.name == "terminal_bench_science_opencode_agent"

    monkeypatch.delenv("POLICY_API_KEY", raising=False)
    resolved = OmegaConf.to_container(
        OmegaConf.merge(config, {"tbsci_opencode_base_url": "http://gateway.example:16100/v1"}), resolve=True
    )
    agent = resolved["terminal_bench_science_opencode_agent"]["responses_api_agents"]["opencode_agent"]
    assert (agent["entrypoint"], agent["num_workers"]) == ("app.py", 1)
    assert agent["resources_server"]["name"] == "terminal_bench_science_opencode_resources_server"
    # OpenCode calls the endpoint's chat completions itself: DeepSeek V4.1 Flash at effort max by default.
    assert (agent["model_server"], agent["model_base_url"]) == (None, "http://gateway.example:16100/v1")
    assert (agent["model"], agent["opencode_version"], agent["model_api_key"]) == ("deepseek-flash", "1.17.8", "EMPTY")
    assert (agent["reasoning_effort"], agent["interleaved_reasoning_field"]) == ("max", "reasoning")
    assert (agent["output_token_policy"], agent["declare_model_limits"]) == ("remaining_context", False)
    # As a plain `opencode run` in the task container: everything allowed, default tools, the root workdir.
    assert agent["opencode_config"] == {"permission": "allow"}
    assert (agent["allow_root_workdir"], agent["argv_prompt_quoting"], agent["thinking"]) == (True, True, True)
    assert (agent["verify_after_agent_error"], agent["raise_oom_score_adj"]) == (True, True)
    assert (agent["timeout"], agent["concurrency"]) == (28800, 1024)

    monkeypatch.setenv("OPENCODE_ENDPOINT_KEY", "named-variable")
    named = OmegaConf.merge(config, {"tbsci_model_api_key_env": "OPENCODE_ENDPOINT_KEY"})
    assert named.terminal_bench_science_opencode_agent.responses_api_agents.opencode_agent.model_api_key == (
        "named-variable"
    )
    manifest = yaml.safe_load((BENCHMARK_DIR / "opencode" / "manifest.yaml").read_text())
    assert (manifest["config_path"], manifest["agent_server"]) == ("../opencode.yaml", "opencode_agent")
    assert manifest["dataset_owner"] == "terminal_bench_science_opencode_resources_server"


def test_claude_code_profile_runs_claude_code_as_harbor_does_in_the_task_sandbox(monkeypatch):
    config = OmegaConf.load(BENCHMARK_DIR / "claude_code.yaml")
    assert list(config.config_paths) == [
        "benchmarks/terminal_bench_science/resources.yaml",
        "responses_api_agents/claude_code_agent/configs/claude_code_agent.yaml",
        "environment_servers/single_agent_turn_legacy/configs/single_agent_turn_legacy.yaml",
    ]
    resources = config.terminal_bench_science_claude_code_resources_server.resources_servers.terminal_bench_4
    environment = config.terminal_bench_science_claude_code.environment_servers.single_agent_turn_legacy
    assert resources.sandbox_provider_ref == "terminal_bench_science_sandbox"
    assert list(config.terminal_bench_science_sandbox) == ["opensandbox"]
    assert config.terminal_bench_science_sandbox.opensandbox.operations.background_exec is True
    assert resources.datasets[0].num_repeats == 1
    assert resources.datasets[0].jsonl_fpath == "benchmarks/terminal_bench_science/data/benchmark_codex.jsonl"
    assert environment.resources_server.name == "terminal_bench_science_claude_code_resources_server"
    assert environment.agent_server.name == "terminal_bench_science_claude_code_agent"

    # The model and its client settings come from the run config (DeepSeek V4.1 Flash here).
    monkeypatch.delenv("POLICY_API_KEY", raising=False)
    overrides = {
        "policy_model_name": "deepseek-flash",
        "tbsci_anthropic_base_url": "http://messages.example:26600",
        "tbsci_claude_model": "deepseek-flash[1m]",
        "tbsci_reasoning_effort": "max",
        "tbsci_claude_max_output_tokens": 128000,
        "tbsci_claude_env": {"API_TIMEOUT_MS": "3600000", "CLAUDE_CODE_AUTO_COMPACT_WINDOW": "786432"},
    }
    resolved = OmegaConf.to_container(OmegaConf.merge(config, overrides), resolve=True)
    agent = resolved["terminal_bench_science_claude_code_agent"]["responses_api_agents"]["claude_code_agent"]
    assert agent["resources_server"]["name"] == "terminal_bench_science_claude_code_resources_server"
    assert (agent["model_server"], agent["anthropic_base_url"]) == (None, "http://messages.example:26600")
    assert (agent["model"], agent["claude_code_version"], agent["anthropic_api_key"]) == (
        "deepseek-flash[1m]",
        "2.1.207",
        "EMPTY",
    )
    assert (agent["reasoning_effort"], agent["max_output_tokens"]) == ("max", 128000)
    assert agent["extra_env"]["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] == "786432"
    # Harbor's launch: no turn limit, no --bare, its dependency step, the instruction on stdin, the root workdir.
    assert (agent["max_turns"], agent["bare"]) == (None, False)
    assert (agent["harbor_system_dependencies"], agent["instruction_on_stdin"], agent["allow_root_workdir"]) == (
        True,
        True,
        True,
    )
    assert (agent["timeout"], agent["concurrency"]) == (28800, 1024)

    defaults = OmegaConf.to_container(
        OmegaConf.merge(config, {"policy_model_name": "served"}).terminal_bench_science_claude_code_agent, resolve=True
    )["responses_api_agents"]["claude_code_agent"]
    assert (defaults["model"], defaults["reasoning_effort"], defaults["extra_env"]) == ("served", None, {})
    manifest = yaml.safe_load((BENCHMARK_DIR / "claude_code" / "manifest.yaml").read_text())
    assert (manifest["config_path"], manifest["agent_server"]) == ("../claude_code.yaml", "claude_code_agent")
    assert manifest["dataset_owner"] == "terminal_bench_science_claude_code_resources_server"
