# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Invoke the unmodified author parser and isolated perception scorer.

Source contract: https://github.com/zelaix/VS-Bench, MIT license, revision
2c3531cdf91d1b620b4a9015126a242eb305a4d0, agents/prompt_agent.py and
eval/strategic_reasoning.py and eval/perception.py. Gameplay is graded from
the original runner's terminal returns.
"""

import asyncio
import json
import math
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

from pydantic import ConfigDict, PrivateAttr

from benchmarks.vs_bench.normalize_gameplay import normalized_gameplay_approx, normalized_pong_approx
from benchmarks.vs_bench.paper_gameplay_schedule import paper_competitive_episodes
from benchmarks.vs_bench.prepare import AUTHOR_REVISION, DATASET_REVISION, GAMES, validate_source
from benchmarks.vs_bench.reference_identity import validate_author_checkout
from benchmarks.vs_bench.session import get_evidence
from nemo_gym.server_runtime import (
    BaseResourcesServerConfig,
    BaseVerifyRequest,
    BaseVerifyResponse,
    SimpleResourcesServer,
)
from nemo_gym.utils import is_nemo_gym_fastapi_entrypoint
from nemo_gym.verification import VerifierFixture


class VSBenchReferenceConfig(BaseResourcesServerConfig):
    author_root: str
    author_python: str
    bwrap_path: str | None = None
    dataset_root: str | None = None
    author_venv: str | None = None
    author_python_root: str | None = None
    max_scorers: int = 8
    scorer_timeout_seconds: float = 60


class VSBenchReasoningRequest(BaseVerifyRequest):
    model_config = ConfigDict(extra="allow")
    verifier_metadata: dict[str, Any]
    author_answer: str | None = None


class VSBenchSessionVerifyResponse(BaseVerifyResponse):
    model_config = ConfigDict(extra="allow")


class VSBenchReasoningResponse(VSBenchReasoningRequest, BaseVerifyResponse):
    action: int | None = None
    parse_outcome: str | None = None
    author_source_variant: str


class VSBenchReferenceServer(SimpleResourcesServer):
    config: VSBenchReferenceConfig
    _scorer_semaphore: asyncio.Semaphore = PrivateAttr()
    _author_source_variant: str = PrivateAttr()

    def model_post_init(self, context: Any, /) -> None:
        super().model_post_init(context)
        if self.config.max_scorers < 1 or self.config.scorer_timeout_seconds <= 0:
            raise ValueError("Scorer concurrency and timeout must be positive")
        self._author_source_variant = validate_author_checkout(self.config.author_root, self.config.author_python)
        sandbox_fields = (
            self.config.bwrap_path,
            self.config.dataset_root,
            self.config.author_venv,
            self.config.author_python_root,
        )
        if any(sandbox_fields):
            if not all(sandbox_fields) or any(not Path(path).is_absolute() for path in sandbox_fields if path):
                raise ValueError("Perception requires all absolute sandbox runtime paths")
            if not Path(self.config.bwrap_path).is_file():
                raise ValueError("Bubblewrap executable is missing")
            validate_source(Path(self.config.dataset_root), ("perception",), GAMES)
        self._scorer_semaphore = asyncio.Semaphore(self.config.max_scorers)

    async def score_perception(self, metadata: dict[str, Any], answer: str) -> float:
        if not all(
            (self.config.bwrap_path, self.config.dataset_root, self.config.author_venv, self.config.author_python_root)
        ):
            raise ValueError("Perception sandbox is not configured")
        game, index = metadata.get("game"), metadata.get("row_index")
        limit = 300 if game == "knights_archers_zombies" else 400
        if game not in GAMES or not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < limit:
            raise ValueError("Invalid perception game or row")
        adapter = Path(__file__).resolve().parents[2] / "benchmarks/vs_bench"
        env = {
            "PATH": os.defpath,
            "BWRAP": self.config.bwrap_path,
            "AUTHOR_ROOT": self.config.author_root,
            "DATASET_ROOT": self.config.dataset_root,
            "AUTHOR_VENV": self.config.author_venv,
            "AUTHOR_PYTHON_ROOT": self.config.author_python_root,
            "ADAPTER_ROOT": str(adapter),
            "VS_BENCH_GAME": game,
        }
        async with self._scorer_semaphore:
            process = await asyncio.create_subprocess_exec(
                "/bin/bash",
                str(adapter / "score_in_bwrap.sh"),
                env=env,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout, stderr = await asyncio.wait_for(
                    process.communicate(json.dumps({"game": game, "row_index": index, "answer": answer}).encode()),
                    timeout=self.config.scorer_timeout_seconds,
                )
            finally:
                if process.returncode is None:
                    process.kill()
                    await process.wait()
        if process.returncode:
            raise RuntimeError(
                f"Isolated author perception scorer failed for {game} row {index} "
                f"(exit {process.returncode}); the track is incomplete: {stderr.decode(errors='replace')[-2000:]}"
            )
        result = json.loads(stdout)
        return float(result["reward"])

    async def score_attempt(self, metadata: dict[str, Any], answer: str) -> dict[str, Any]:
        if metadata.get("track") != "reasoning":
            raise ValueError("Only reference reasoning parsing is supported")
        if metadata.get("author_revision") != AUTHOR_REVISION:
            raise ValueError("Wrong reference revision")
        if metadata.get("dataset_revision") != DATASET_REVISION:
            raise ValueError("Wrong dataset revision")
        worker = Path(__file__).resolve().parents[2] / "benchmarks/vs_bench/reference_reasoning.py"
        payload = {
            "game": metadata["game"],
            "answer": answer,
            "legal_actions": metadata["next_legal_actions"],
            "next_action": metadata["next_action"],
        }
        env = {
            "PATH": os.defpath,
            "PYGAME_HIDE_SUPPORT_PROMPT": "1",
            "MPLBACKEND": "Agg",
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
        }
        async with self._scorer_semaphore:
            process = await asyncio.create_subprocess_exec(
                self.config.author_python,
                str(worker),
                self.config.author_root,
                cwd=self.config.author_root,
                env=env,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout, stderr = await asyncio.wait_for(
                    process.communicate(json.dumps(payload).encode()), timeout=self.config.scorer_timeout_seconds
                )
            finally:
                if process.returncode is None:
                    process.kill()
                    await process.wait()
        if process.returncode:
            raise RuntimeError(
                f"Unmodified VS-Bench reasoning parser failed: {stderr.decode(errors='replace')[-2000:]}"
            )
        return json.loads(stdout)

    async def verify(self, body: VSBenchReasoningRequest) -> VSBenchSessionVerifyResponse | VSBenchReasoningResponse:
        metadata = body.verifier_metadata
        evidence = get_evidence(body.response)
        if evidence is not None:
            if metadata.get("author_revision") != AUTHOR_REVISION:
                raise ValueError("Wrong reference revision")
            data = body.model_dump(exclude={"author_answer"})
            if metadata["track"] == "gameplay":
                returns = evidence["terminal_returns"]
                seats = evidence["model_seats"]
                return VSBenchSessionVerifyResponse(
                    **data,
                    reward=sum(float(row[seats[0]]) for row in returns) / len(returns),
                    **evidence,
                    reward_definition="mean return of first model-controlled seat; raw, not normalized",
                    response_scope="suite_summary",
                )
            if evidence["author_source_variant"] != self._author_source_variant:
                raise ValueError("Agent and scorer source variants differ")
            if metadata.get("dataset_revision") != DATASET_REVISION:
                raise ValueError("Wrong dataset revision")
            if metadata["track"] == "perception":
                reward = await self.score_perception(metadata, evidence["author_answer"])
            elif metadata["track"] == "reasoning":
                reward = float(evidence["action"] in metadata["next_action"])
            else:
                raise ValueError("Unknown VS-Bench track")
            result_fields = {key: value for key, value in evidence.items() if key != "author_answer"}
            return VSBenchSessionVerifyResponse(**data, reward=reward, **result_fields)
        if metadata.get("track") == "perception":
            if (
                metadata.get("author_revision") != AUTHOR_REVISION
                or metadata.get("dataset_revision") != DATASET_REVISION
            ):
                raise ValueError("Wrong reference revision")
            answer = body.author_answer if body.author_answer is not None else body.response.output_text
            return VSBenchReasoningResponse(
                **body.model_dump(),
                reward=await self.score_perception(metadata, answer),
                author_source_variant=self._author_source_variant,
            )
        result = await self.score_attempt(body.verifier_metadata, body.response.output_text)
        if result["outcome"] == "retryable_format_error":
            # The upstream agent retries invalid answers. A single-shot scorer
            # must not silently score this as a final model failure.
            raise ValueError("Reference action is invalid; the author agent retry loop is required")
        return VSBenchReasoningResponse(
            **body.model_dump(),
            reward=float(result["correct"]),
            action=result["action"],
            parse_outcome=result["outcome"],
            author_source_variant=self._author_source_variant,
        )

    def _gameplay_metrics(self, tasks: list[list[dict[str, Any]]]) -> dict[str, Any]:
        metrics: dict[str, Any] = {}
        grouped: dict[str, list[dict[str, Any]]] = {}
        for task in tasks:
            if len(task) != 1:
                raise ValueError("Gameplay expects one result per task")
            result = task[0]
            game = (result.get("verifier_metadata") or {}).get("game")
            if game not in GAMES:
                raise ValueError("Invalid gameplay game")
            grouped.setdefault(game, []).append(result)
        complete = 0
        paper_complete: set[str] = set()
        normalized_scores: dict[str, float] = {}
        for game, results in grouped.items():
            paper = [r for r in results if (r.get("verifier_metadata") or {}).get("paper_episode") is not None]
            if paper:
                if len(paper) != len(results) or game not in ("kuhn_poker", "breakthrough"):
                    raise ValueError("Mixed gameplay protocols")
                expected = {tuple(asdict(item).values()) for item in paper_competitive_episodes(game)}
                keys = ("game", "block", "index", "environment_seed", "model_seat")
                actual = []
                for row in paper:
                    meta = row["verifier_metadata"]
                    ep = meta["paper_episode"]
                    if meta.get("protocol") != "paper_competitive_v1" or set(ep) != set(keys):
                        raise ValueError("Invalid paper episode metadata")
                    identity = tuple(ep[k] for k in keys)
                    if identity not in expected or row["model_seats"] != [ep["model_seat"]]:
                        raise ValueError("Incorrect paper episode identity or seat")
                    actual.append(identity)
                if len(actual) != len(set(actual)):
                    raise ValueError("Duplicate paper episodes")
                metrics[f"vs_bench/gameplay/{game}/episodes"] = len(actual)
                if set(actual) != expected:
                    continue
                paper_complete.add(game)
                reward = sum(float(r["reward"]) for r in paper) / len(paper)
                if game == "kuhn_poker":
                    for block in range(10):
                        values = [
                            float(r["reward"])
                            for r in paper
                            if r["verifier_metadata"]["paper_episode"]["block"] == block
                        ]
                        metrics[f"vs_bench/gameplay/kuhn_poker/block_{block}/raw_mean"] = sum(values) / len(values)
            else:
                if len(results) != 1:
                    raise ValueError("Duplicate gameplay suites")
                result = results[0]
                returns = result["terminal_returns"]
                seats = result["model_seats"]
                reward = float(result["reward"])
                metrics[f"vs_bench/gameplay/{game}/episodes"] = len(returns)
                if (result.get("verifier_metadata") or {}).get("protocol") == "paper_competitive_v1":
                    if game in ("kuhn_poker", "breakthrough"):
                        raise ValueError("Paper competitive games require per-episode identities")
                    if len(returns) != 10:
                        continue
                    paper_complete.add(game)
                if game in ("coin_dilemma", "monster_hunt", "battle_of_the_colors"):
                    if sorted(seats) != [0, 1] or not returns or any(len(row) <= 1 for row in returns):
                        raise ValueError("Mixed-motive scores require both model seats")
                    means = [sum(float(row[seat]) for row in returns) / len(returns) for seat in (0, 1)]
                    for seat, value in enumerate(means):
                        metrics[f"vs_bench/gameplay/{game}/raw_seat_{seat}_return"] = value
                    reward = sum(means) / 2
                    metrics[f"vs_bench/gameplay/{game}/raw_two_seat_mean"] = reward
            complete += 1
            if paper:
                metrics[f"vs_bench/gameplay/{game}/raw_model_seat_return"] = reward
            elif game not in ("coin_dilemma", "monster_hunt", "battle_of_the_colors"):
                metrics[f"vs_bench/gameplay/{game}/raw_first_model_seat_return"] = reward
            if game == "atari_pong":
                returns, steps, seats = result["terminal_returns"], result["episode_steps"], result["model_seats"]
                if not returns or len(returns) != len(steps) or len(seats) != 1:
                    raise ValueError("Pong requires paired episode returns and steps for one model seat")
                seat = seats[0]
                points = sum(float(row[seat]) for row in returns) / len(returns)
                survival = sum(float(step) for step in steps) / len(steps)
                metrics["vs_bench/gameplay/atari_pong/model_points"] = points
                metrics["vs_bench/gameplay/atari_pong/survival_steps"] = survival
                score = normalized_pong_approx(points, survival)
            else:
                score = normalized_gameplay_approx(game, reward)
            metrics[f"vs_bench/gameplay/{game}/normalized_approx"] = score
            normalized_scores[game] = score
        metrics["vs_bench/gameplay/games_completed"] = complete
        if paper_complete == set(GAMES) and set(normalized_scores) == set(GAMES):
            metrics["vs_bench/gameplay/normalized_equal_game_mean_approx"] = sum(normalized_scores.values()) / len(
                GAMES
            )
        return metrics

    def _reference_metrics(self, tasks: list[list[dict[str, Any]]]) -> dict[str, Any]:
        """Report author scores per game and a macro only at full coverage."""
        scores: dict[str, dict[int, float]] = {game: {} for game in GAMES}
        track = None
        source_variant = None
        for task in tasks:
            if len(task) != 1:
                raise ValueError("Reference evaluation expects one rollout per question")
            result = task[0]
            variant = result.get("author_source_variant")
            if variant not in ("upstream", "kaz_numpy_labels_v1") or (
                source_variant is not None and source_variant != variant
            ):
                raise ValueError("Missing or mixed VS-Bench source variant")
            source_variant = variant
            metadata = result.get("verifier_metadata") or {}
            row_track = metadata.get("track")
            if row_track not in ("reasoning", "perception") or (track is not None and row_track != track):
                raise ValueError("A score aggregate must contain one benchmark track")
            track = row_track
            game = metadata.get("game")
            index = metadata.get("row_index")
            reward = result.get("reward")
            limit = 300 if track == "perception" and game == "knights_archers_zombies" else 400
            if game not in scores or not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < limit:
                raise ValueError("Invalid game or row identity")
            if index in scores[game] or not isinstance(reward, (int, float)) or not math.isfinite(reward):
                raise ValueError("Duplicate question or invalid reward")
            if track == "reasoning" and reward not in (0, 0.0, 1, 1.0):
                raise ValueError("Invalid reasoning reward")
            scores[game][index] = float(reward)
        if track is None:
            return {}
        metric = "accuracy" if track == "reasoning" else "score"
        metrics: dict[str, Any] = {}
        for game, values in scores.items():
            metrics[f"vs_bench/{track}/{game}/count"] = len(values)
            if values:
                metrics[f"vs_bench/{track}/{game}/{metric}"] = sum(values.values()) / len(values)
        complete = all(
            set(values) == set(range(300 if track == "perception" and game == "knights_archers_zombies" else 400))
            for game, values in scores.items()
        )
        metrics[f"vs_bench/{track}/full_coverage"] = complete
        if complete:
            metrics[f"vs_bench/{track}/macro_{metric}"] = sum(sum(v.values()) / len(v) for v in scores.values()) / len(
                scores
            )
        return metrics

    def compute_metrics(self, tasks: list[list[dict[str, Any]]]) -> dict[str, Any]:
        if tasks and tasks[0][0]["verifier_metadata"]["track"] == "gameplay":
            return self._gameplay_metrics(tasks)
        return self._reference_metrics(tasks)

    def get_key_metrics(self, agent_metrics: dict[str, Any]) -> dict[str, Any]:
        keys = (
            "vs_bench/gameplay/normalized_equal_game_mean_approx",
            "vs_bench/reasoning/macro_accuracy",
            "vs_bench/perception/macro_score",
        )
        return {key: agent_metrics[key] for key in keys if key in agent_metrics}


def _fixture_server() -> VSBenchReferenceServer:
    """Use the real upstream parser prepared by the component test setup."""
    from unittest.mock import MagicMock

    from nemo_gym.client import ServerClient
    from resources_servers.vs_bench_reference.fixture_runtime import verifier_paths

    source, python = verifier_paths()
    client = MagicMock(spec=ServerClient)
    client.global_config_dict = {}
    config = VSBenchReferenceConfig(
        name="vs_bench_reference_fixture",
        host="127.0.0.1",
        port=8080,
        entrypoint="",
        author_root=str(source),
        author_python=str(python),
    )
    return VSBenchReferenceServer(config=config, server_client=client)


VERIFIER_FIXTURE = VerifierFixture(
    server_factory=_fixture_server,
    request_model=VSBenchReasoningRequest,
    cases_path=Path(__file__).parent / "tests" / "verifier_cases.jsonl",
)


if __name__ == "__main__":
    VSBenchReferenceServer.run_webserver()
elif is_nemo_gym_fastapi_entrypoint(__file__):
    app = VSBenchReferenceServer.run_webserver()
