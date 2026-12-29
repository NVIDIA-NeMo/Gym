# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native simulator smoke; not a model rollout or full-suite qualification."""

import math

import numpy as np
import pytest


gym_v = pytest.importorskip("gym_v")


def test_real_frozenlake_reset_and_step() -> None:
    env = gym_v.make("Games/FrozenLake-v0", size=4, num_holes=3, tile_size=32)
    try:
        observations, _ = env.reset(seed=900000)
        assert observations["agent_0"].image is not None
        observations, rewards, terminated, truncated, _ = env.step({"agent_0": "[up]"})
        assert observations["agent_0"].image is not None
        assert math.isfinite(rewards["agent_0"])
        assert isinstance(terminated["__all__"], (bool, np.bool_))
        assert isinstance(truncated["__all__"], (bool, np.bool_))
    finally:
        env.close()


def test_real_frozenlake_invalid_action_is_normal_feedback() -> None:
    env = gym_v.make("Games/FrozenLake-v0", size=4, num_holes=3, tile_size=32)
    try:
        env.reset(seed=900000)
        observations, rewards, _, _, info = env.step({"agent_0": "not-an-action"})
        assert observations["agent_0"].image is not None
        assert math.isfinite(rewards["agent_0"])
        assert info["agent_0"]["invalid_action"]
    finally:
        env.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "env_id",
    [
        "Spatial/Empty-v0",
        "Spatial/DoorKey-v0",
        "Spatial/DynamicObstacles-v0",
        "Spatial/FourRooms2D-v0",
        "Spatial/LavaGap-v0",
        "Spatial/MultiRoom-v0",
        "Spatial/Unlock-v0",
    ],
)
async def test_spatial_invalid_action_counts_toward_horizon_without_mask(monkeypatch, env_id) -> None:
    from resources_servers.gym_v import app as gymv_app
    from resources_servers.gym_v.schemas import GymVCloseRequest, GymVSeedSessionRequest, GymVStepRequest
    from resources_servers.gym_v.tests.test_server import _request, _row, _server, _verify_request

    provider_make = gym_v.make
    server = _server(monkeypatch, None)
    monkeypatch.setattr(gymv_app.gym_v, "make", provider_make)
    row = _row(env_id=env_id, horizon_cap=2)
    seeded = await server.seed_session(_request(), GymVSeedSessionRequest(task_row=row))
    env = server.env_id_to_env[seeded.env_id]
    initial_native_steps = env.unwrapped._minigrid_env.unwrapped.step_count
    try:
        first = await server.step(_request(), GymVStepRequest(env_id=seeded.env_id, action_string="not-an-action"))
        assert first.done is False
        assert "Invalid action" in first.obs[0].content[0]["text"]
        second = await server.step(_request(), GymVStepRequest(env_id=seeded.env_id, action_string="not-an-action"))
        assert second.done is True
        assert second.horizon_terminated is True
        assert server.env_id_to_turn_count[seeded.env_id] == 2
        assert env.unwrapped._minigrid_env.unwrapped.step_count == initial_native_steps
    finally:
        await server.close(_request(), GymVCloseRequest(env_id=seeded.env_id))
    verified = await server.verify(_request(), _verify_request(seeded.env_id))
    assert verified.reward == 0.0
    assert verified.mask_sample is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("ending", "reward_mode", "expected"),
    [
        ("game_actions", "training", 19 / 39),
        ("invalid_action", "training", 18 / 39),
        ("model_calls", "training", 18 / 39),
        ("early_close", "training", 0),
        ("game_actions", "task_success", 0),
        ("solved", "training", 1),
    ],
)
async def test_minesweeper_horizon_credit(monkeypatch, ending, reward_mode, expected):
    from fastapi import HTTPException

    from resources_servers.gym_v import app as gymv_app
    from resources_servers.gym_v.schemas import GymVCloseRequest, GymVSeedSessionRequest, GymVStepRequest
    from resources_servers.gym_v.tests.test_server import _request, _row, _server, _verify_request

    provider_make = gym_v.make
    server = _server(monkeypatch, None, reward_mode=reward_mode)
    monkeypatch.setattr(gymv_app.gym_v, "make", provider_make)
    row = _row(
        env_id="Games/Minesweeper-v0",
        seed=300236,
        horizon_cap=100 if ending == "solved" else 20,
        success_criterion={"type": "terminal_step_reward", "comparison": "equal", "threshold": 1.0},
    )
    seeded = await server.seed_session(_request(), GymVSeedSessionRequest(task_row=row))
    session = seeded.env_id
    game = server.env_id_to_env[session].unwrapped._ta_env

    async def play(action):
        return await server.step(_request(), GymVStepRequest(env_id=session, action_string=action))

    result = await play("[4 4]")
    assert result.reward == 0 and not result.done
    # Reveal numbered safe cells singly to obtain an exact nonterminal progress fraction.
    for _ in range(19 if ending == "game_actions" else 18):
        r, c = next((r, c) for r in range(8) for c in range(8) if game.grid[r][c] > 0 and not game.revealed[r][c])
        result = await play(f"[{r} {c}]")
    if ending == "invalid_action":
        result = await play("[4 4]")
    if ending == "solved":
        while not result.done:
            r, c = next((r, c) for r in range(8) for c in range(8) if game.grid[r][c] >= 0 and not game.revealed[r][c])
            result = await play(f"[{r} {c}]")
        assert result.reward == 1 and not result.horizon_terminated
    elif ending in {"game_actions", "invalid_action"}:
        assert result.done and result.horizon_terminated
        assert result.reward == pytest.approx(19 / 39 if ending == "game_actions" else 18 / 39)
    else:
        assert not result.done and result.reward == 0
    if result.done:
        with pytest.raises(HTTPException) as exc:
            await play("[4 4]")
        assert exc.value.status_code == 409
    close = GymVCloseRequest(env_id=session, horizon_terminated=ending == "model_calls")
    for _ in range(2):
        assert (await server.close(_request(), close)).success
    verified = await server.verify(_request(), _verify_request(session))
    assert verified.reward == pytest.approx(expected)
    assert verified.task_success is (ending == "solved")
    assert not verified.mask_sample


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["actions", "calls", "early_close", "binary"])
@pytest.mark.parametrize(
    ("game", "actions", "expected"),
    [
        ("WordSearch", None, 1 / 5),
        ("WordSearch", ["valid_first"], 1 / 5),
        ("WordSearch", ["invalid_first"], 0),
        ("WordSearch", ["two_words"], 1 / 5),
        ("TowerOfHanoiMultiTurn", ["[A C]", "[A B]", "[C B]", "[A C]"], 1 / 3),
        ("RushHour", ["[X+]"], 1 / 4),
        ("PegJump", ["[4 1]"], 1 / 13),
    ],
)
async def test_partial_credit_at_cutoff(monkeypatch, game, actions, expected, ending):
    from resources_servers.gym_v import app as gymv_app
    from resources_servers.gym_v.schemas import GymVCloseRequest, GymVSeedSessionRequest, GymVStepRequest
    from resources_servers.gym_v.tests.test_server import _request, _row, _server, _verify_request

    if game == "WordSearch":
        import nltk

        # TextArena attempts to download on import even if the corpus is installed.
        try:
            nltk.data.find("corpora/words")
        except LookupError:
            pytest.skip("Preinstalled NLTK words corpus required")
        monkeypatch.setattr(nltk, "download", lambda *a, **kw: True)

    provider_make = gym_v.make
    server = _server(monkeypatch, None, reward_mode="task_success" if ending == "binary" else "training")
    monkeypatch.setattr(gymv_app.gym_v, "make", provider_make)
    cap = ending in {"actions", "binary"}
    action_count = len(actions) if actions else 1
    row = _row(
        env_id=f"Games/{game}-v0",
        seed=300008,
        horizon_cap=action_count if cap else action_count + 1,
        success_criterion={"type": "terminal_step_reward", "comparison": "equal", "threshold": 1.0},
    )
    seeded = await server.seed_session(_request(), GymVSeedSessionRequest(task_row=row))
    session = seeded.env_id
    if game == "WordSearch":
        placed = server.env_id_to_env[session].unwrapped._ta_env.placed_words

        def coordinates(word, position):
            r, c, direction = position
            dr, dc = (0, len(word) - 1) if direction == "across" else (len(word) - 1, 0)
            return f"[{r} {c} {r + dr} {c + dc}]"

        words = iter(placed.items())
        move = coordinates(*next(words))
        if actions == ["valid_first"]:
            move += "[99 0 0 0]"
        elif actions == ["invalid_first"]:
            move = "[99 0 0 0]" + move
        elif actions == ["two_words"]:
            move += coordinates(*next(words))
        actions = [move]
    for action in actions:
        result = await server.step(_request(), GymVStepRequest(env_id=session, action_string=action))
    if game == "WordSearch":
        assert len(server.env_id_to_env[session].unwrapped._ta_env.correct_words) == int(expected > 0)
    assert result.horizon_terminated is cap and result.done is cap
    assert result.reward == pytest.approx(expected if cap else 0)
    close = GymVCloseRequest(env_id=session, horizon_terminated=ending == "calls")
    for _ in range(2):
        assert (await server.close(_request(), close)).success
    verified = await server.verify(_request(), _verify_request(session))
    assert verified.reward == pytest.approx(expected if ending in {"actions", "calls"} else 0)
    assert verified.task_success is False and not verified.mask_sample


@pytest.mark.asyncio
@pytest.mark.parametrize("actions", [[], ["H-"], ["H-", "B+"], ["[X+]"], ["[A+]"], ["[X-]"], ["[A+]", "bad", "bad"]])
async def test_rushhour_no_free_reward_for_initial_position(monkeypatch, actions):
    from resources_servers.gym_v import app as gymv_app
    from resources_servers.gym_v.schemas import GymVCloseRequest, GymVSeedSessionRequest, GymVStepRequest
    from resources_servers.gym_v.tests.test_server import _request, _row, _server, _verify_request

    provider_make = gym_v.make
    server = _server(monkeypatch, None)
    monkeypatch.setattr(gymv_app.gym_v, "make", provider_make)
    row = _row(env_id="Games/RushHour-v0", seed=300017, horizon_cap=max(1, len(actions)))
    seeded = await server.seed_session(_request(), GymVSeedSessionRequest(task_row=row))
    session = seeded.env_id
    assert server.env_id_to_env[session].unwrapped._ta_env._get_percentage_completion() == 0.5
    for action in actions:
        result = await server.step(_request(), GymVStepRequest(env_id=session, action_string=action))
        assert result.reward == 0
    await server.close(_request(), GymVCloseRequest(env_id=session, horizon_terminated=not actions))
    verified = await server.verify(_request(), _verify_request(session))
    assert verified.reward == 0 and not verified.mask_sample


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["actions", "calls", "provider"])
@pytest.mark.parametrize(("seed", "action", "expected"), [(300017, "[A+]", 0.0), (300023, "[X+]", 1 / 3)])
async def test_rushhour_credit_for_remaining_distance(monkeypatch, ending, seed, action, expected):
    from resources_servers.gym_v import app as gymv_app
    from resources_servers.gym_v.schemas import GymVCloseRequest, GymVSeedSessionRequest, GymVStepRequest
    from resources_servers.gym_v.tests.test_server import _request, _row, _server, _verify_request

    provider_make = gym_v.make
    server = _server(monkeypatch, None)
    monkeypatch.setattr(gymv_app.gym_v, "make", provider_make)
    row = _row(env_id="Games/RushHour-v0", seed=seed, horizon_cap=1 if ending == "actions" else 10)
    seeded = await server.seed_session(_request(), GymVSeedSessionRequest(task_row=row))
    session = seeded.env_id
    for move in [action, "bad", "bad"] if ending == "provider" else [action]:
        result = await server.step(_request(), GymVStepRequest(env_id=session, action_string=move))
    assert result.done is (ending != "calls")
    assert result.reward == pytest.approx(0 if ending == "calls" else expected)
    await server.close(_request(), GymVCloseRequest(env_id=session, horizon_terminated=ending == "calls"))
    verified = await server.verify(_request(), _verify_request(session))
    assert verified.reward == pytest.approx(expected) and not verified.mask_sample


@pytest.mark.asyncio
async def test_hanoi_terminal_win_survives_trailing_invalid_move(monkeypatch):
    from resources_servers.gym_v import app as gymv_app
    from resources_servers.gym_v.schemas import GymVCloseRequest, GymVSeedSessionRequest, GymVStepRequest
    from resources_servers.gym_v.tests.test_server import _request, _row, _server, _verify_request

    provider_make = gym_v.make
    server = _server(monkeypatch, None, reward_mode="task_success")
    monkeypatch.setattr(gymv_app.gym_v, "make", provider_make)
    row = _row(
        env_id="Games/TowerOfHanoiMultiTurn-v0",
        seed=300008,
        horizon_cap=10,
        success_criterion={"type": "terminal_step_reward", "comparison": "equal", "threshold": 1.0},
    )
    seeded = await server.seed_session(_request(), GymVSeedSessionRequest(task_row=row))
    session = seeded.env_id
    moves = "[A C][A B][C B][A C][B A][B C][A C][B C]"
    result = await server.step(_request(), GymVStepRequest(env_id=session, action_string=moves))
    assert result.done and result.reward == 1
    await server.close(_request(), GymVCloseRequest(env_id=session))
    verified = await server.verify(_request(), _verify_request(session))
    assert verified.task_success and verified.reward == 1 and not verified.mask_sample
