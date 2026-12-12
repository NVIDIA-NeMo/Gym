# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Task-owned metadata for the three VS-Bench tracks."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator


def verifier_field(default=...):
    return Field(default, json_schema_extra={"legacy_location": "verifier_metadata"})


class TrackData(BaseModel):
    model_config = ConfigDict(extra="allow")
    game: Literal[
        "hanabi",
        "overcooked",
        "knights_archers_zombies",
        "breakthrough",
        "kuhn_poker",
        "atari_pong",
        "simple_push",
        "coin_dilemma",
        "monster_hunt",
        "battle_of_the_colors",
    ] = verifier_field()
    author_revision: str = verifier_field()


class OfflineTrack(TrackData):
    benchmark: Literal["vs_bench"] = verifier_field()
    row_index: Annotated[int, Field(ge=0, lt=400)] = verifier_field()
    dataset_revision: str = verifier_field()
    source_prompt_text: dict[str, str] = verifier_field()


class ReasoningTask(OfflineTrack):
    track: Literal["reasoning"] = verifier_field()
    next_action: list[int] = verifier_field()
    next_legal_actions: dict[str, JsonValue] = verifier_field()


class PerceptionTask(OfflineTrack):
    track: Literal["perception"] = verifier_field()
    label: JsonValue = verifier_field()
    source_index: JsonValue = verifier_field(None)


class PaperEpisode(BaseModel):
    model_config = ConfigDict(extra="forbid")
    game: Literal["breakthrough", "kuhn_poker"]
    block: Annotated[int, Field(ge=0)]
    index: Annotated[int, Field(ge=0)]
    environment_seed: int
    model_seat: Literal[0, 1]


class GameplayTask(TrackData):
    track: Literal["gameplay"] = verifier_field()
    protocol: Literal["paper_competitive_v1"] = verifier_field()
    paper_episode: PaperEpisode | None = verifier_field(None)

    @model_validator(mode="after")
    def check_competitive_episode(self) -> "GameplayTask":
        if (self.game in ("kuhn_poker", "breakthrough")) != (self.paper_episode is not None):
            raise ValueError("Competitive gameplay rows require a paper episode; other games use one suite row")
        if self.paper_episode is not None and self.paper_episode.game != self.game:
            raise ValueError("Paper episode game differs from the row's game")
        return self


TaskData = Annotated[ReasoningTask | PerceptionTask | GameplayTask, Field(discriminator="track")]
