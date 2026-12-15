# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tell when the runs `gym eval compare` reads used different models besides the policy model.

A judge or a user simulator is a setting of the run, not of its taskset. Each run's provenance file records the models
its config names (`RunProvenance.models`), so two runs of one taskset compare their policies only when those other
models match as well. The check covers the model settings provenance records; a judge set under another key is not
compared.
"""

from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import ValidationError

from nemo_gym.config.config_types import ConfigError
from nemo_gym.config.global_config import (
    AGENT_SERVER_TYPE_KEY_NAME,
    MODEL_SERVER_TYPE_KEY_NAME,
    POLICY_MODEL_KEY_NAME,
    POLICY_MODEL_NAME_KEY_NAME,
)
from nemo_gym.eval.comparison.rollout_rows import EntryRecords
from nemo_gym.eval.comparison.schema import RunFile
from nemo_gym.rollouts.provenance import TOP_LEVEL_PATH, RunProvenance
from nemo_gym.rollouts.rollout_records import resolve_rollout_path
from nemo_gym.utils.path_utils import provenance_path_for


# Of the model settings provenance records, the one an agent server sets for a model besides the one it drives: the
# judge an agent that grades its own answers judges with.
_AGENT_JUDGE_MODEL_KEY = "judge_model_name"
# Where a config sets a model: the config path of the node that holds the setting, and the setting's key.
Setting = tuple[str, str]
# The compared agent's own judge, whatever the agent is called on each side. No config path is empty.
_COMPARED_AGENT_JUDGE: Setting = ("", _AGENT_JUDGE_MODEL_KEY)


@dataclass(frozen=True)
class SideModels:
    """The models one side of a comparison used besides its policy, and the sources whose provenance cannot say.

    ``models`` maps each setting that names a model outside the policy's servers to the models the readable sources
    name in it. ``repeats_policy`` holds the settings outside model servers that name only the side's policy models,
    such as a resources server that runs the policy or a judge that defaults to it; whether they follow the policy
    depends on the other side, and a judge is compared either way (``different_models_check``). ``unknown_reasons`` says, for each source whose provenance cannot say, why; a side
    with one is incomplete, and a model missing from it may be one it used.
    """

    models: dict[Setting, frozenset[str]] = field(default_factory=dict)
    repeats_policy: frozenset[Setting] = frozenset()
    unknown_reasons: tuple[str, ...] = ()


def comparison_provenance_path(rollouts_jsonl_fpath: Path) -> Path | None:
    """The provenance file of the run a rollouts path names, an alias of it included, or None when that is ambiguous."""
    try:
        return provenance_path_for(resolve_rollout_path(rollouts_jsonl_fpath, read_only=True))
    except ConfigError:
        return None


def _server_and_kind(path: str) -> tuple[str, str | None]:
    parts = path.split(".")
    return parts[0], parts[1] if len(parts) > 1 else None


def _models_besides_policy(provenance: RunProvenance, records: EntryRecords) -> Iterator[tuple[Setting, str, bool]]:
    """Each model the provenance records outside the policy: its setting, the model, and whether it repeats the policy.

    The policy's models are the settings of the model servers the compared agent's records name as their policy,
    `policy_model_name` wherever it is set, and an agent server's own settings, which name the model the agent drives.
    The compared agent's `judge_model_name` names the model it grades its own answers with, and is compared as the
    compared agent's judge whatever the agent is called; another agent's settings are not the compared agent's.
    Outside model servers, a setting can repeat one of the policy's models, such as a resources server that runs the
    policy or a judge that defaults to it.
    """
    policy = {
        value
        for path, settings in provenance.models.items()
        for key, value in settings.items()
        if key == POLICY_MODEL_NAME_KEY_NAME or _server_and_kind(path)[0] in records.policy_model_servers
    }
    for path, settings in provenance.models.items():
        server, kind = _server_and_kind(path)
        if server in records.policy_model_servers:
            continue
        for key, value in settings.items():
            if key == POLICY_MODEL_NAME_KEY_NAME:
                continue
            if kind == AGENT_SERVER_TYPE_KEY_NAME:
                if key == _AGENT_JUDGE_MODEL_KEY and server in records.agents:
                    yield _COMPARED_AGENT_JUDGE, value, value in policy
                continue
            yield (path, key), value, kind != MODEL_SERVER_TYPE_KEY_NAME and value in policy


def _read_provenance(path: Path | None) -> tuple[RunProvenance | None, str | None]:
    """The provenance at ``path``, or why it cannot say which models its run used."""
    if path is None:
        return None, "has a rollouts path whose run cannot be told apart from another (an alias beside companions)"
    try:
        provenance = RunProvenance.model_validate_json(path.read_bytes())
    except FileNotFoundError:
        return None, f"has no provenance file ({path})"
    except (OSError, ValidationError):
        return None, f"has an unreadable provenance file ({path})"
    if provenance.status != "available":
        return None, f"recorded no provenance ({path} has status `{provenance.status}`)"
    # A run whose config held no model server, as one served elsewhere, records only its collector's settings.
    if not any(_server_and_kind(node)[1] == MODEL_SERVER_TYPE_KEY_NAME for node in provenance.models):
        return None, f"recorded the settings of no model server ({path})"
    return provenance, None


def read_side_models(
    sources: Sequence[RunFile], agents: Sequence[str], records: Sequence[Mapping[str, EntryRecords]]
) -> SideModels:
    """The models the sources of one side used besides the policy model, read from each source's provenance file.

    ``agents`` names the aggregate entry compared from each source, and ``records`` holds what each source's records
    name for each of its entries (``read_entry_records``), both in the order of ``sources``. A source whose provenance
    cannot say adds its reason and no models.
    """
    models: dict[Setting, set[str]] = defaultdict(set)
    named_otherwise: set[Setting] = set()
    unknown: list[str] = []
    for source, agent, source_records in zip(sources, agents, records, strict=True):
        provenance, reason = _read_provenance(comparison_provenance_path(source.rollouts_jsonl_fpath))
        if provenance is None:
            unknown.append(reason)
            continue
        entry = source_records.get(agent) or EntryRecords()
        # Records collected before collection named the policy server, or a run kept without its rollouts, follow
        # the convention, as the run health report does; an entry's own name is its agent's when no record names one.
        entry = EntryRecords(
            agents=entry.agents or frozenset({agent}),
            policy_model_servers=entry.policy_model_servers or frozenset({POLICY_MODEL_KEY_NAME}),
        )
        for setting, model, repeats_policy in _models_besides_policy(provenance, entry):
            models[setting].add(model)
            if not repeats_policy:
                named_otherwise.add(setting)
    return SideModels(
        models={setting: frozenset(values) for setting, values in models.items()},
        repeats_policy=frozenset(models.keys() - named_otherwise),
        unknown_reasons=tuple(unknown),
    )


def _is_judge(setting: Setting) -> bool:
    """Whether a setting names a judge: a `judge_model_name`, at the top level, on a server, or the compared agent's."""
    return setting[1] == _AGENT_JUDGE_MODEL_KEY


def _warning_name(setting: Setting) -> str:
    """What a warning calls a setting: its model server, the key of a setting at the top level of the config, or the
    compared agent's judge."""
    if setting == _COMPARED_AGENT_JUDGE:
        return f"the compared agent's `{_AGENT_JUDGE_MODEL_KEY}`"
    path, key = setting
    return f"`{key}`" if path == TOP_LEVEL_PATH else f"`{path.split('.')[0]}`"


def _by_name(item: tuple[str, object]) -> str:
    """Sort what a warning names by the name alone, so `judge_model` comes before `judge_model_name`."""
    return item[0].replace("`", "")


def _named(models: set[str] | frozenset[str]) -> str:
    return ", ".join(f"`{model}`" for model in sorted(models)) if models else "none"


def different_models_check(
    baseline: SideModels, candidate: SideModels, *, baseline_label: str, candidate_label: str
) -> tuple[list[str], str | None]:
    """Warnings when the two sides used different models besides the policy model, or a side pools runs that did, and
    a note when a source's provenance cannot say.

    A model one side names that the other side lacks is a difference only when the other side is complete: an
    incomplete side may have used it in a source whose provenance cannot say. Returns ``(warnings, note)``.
    """
    labels = {"baseline": baseline_label, "candidate": candidate_label}
    sides = {"baseline": baseline, "candidate": candidate}
    unknown = [f"the {role} {reason}" for role, side in sides.items() for reason in side.unknown_reasons]
    note = (
        f"Could not check that the baseline ({baseline_label}) and the candidate ({candidate_label}) used the same "
        f"models besides the policy model, such as a judge or a user simulator: {'; '.join(unknown)}."
        if unknown
        else None
    )

    def follows_policy(setting: Setting) -> bool:
        # A setting that repeats the policy's model on each side that sets it follows the policy, such as a resources
        # server that runs it. One that repeats it on one side only, such as a judge that shares the baseline's policy
        # model, names a model of its own and is compared like any other. A judge is always compared: one that follows
        # the policy model changes the grading with it.
        return not _is_judge(setting) and all(
            setting in side.repeats_policy for side in sides.values() if setting in side.models
        )

    settings = [setting for setting in baseline.models.keys() | candidate.models.keys() if not follows_policy(setting)]
    warnings = []
    compared: dict[str, tuple[set[str], set[str]]] = defaultdict(lambda: (set(), set()))
    # Whether each name is a judge that repeats its side's policy model on both sides, which the warning says.
    judge_follows_policy: dict[str, bool] = {}
    for setting in settings:
        name = _warning_name(setting)
        for side, models in zip(sides.values(), compared[name], strict=True):
            models.update(side.models.get(setting, ()))
        follows = _is_judge(setting) and all(
            setting in side.models and setting in side.repeats_policy for side in sides.values()
        )
        judge_follows_policy[name] = judge_follows_policy.get(name, True) and follows
    differences = [
        f"{name}: {_named(baseline_models)} in the baseline, {_named(candidate_models)} in the candidate"
        + (" (the judge follows the policy model)" if judge_follows_policy[name] else "")
        for name, (baseline_models, candidate_models) in sorted(compared.items(), key=_by_name)
        if (not candidate.unknown_reasons and baseline_models - candidate_models)
        or (not baseline.unknown_reasons and candidate_models - baseline_models)
    ]
    if differences:
        warnings.append(
            f"The baseline ({baseline_label}) and the candidate ({candidate_label}) used different models besides the "
            "policy model, such as a judge or a user simulator, so a change in score may come from them rather than "
            f"from the policy model: {'; '.join(differences)}."
        )
    for role, side in sides.items():
        # One setting with more than one model on a side: the side pools runs that used different models there.
        mixed = sorted(
            (
                (_warning_name(setting), side.models[setting])
                for setting in settings
                if len(side.models.get(setting, ())) > 1
            ),
            key=_by_name,
        )
        if mixed:
            warnings.append(
                f"The {role} ({labels[role]}) pools runs that used different models besides the policy model, such as "
                "a judge or a user simulator, so its score mixes them: "
                f"{'; '.join(f'{name}: {_named(models)}' for name, models in mixed)}."
            )
    return warnings, note
