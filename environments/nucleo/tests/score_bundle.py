# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Score the five-model bundle an agent shipped for one Nucleo target, with Nucleo's own scorer.

Runs in the verifier sandbox (see tests/Dockerfile) as `python score_bundle.py`, started by test.sh. The target comes
from the task's `[verifier.env]` (NUCLEO_TARGET, NUCLEO_REFERENCE_PATH, NUCLEO_REFERENCE_SHA256; dataset.toml); the
agent's files come from the `artifacts` of task.toml (`/workspace/run/bundle`).

Which models are scored follows the benchmark's own harness (`agentic/benchmark/harness/score.py` of Nucleo): the
EXPERT bundle, five models `expert/rank_01.pdb` .. `rank_05.pdb`, unless the workflow withheld it with
`DO_NOT_SHIP.md`; else the BASE bundle with five models; else nothing. Unlike the harness, a target without a bundle
does not fall back to the Nucleo fleet's own prediction: the reward measures the agent, so it scores 0 and says so
(`no_bundle`). A model must be a file inside the bundle: a symbolic link that leaves it is no model, because the
verifier's sandbox holds files the agent's does not (the reference).

The reward is the best of the five models' TM-score (`tm` of benchmark/scoring: USalign on C1', on-register, all
chains). The best of the five lDDT (OpenStructure, stereochemistry-checked) and the top-ranked model's TM are written
beside it as metrics. The reward file is written as soon as the TM-scores are in, before the slower lDDT pass starts,
and written again with the lDDT when that finishes, so a verifier timeout in the lDDT pass keeps the reward.

What may end in exit 75 (a masked rollout, `harbor:verifier_unavailable`) is only what the agent cannot influence: a
missing setting, a reference that is not the pinned file, a scorer or tool that is not the pinned version, and a
reference that does not score 1 against itself. Everything derived from the agent's files is a measured outcome: a
missing or incomplete bundle, or a model the scorer cannot read or match to the reference, scores 0 for that model.
So does a model with more chains than the reference on a target whose chains are interchangeable: the scorer would
choose which of the model's chains to score by their closeness to the reference.
"""

import hashlib
import json
import math
import os
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


EX_TEMPFAIL = 75

MODEL_NAMES = tuple(f"rank_{rank:02d}.pdb" for rank in range(1, 6))
BUNDLE_SOURCES = ("expert", "base")
WITHHELD_MARKER = "DO_NOT_SHIP.md"
# A model file larger than this is not a structure of an RNA a campaign predicts; it scores 0 without being parsed.
MAX_MODEL_BYTES = 128 * 1024 * 1024
# A reference scored against itself must reproduce itself, or the scorer or the file is broken.
CANARY_MIN_TM = 0.99
# Flags of Nucleo's chain matcher (`benchmark/scoring/align.py`). It resolves interchangeable chains by their closeness
# to the reference. With chains to spare it also picks WHICH of the model's chains to score that way, and no metric
# penalises the rest. Together the two flags mean the model's own extra chains were a menu the reference chose from.
SURPLUS_CHAINS_FLAG = "SURPLUS_MODEL_CHAIN"
AMBIGUOUS_CHAIN_MAP_FLAG = "CHAIN_MAP_AMBIGUOUS"


class VerifierUnavailable(Exception):
    """Something the agent cannot influence is wrong; the rollout is masked, not scored 0."""


@dataclass(frozen=True)
class PairScore:
    """One model scored against the reference. `tm` is None when the scorer produced no TM-score; `lddt` is None when
    it produced no lDDT; `note` says why, in the scorer's words."""

    tm: float | None
    lddt: float | None
    note: str = ""


class Scorer(Protocol):
    def check_environment(self) -> str:
        """Raise unless USalign and OpenStructure are the pinned versions; return what was found."""

    def score(self, model: Path, reference: Path, *, tm_only: bool) -> PairScore:
        """Score one model against the reference; raise for anything the scorer could not handle."""


class NucleoScorer:
    """`benchmark/scoring` of the Nucleo checkout, imported from `<root>/benchmark`."""

    def __init__(self, root: Path) -> None:
        sys.path.insert(0, str(Path(root) / "benchmark"))
        from scoring import score, tools

        self._score_pair = score.score_pair
        self._tools = tools

    def check_environment(self) -> str:
        return str(self._tools.assert_environment())

    def score(self, model: Path, reference: Path, *, tm_only: bool) -> PairScore:
        record = self._score_pair(model, reference, tm_only=tm_only)
        if SURPLUS_CHAINS_FLAG in record.flags and AMBIGUOUS_CHAIN_MAP_FLAG in record.flags:
            # Either flag alone is an honest outcome: a surplus chain on a target with a DNA strand, an ambiguous map
            # for the two copies of a homodimer. Both together let an agent pack candidate arrangements into one file.
            return PairScore(
                tm=None,
                lddt=None,
                note=(
                    f"{record.n_model_chains} model chains against {record.n_ref_chains} in the reference, "
                    "and the chain map is ambiguous: extra chains would let the reference choose what is scored"
                ),
            )
        return PairScore(
            tm=_finite(record.tm.value) if record.tm.is_ok else None,
            lddt=_finite(record.lddt_ost.value) if record.lddt_ost.is_ok else None,
            note=f"tm {record.tm.status.value}, lddt {record.lddt_ost.status.value}",
        )


def _finite(value: object) -> float | None:
    number = float(value)  # type: ignore[arg-type]
    return number if math.isfinite(number) else None


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_reference(root: Path, relative: str, expected_sha256: str) -> Path:
    """The pinned reference file under `<root>/benchmark/data`, or VerifierUnavailable."""
    data = (Path(root) / "benchmark" / "data").resolve()
    path = (Path(root) / relative).resolve()
    if data not in path.parents:
        raise VerifierUnavailable(f"reference path {relative!r} is not under benchmark/data")
    if not path.is_file():
        raise VerifierUnavailable(f"reference {relative} is missing from the verifier image")
    found = sha256_of(path)
    if found != expected_sha256:
        raise VerifierUnavailable(f"reference {relative} has sha256 {found}, the task pins {expected_sha256}")
    return path


def find_bundle(bundle_dir: Path) -> tuple[str, list[Path], bool] | None:
    """(source, five model files, expert withheld) of the bundle to score, or None when there is none.

    A source counts only with all five models, the EXPERT one only when `DO_NOT_SHIP.md` is absent, as in the harness.
    A model is a file inside the shipped bundle (see `_is_model_file`).
    """
    withheld = (bundle_dir / WITHHELD_MARKER).exists()
    bundle_root = bundle_dir.resolve()
    for source in BUNDLE_SOURCES:
        if source == "expert" and withheld:
            continue
        files = [bundle_dir / source / name for name in MODEL_NAMES]
        if all(_is_model_file(file, bundle_root) for file in files):
            return source, files, withheld
    return None


def _is_model_file(path: Path, bundle_root: Path) -> bool:
    """Whether `path` is a regular file whose real location is inside `bundle_root`.

    Gym restores the agent's symbolic links in the verifier's sandbox. A link that dangles for the agent (the
    references are not in its image) can resolve there, to the reference this script scores against, so a link that
    leaves the bundle is no model. A link between the bundle's own files is one.
    """
    try:
        return path.is_file() and path.resolve().is_relative_to(bundle_root)
    except OSError:
        return False


def _model_tm(scorer: Scorer, model: Path, reference: Path, label: str) -> float | None:
    """The TM-score of one agent model, or None when the scorer cannot give one (and why, in the log)."""
    try:
        if model.stat().st_size > MAX_MODEL_BYTES:
            print(f"{label}: unscored, the file is larger than {MAX_MODEL_BYTES} bytes")
            return None
        result = scorer.score(model, reference, tm_only=True)
    except Exception as error:  # noqa: BLE001 - whatever the scorer does with this file is the file's outcome
        print(f"{label}: unscored, {type(error).__name__}: {str(error)[:300]}")
        return None
    if result.tm is None:
        print(f"{label}: unscored, {result.note}")
    return result.tm


def _model_lddt(scorer: Scorer, model: Path, reference: Path, label: str) -> float | None:
    try:
        return scorer.score(model, reference, tm_only=False).lddt
    except Exception as error:  # noqa: BLE001
        print(f"{label}: no lDDT, {type(error).__name__}: {str(error)[:300]}")
        return None


def write_reward(logs_dir: Path, reward: dict[str, float]) -> None:
    """`reward.json`, replaced atomically so that a timeout never leaves a partial file (which Gym would count as 0)."""
    logs_dir.mkdir(parents=True, exist_ok=True)
    temporary = logs_dir / ".reward.json.tmp"
    temporary.write_text(json.dumps(reward, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, logs_dir / "reward.json")


def _bundle_metrics(source: str | None, withheld: bool) -> dict[str, float]:
    return {
        "bundle_expert": float(source == "expert"),
        "bundle_base": float(source == "base"),
        "no_bundle": float(source is None),
        "expert_withheld": float(withheld),
    }


def run(
    *,
    target: str,
    reference_path: str,
    reference_sha256: str,
    root: Path,
    bundle_dir: Path,
    logs_dir: Path,
    scorer: Scorer,
) -> int:
    """Score the bundle and write the reward; the exit status (0, or EX_TEMPFAIL when the verifier cannot grade)."""
    reference = resolve_reference(root, reference_path, reference_sha256)
    print(f"target {target}: reference {reference_path} (sha256 {reference_sha256[:12]}, as pinned)")

    found = find_bundle(bundle_dir)
    if found is None:
        withheld = (bundle_dir / WITHHELD_MARKER).exists()
        reason = f"the expert bundle is withheld by {WITHHELD_MARKER}" if withheld else "no complete expert bundle"
        print(f"no bundle to score under {bundle_dir}: {reason}, and no complete base bundle")
        write_reward(logs_dir, {"reward": 0.0, "n_unscorable": 0.0, **_bundle_metrics(None, withheld)})
        return 0
    source, models, withheld = found
    print(f"scoring the {source} bundle ({bundle_dir / source})")

    print(f"environment: {scorer.check_environment()}")
    canary = scorer.score(reference, reference, tm_only=True).tm
    if canary is None or canary < CANARY_MIN_TM:
        raise VerifierUnavailable(f"the reference scores TM {canary} against itself, not 1: the scorer is broken")

    tms = [_model_tm(scorer, model, reference, f"rank_{index:02d}") for index, model in enumerate(models, start=1)]
    values = [tm if tm is not None else 0.0 for tm in tms]
    reward = {
        "reward": max(values),
        "tm_top1": values[0],
        "n_unscorable": float(sum(tm is None for tm in tms)),
        **_bundle_metrics(source, withheld),
    }
    write_reward(logs_dir, reward)
    for index, tm in enumerate(values, start=1):
        print(f"rank_{index:02d}  tm {tm:.4f}")
    print(f"reward (best-of-5 TM) {reward['reward']:.4f}")

    # The lDDT is a metric, never the reward: a model without a TM-score has none, and counts as 0 like its TM.
    lddts = [
        _model_lddt(scorer, model, reference, f"rank_{index:02d}") if tm is not None else 0.0
        for index, (model, tm) in enumerate(zip(models, tms), start=1)
    ]
    have = [lddt for lddt in lddts if lddt is not None]
    reward["lddt_n"] = float(len(have))
    if len(have) == len(lddts):
        reward["lddt_best5"] = max(have)
    write_reward(logs_dir, reward)
    print(f"lddt_n {len(have)}" + (f"  lddt_best5 {reward['lddt_best5']:.4f}" if "lddt_best5" in reward else ""))
    return 0


def main() -> int:
    try:
        settings = {name: os.environ.get(name, "") for name in (
            "NUCLEO_TARGET", "NUCLEO_REFERENCE_PATH", "NUCLEO_REFERENCE_SHA256")}  # fmt: skip
        missing = [name for name, value in settings.items() if not value]
        if missing:
            raise VerifierUnavailable(f"the task sets no {', '.join(missing)}")
        root = Path(os.environ.get("NUCLEO_ROOT_DIR", "/opt/nucleo"))
        return run(
            target=settings["NUCLEO_TARGET"],
            reference_path=settings["NUCLEO_REFERENCE_PATH"],
            reference_sha256=settings["NUCLEO_REFERENCE_SHA256"],
            root=root,
            bundle_dir=Path(os.environ.get("NUCLEO_BUNDLE_DIR", "/workspace/run/bundle")),
            logs_dir=Path(os.environ.get("NUCLEO_VERIFIER_LOGS", "/logs/verifier")),
            scorer=NucleoScorer(root),
        )
    except VerifierUnavailable as error:
        print(f"verifier unavailable: {error}")
    except Exception:  # noqa: BLE001 - a fault of this script or its sandbox, never of the agent's files
        traceback.print_exc()
        print("verifier unavailable: unexpected error above")
    return EX_TEMPFAIL


if __name__ == "__main__":
    sys.exit(main())
