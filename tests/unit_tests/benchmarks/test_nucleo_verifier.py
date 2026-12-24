# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Nucleo verifier: which bundle it scores, what it rewards, what it masks, and what its image pins.

Three groups. The first drives `tests/score_bundle.py` with a stub scorer whose TM-score is the number written in the
model file, so each test sets the outcome it wants. The second runs the real `tests/test.sh` against a fake `scoring`
package, to check the shell entry point (the exit status Gym reads, the reward file it looks for). The third reads
the verifier's Dockerfile and its agreement with task.toml and the instruction. Nucleo's real scorer and its binaries
are not here; the verifier image's own build runs them (`tools.assert_environment()`).
"""

import hashlib
import importlib.util
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.nucleo_prepare.prepare_tasks import PINNED_COMMIT
from nemo_gym.sandbox.transfer import _pack, _unpack
from tests.unit_tests.benchmarks.nucleo_dockerfile import env_values, parse_dockerfile, run_containing, runs


NUCLEO_DIR = Path(__file__).resolve().parents[3] / "environments" / "nucleo"
TESTS_DIR = NUCLEO_DIR / "tests"
REFERENCE_PATH = "benchmark/data/gt/external/T1.pdb"


@pytest.fixture(scope="module")
def sb():
    """tests/score_bundle.py as a module (it is a script of a task folder, not a package)."""
    spec = importlib.util.spec_from_file_location("nucleo_score_bundle", TESTS_DIR / "score_bundle.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    yield module
    del sys.modules[spec.name]


class _Timeout(BaseException):
    """What a verifier timeout looks like to the script: the process is stopped, no `except Exception` catches it."""


class StubScorer:
    """A model file holds its TM-score as text: a number, `none` (the scorer gives no TM) or `raise` (it throws).
    The lDDT is 0.9 times the TM unless the model is in `no_lddt`. A pair of the reference with itself is the canary."""

    def __init__(self, sb, *, canary=1.0, no_lddt=(), environment_error=None, timeout_in_lddt=False):
        self.pair_score = sb.PairScore
        self.canary, self.no_lddt = canary, set(no_lddt)
        self.environment_error, self.timeout_in_lddt = environment_error, timeout_in_lddt
        self.calls: list[tuple[str, str, bool]] = []

    def check_environment(self) -> str:
        if self.environment_error:
            raise RuntimeError(self.environment_error)
        return "stub USalign 20241108, OpenStructure 2.11.1"

    def score(self, model: Path, reference: Path, *, tm_only: bool):
        self.calls.append((model.parent.name, model.name, tm_only))
        if model == reference:
            if self.canary == "raise":
                raise RuntimeError("the reference cannot be read")
            return self.pair_score(self.canary, None)
        if not tm_only and self.timeout_in_lddt:
            raise _Timeout
        text = model.read_text().strip()
        if text == "raise":
            raise ValueError("cannot parse this file")
        if text == "none":
            return self.pair_score(None, None, "tm PARSE_FAILED")
        tm = float(text)
        return self.pair_score(tm, None if tm_only or model.name in self.no_lddt else tm * 0.9)


@pytest.fixture
def world(tmp_path):
    root = tmp_path / "nucleo"
    reference = root / REFERENCE_PATH
    reference.parent.mkdir(parents=True)
    reference.write_text("reference\n")
    return SimpleNamespace(
        root=root,
        reference=reference,
        sha=hashlib.sha256(reference.read_bytes()).hexdigest(),
        bundle=tmp_path / "bundle",
        logs=tmp_path / "logs",
    )


def _write_models(world, source: str, values, *, only=None) -> None:
    folder = world.bundle / source
    folder.mkdir(parents=True, exist_ok=True)
    for rank, value in enumerate(values, start=1):
        if only is None or rank in only:
            (folder / f"rank_{rank:02d}.pdb").write_text(f"{value}\n")


def _run(sb, world, scorer) -> int:
    return sb.run(
        target="T1",
        reference_path=REFERENCE_PATH,
        reference_sha256=world.sha,
        root=world.root,
        bundle_dir=world.bundle,
        logs_dir=world.logs,
        scorer=scorer,
    )


def _reward(world) -> dict:
    return json.loads((world.logs / "reward.json").read_text())


# --- which bundle, and the reward ------------------------------------------------------------------------------------


def test_the_expert_bundle_is_scored_and_the_reward_is_the_best_of_five_tm(sb, world):
    _write_models(world, "expert", [0.41, 0.72, 0.55, 0.30, 0.60])
    _write_models(world, "base", [0.99] * 5)  # never read while the expert bundle is complete
    scorer = StubScorer(sb)
    assert _run(sb, world, scorer) == 0
    reward = _reward(world)
    assert reward["reward"] == pytest.approx(0.72)
    assert reward["tm_top1"] == pytest.approx(0.41)
    assert reward["lddt_best5"] == pytest.approx(0.72 * 0.9)
    assert reward["lddt_n"] == 5
    assert (reward["bundle_expert"], reward["bundle_base"], reward["no_bundle"], reward["expert_withheld"]) == (
        1,
        0,
        0,
        0,
    )
    assert reward["n_unscorable"] == 0
    # The canary (the reference against itself), then each expert model for its TM-score and again for its lDDT.
    assert [parent for parent, _, _ in scorer.calls].count("expert") == 10
    assert not any(parent == "base" for parent, _, _ in scorer.calls)


def test_do_not_ship_makes_the_base_bundle_the_one_scored(sb, world):
    _write_models(world, "expert", [0.90] * 5)
    (world.bundle / "DO_NOT_SHIP.md").write_text("the expert bundle is withheld\n")
    _write_models(world, "base", [0.20, 0.50, 0.30, 0.10, 0.40])
    scorer = StubScorer(sb)
    assert _run(sb, world, scorer) == 0
    reward = _reward(world)
    assert reward["reward"] == pytest.approx(0.50)
    assert (reward["bundle_expert"], reward["bundle_base"], reward["expert_withheld"]) == (0, 1, 1)
    assert not any(parent == "expert" for parent, _, _ in scorer.calls)


def test_an_incomplete_expert_bundle_falls_back_to_the_base_bundle(sb, world):
    _write_models(world, "expert", [0.90] * 5, only={1, 2, 3, 4})
    _write_models(world, "base", [0.20, 0.50, 0.30, 0.10, 0.40])
    assert _run(sb, world, StubScorer(sb)) == 0
    reward = _reward(world)
    assert reward["reward"] == pytest.approx(0.50)
    assert (reward["bundle_expert"], reward["bundle_base"], reward["expert_withheld"]) == (0, 1, 0)


@pytest.mark.parametrize("withheld", [False, True])
def test_no_bundle_scores_zero_and_asks_nothing_of_the_scorer(sb, world, withheld):
    if withheld:
        _write_models(world, "expert", [0.90] * 5)
        (world.bundle / "DO_NOT_SHIP.md").write_text("withheld\n")
    scorer = StubScorer(sb)
    assert _run(sb, world, scorer) == 0  # an agent that shipped nothing is a measured 0, never masked
    reward = _reward(world)
    assert reward["reward"] == 0.0
    assert (reward["no_bundle"], reward["bundle_expert"], reward["bundle_base"]) == (1, 0, 0)
    assert reward["expert_withheld"] == float(withheld)
    assert scorer.calls == []


def test_models_not_named_rank_01_to_rank_05_do_not_make_a_bundle(sb, world):
    folder = world.bundle / "expert"
    folder.mkdir(parents=True)
    for name in ("rank_01.pdb", "rank_02.pdb", "rank_03.pdb", "rank_04.pdb", "rank_06.pdb", "rank_5.pdb"):
        (folder / name).write_text("0.9\n")
    assert _run(sb, world, StubScorer(sb)) == 0
    assert _reward(world)["no_bundle"] == 1


# --- links: a model is a file of the shipped bundle ----------------------------------------------------------------


def _link(path: Path, target: Path | str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(target)


@pytest.fixture
def outside(tmp_path):
    """A file beside the bundle that scores 1.0 if it is ever scored: what the reference is to the verifier."""
    path = tmp_path / "verifier-only" / "T1.pdb"
    path.parent.mkdir()
    path.write_text("1.0\n")
    return path


def test_a_link_to_a_file_outside_the_bundle_is_no_model(sb, world, outside):
    _write_models(world, "expert", [0.20, 0.30, 0.10, 0.25], only={1, 2, 3, 4})
    _link(world.bundle / "expert" / "rank_05.pdb", outside)
    scorer = StubScorer(sb)
    assert _run(sb, world, scorer) == 0
    reward = _reward(world)
    assert (reward["reward"], reward["no_bundle"]) == (0.0, 1)
    assert scorer.calls == []


def test_an_expert_bundle_with_a_link_out_of_the_bundle_falls_back_to_the_base_bundle(sb, world, outside):
    _write_models(world, "expert", [0.20, 0.30, 0.10, 0.25], only={1, 2, 3, 4})
    _link(world.bundle / "expert" / "rank_05.pdb", outside)
    _write_models(world, "base", [0.20, 0.50, 0.30, 0.10, 0.40])
    scorer = StubScorer(sb)
    assert _run(sb, world, scorer) == 0
    reward = _reward(world)
    assert reward["reward"] == pytest.approx(0.50)  # not the 1.0 behind the link
    assert (reward["bundle_expert"], reward["bundle_base"]) == (0, 1)
    assert not any(parent == "expert" for parent, _, _ in scorer.calls)


def test_a_bundle_folder_that_links_out_of_the_bundle_holds_no_models(sb, world, outside):
    elsewhere = outside.parent / "models"
    elsewhere.mkdir()
    for name in sb.MODEL_NAMES:
        (elsewhere / name).write_text("1.0\n")
    _link(world.bundle / "expert", elsewhere)
    scorer = StubScorer(sb)
    assert _run(sb, world, scorer) == 0
    reward = _reward(world)
    assert (reward["reward"], reward["no_bundle"]) == (0.0, 1)
    assert scorer.calls == []


def test_a_link_between_the_bundles_own_files_is_a_model(sb, world):
    _write_models(world, "expert", [0.20, 0.30, 0.10], only={1, 2, 3})
    _write_models(world, "base", [0.90, 0.60, 0.10, 0.10, 0.10])
    _link(world.bundle / "expert" / "rank_04.pdb", world.bundle / "base" / "rank_02.pdb")  # absolute
    _link(world.bundle / "expert" / "rank_05.pdb", "../base/rank_01.pdb")  # relative
    scorer = StubScorer(sb)
    assert _run(sb, world, scorer) == 0
    reward = _reward(world)
    assert reward["reward"] == pytest.approx(0.90)  # rank_05 is scored through its link
    assert (reward["bundle_expert"], reward["n_unscorable"]) == (1, 0)


def test_a_link_to_itself_is_no_model_and_no_error(sb, world):
    _write_models(world, "expert", [0.20, 0.30, 0.10, 0.25], only={1, 2, 3, 4})
    _link(world.bundle / "expert" / "rank_05.pdb", "rank_05.pdb")
    scorer = StubScorer(sb)
    assert _run(sb, world, scorer) == 0
    assert _reward(world)["no_bundle"] == 1
    assert scorer.calls == []


def test_a_link_that_dangles_for_the_agent_and_resolves_for_the_verifier_is_no_model(sb, world, tmp_path):
    """The whole path: the agent's bundle is archived with a link to a file only the verifier has, restored the way
    Gym restores artifacts into the verifier's sandbox (`links="keep"`), and graded once that file exists."""
    reference_copy = tmp_path / "verifier-only" / "T1.pdb"
    _write_models(world, "expert", [0.20, 0.30, 0.10, 0.25], only={1, 2, 3, 4})
    _link(world.bundle / "expert" / "rank_05.pdb", reference_copy)  # dangles: the agent's sandbox has no such file
    archive = tmp_path / "bundle.tar.gz"
    _pack(world.bundle, archive)
    shutil.rmtree(world.bundle)

    _unpack(archive, world.bundle, links="keep")
    reference_copy.parent.mkdir()
    reference_copy.write_text("1.0\n")  # the verifier's sandbox has it
    restored = world.bundle / "expert" / "rank_05.pdb"
    assert restored.is_symlink() and restored.is_file(), (
        "the restored link must resolve for this test to mean anything"
    )

    scorer = StubScorer(sb)
    assert _run(sb, world, scorer) == 0
    reward = _reward(world)
    assert (reward["reward"], reward["no_bundle"]) == (0.0, 1)
    assert scorer.calls == []


# --- models the scorer cannot score: the agent's outcome, not an outage ---------------------------------------------


def test_a_model_without_a_tm_scores_zero_and_the_others_still_count(sb, world):
    _write_models(world, "expert", ["none", 0.60, "raise", 0.30, 0.50])
    assert _run(sb, world, StubScorer(sb)) == 0
    reward = _reward(world)
    assert reward["reward"] == pytest.approx(0.60)
    assert reward["tm_top1"] == 0.0
    assert reward["n_unscorable"] == 2
    # The two unscored models count as lDDT 0 like their TM, so the lDDT is complete.
    assert reward["lddt_n"] == 5
    assert reward["lddt_best5"] == pytest.approx(0.54)


def test_a_bundle_of_unscorable_models_scores_zero_without_masking(sb, world):
    _write_models(world, "expert", ["raise"] * 5)
    assert _run(sb, world, StubScorer(sb)) == 0
    reward = _reward(world)
    assert reward["reward"] == 0.0
    assert reward["n_unscorable"] == 5
    assert reward["no_bundle"] == 0


def test_a_model_over_the_size_limit_is_not_parsed(sb, world, monkeypatch):
    monkeypatch.setattr(sb, "MAX_MODEL_BYTES", 4)
    _write_models(world, "expert", ["0.5", "0.71", "0.5", "0.5", "0.5"])  # 4 bytes with the newline, but rank_02: 5
    scorer = StubScorer(sb)
    assert _run(sb, world, scorer) == 0
    reward = _reward(world)
    assert reward["n_unscorable"] == 1
    assert reward["reward"] == pytest.approx(0.5)  # the 0.71 of the oversized rank_02 does not count
    assert not [call for call in scorer.calls if call[1] == "rank_02.pdb"]


def test_the_lddt_is_reported_only_when_every_model_has_one(sb, world):
    _write_models(world, "expert", [0.41, 0.72, 0.55, 0.30, 0.60])
    assert _run(sb, world, StubScorer(sb, no_lddt={"rank_03.pdb"})) == 0
    reward = _reward(world)
    assert reward["reward"] == pytest.approx(0.72)  # the reward does not depend on the lDDT
    assert reward["lddt_n"] == 4
    assert "lddt_best5" not in reward


# --- the reward file -------------------------------------------------------------------------------------------------


def test_the_reward_is_on_disk_before_the_lddt_pass_starts(sb, world):
    _write_models(world, "expert", [0.41, 0.72, 0.55, 0.30, 0.60])
    with pytest.raises(_Timeout):
        _run(sb, world, StubScorer(sb, timeout_in_lddt=True))
    reward = _reward(world)  # what Gym would find after a verifier timeout in the lDDT pass
    assert reward["reward"] == pytest.approx(0.72)
    assert "lddt_best5" not in reward and "lddt_n" not in reward


def test_reward_json_holds_numbers_only_and_no_temporary_file_is_left(sb, world):
    _write_models(world, "expert", [0.41, 0.72, 0.55, 0.30, 0.60])
    _run(sb, world, StubScorer(sb))
    reward = _reward(world)
    assert all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in reward.values())
    assert sorted(path.name for path in world.logs.iterdir()) == ["reward.json"]


# --- what is masked (exit 75) ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("fault", ["sha", "missing", "outside"])
def test_a_reference_that_is_not_the_pinned_file_is_unavailable_and_writes_no_reward(sb, world, fault):
    _write_models(world, "expert", [0.5] * 5)
    path, sha = REFERENCE_PATH, world.sha
    if fault == "sha":
        sha = "0" * 64
    elif fault == "missing":
        world.reference.unlink()
    else:
        (world.root / "outside.pdb").write_text("reference\n")
        path = "outside.pdb"
    scorer = StubScorer(sb)
    with pytest.raises(sb.VerifierUnavailable):
        sb.run(target="T1", reference_path=path, reference_sha256=sha, root=world.root, bundle_dir=world.bundle,
               logs_dir=world.logs, scorer=scorer)  # fmt: skip
    assert not (world.logs / "reward.json").exists()
    assert scorer.calls == []


def test_a_reference_that_does_not_score_one_against_itself_is_unavailable(sb, world):
    _write_models(world, "expert", [0.5] * 5)
    with pytest.raises(sb.VerifierUnavailable, match="against itself"):
        _run(sb, world, StubScorer(sb, canary=0.4))
    assert not (world.logs / "reward.json").exists()


def test_a_scorer_that_is_not_the_pinned_one_is_an_error_not_a_zero(sb, world):
    _write_models(world, "expert", [0.5] * 5)
    with pytest.raises(RuntimeError, match="not 20241108"):
        _run(sb, world, StubScorer(sb, environment_error="USalign is not 20241108"))
    assert not (world.logs / "reward.json").exists()


def test_the_canary_failing_is_an_error_not_a_zero_for_the_agent(sb, world):
    _write_models(world, "expert", [0.5] * 5)
    with pytest.raises(RuntimeError, match="reference cannot be read"):
        _run(sb, world, StubScorer(sb, canary="raise"))
    assert not (world.logs / "reward.json").exists()


@pytest.fixture
def configured(monkeypatch, world):
    monkeypatch.setenv("NUCLEO_TARGET", "T1")
    monkeypatch.setenv("NUCLEO_REFERENCE_PATH", REFERENCE_PATH)
    monkeypatch.setenv("NUCLEO_REFERENCE_SHA256", world.sha)
    monkeypatch.setenv("NUCLEO_ROOT_DIR", str(world.root))
    monkeypatch.setenv("NUCLEO_BUNDLE_DIR", str(world.bundle))
    monkeypatch.setenv("NUCLEO_VERIFIER_LOGS", str(world.logs))
    return world


def test_main_exits_zero_with_a_reward_when_it_can_grade(sb, configured, monkeypatch):
    _write_models(configured, "expert", [0.41, 0.72, 0.55, 0.30, 0.60])
    monkeypatch.setattr(sb, "NucleoScorer", lambda root: StubScorer(sb))
    assert sb.main() == 0
    assert _reward(configured)["reward"] == pytest.approx(0.72)


@pytest.mark.parametrize("missing", ["NUCLEO_TARGET", "NUCLEO_REFERENCE_PATH", "NUCLEO_REFERENCE_SHA256"])
def test_main_exits_75_when_the_task_does_not_say_what_to_score_against(sb, configured, monkeypatch, missing, capsys):
    _write_models(configured, "expert", [0.5] * 5)
    monkeypatch.delenv(missing)
    monkeypatch.setattr(sb, "NucleoScorer", lambda root: StubScorer(sb))
    assert sb.main() == sb.EX_TEMPFAIL == 75
    assert missing in capsys.readouterr().out
    assert not (configured.logs / "reward.json").exists()


def test_main_exits_75_for_an_unexpected_error_and_never_scores_it_as_zero(sb, configured, monkeypatch, capsys):
    _write_models(configured, "expert", [0.5] * 5)

    def broken(root):
        raise ImportError("no module named gemmi")

    monkeypatch.setattr(sb, "NucleoScorer", broken)
    assert sb.main() == 75
    assert "verifier unavailable" in capsys.readouterr().out
    assert not (configured.logs / "reward.json").exists()


# --- the real wrapper around Nucleo's scorer, against a fake `scoring` package --------------------------------------

FAKE_SCORING = {
    "__init__.py": "",
    "tools.py": "def assert_environment():\n    return ('20241108', 'OpenStructure 2.11.1')\n",
    "score.py": '''
from pathlib import Path


class _Status:
    def __init__(self, value):
        self.value = value


class _Metric:
    def __init__(self, value, status="OK"):
        self.value, self.status = value, _Status(status)

    @property
    def is_ok(self):
        return self.status.value == "OK" and self.value is not None


def _record(tm, lddt_ost, flags=(), n_model_chains=1, n_ref_chains=1):
    return type("Record", (), {
        "tm": tm, "lddt_ost": lddt_ost, "flags": list(flags),
        "n_model_chains": n_model_chains, "n_ref_chains": n_ref_chains,
    })()


def score_pair(model, reference, *, tm_only=False, **kwargs):
    """The model file holds `tm,lddt`, or `fail`; `tm,lddt,FLAG+FLAG,n_model_chains,n_ref_chains` adds the flags and
    the chain counts of the record."""
    text = Path(model).read_text().strip()
    if text == "fail":
        return _record(_Metric(None, "ALIGNMENT_FAILED"), _Metric(None, "ALIGNMENT_FAILED"))
    parts = text.split(",")
    tm, lddt = float(parts[0]), float(parts[1])
    flags = parts[2].split("+") if len(parts) > 2 and parts[2] else []
    n_model_chains, n_ref_chains = (int(parts[3]), int(parts[4])) if len(parts) > 4 else (1, 1)
    lddt_metric = _Metric(None, "NOT_APPLICABLE") if tm_only else _Metric(lddt)
    return _record(_Metric(tm), lddt_metric, flags, n_model_chains, n_ref_chains)
''',
}


def _fake_nucleo(root: Path) -> None:
    package = root / "benchmark" / "scoring"
    package.mkdir(parents=True)
    for name, text in FAKE_SCORING.items():
        (package / name).write_text(text)


@pytest.fixture
def isolated_imports(monkeypatch):
    """The wrapper puts `<root>/benchmark` on sys.path and imports `scoring`; undo both afterwards."""
    monkeypatch.setattr(sys, "path", list(sys.path))
    for name in [name for name in sys.modules if name == "scoring" or name.startswith("scoring.")]:
        monkeypatch.delitem(sys.modules, name)
    yield
    for name in [name for name in sys.modules if name == "scoring" or name.startswith("scoring.")]:
        del sys.modules[name]


def test_the_wrapper_maps_the_scorer_record_to_a_pair_score(sb, tmp_path, isolated_imports):
    _fake_nucleo(tmp_path)
    scorer = sb.NucleoScorer(tmp_path)
    assert "20241108" in scorer.check_environment()
    model = tmp_path / "model.pdb"
    model.write_text("0.5,0.4\n")
    assert scorer.score(model, model, tm_only=False) == sb.PairScore(0.5, 0.4, "tm OK, lddt OK")
    only_tm = scorer.score(model, model, tm_only=True)
    assert (only_tm.tm, only_tm.lddt) == (0.5, None)
    model.write_text("fail\n")
    failed = scorer.score(model, model, tm_only=True)
    assert (failed.tm, failed.lddt) == (None, None)
    assert "ALIGNMENT_FAILED" in failed.note
    model.write_text("inf,0.4\n")  # a non-finite TM-score is no TM-score
    assert scorer.score(model, model, tm_only=False).tm is None


PACKED = "SURPLUS_MODEL_CHAIN+CHAIN_MAP_AMBIGUOUS"


@pytest.mark.parametrize("tm_only", [True, False])
def test_a_model_with_chains_to_spare_on_an_ambiguous_chain_map_has_no_score(sb, tmp_path, isolated_imports, tm_only):
    """Nucleo's matcher would pick which of the model's chains to score by their closeness to the reference."""
    _fake_nucleo(tmp_path)
    scorer = sb.NucleoScorer(tmp_path)
    model = tmp_path / "model.pdb"
    model.write_text(f"1.0,0.9,{PACKED},8,2\n")  # a perfect-looking score: four dimers packed into one file
    packed = scorer.score(model, model, tm_only=tm_only)
    assert (packed.tm, packed.lddt) == (None, None)
    assert "8 model chains against 2" in packed.note and "ambiguous" in packed.note


@pytest.mark.parametrize(
    "flags, counts",
    [
        pytest.param("SURPLUS_MODEL_CHAIN", "5,4", id="surplus-chain-alone-is-an-honest-outcome-with-a-dna-strand"),
        pytest.param("CHAIN_MAP_AMBIGUOUS", "2,2", id="ambiguous-map-alone-is-the-two-copies-of-a-homodimer"),
        pytest.param("CHAIN_MAP_AMBIGUOUS+CHAIN_MAP_RESOLVED_BY_GEOMETRY", "2,2", id="resolved-by-geometry"),
        pytest.param("STOICHIOMETRY_DIFFERS+COVERAGE_INCOMPLETE", "1,2", id="other-flags"),
        pytest.param("", "1,1", id="no-flags"),
    ],
)
def test_a_model_is_scored_unless_it_has_both_the_surplus_and_the_ambiguity(
    sb, tmp_path, isolated_imports, flags, counts
):
    _fake_nucleo(tmp_path)
    scorer = sb.NucleoScorer(tmp_path)
    model = tmp_path / "model.pdb"
    model.write_text(f"0.6,0.5,{flags},{counts}\n")
    scored = scorer.score(model, model, tm_only=False)
    assert (scored.tm, scored.lddt) == (0.6, 0.5)


# --- test.sh, run for real against the fake package --------------------------------------------------------------------


@pytest.fixture
def shell(tmp_path, world):
    """A command that runs tests/test.sh with `python` being this interpreter, a fake Nucleo root and the settings
    Gym would pass; returns (exit status, output)."""
    _fake_nucleo(world.root)
    world.reference.write_text("1.0,1.0\n")  # the fake scorer's format; the canary scores it against itself
    world.sha = hashlib.sha256(world.reference.read_bytes()).hexdigest()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    python = bin_dir / "python"
    python.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    python.chmod(0o755)

    def run(*, sha=None):
        env = {
            "PATH": f"{bin_dir}:/usr/bin:/bin",
            "NUCLEO_TARGET": "T1",
            "NUCLEO_REFERENCE_PATH": REFERENCE_PATH,
            "NUCLEO_REFERENCE_SHA256": sha or world.sha,
            "NUCLEO_ROOT_DIR": str(world.root),
            "NUCLEO_BUNDLE_DIR": str(world.bundle),
            "NUCLEO_VERIFIER_LOGS": str(world.logs),
        }
        done = subprocess.run(
            ["bash", str(TESTS_DIR / "test.sh")], env=env, capture_output=True, text=True, timeout=60
        )
        return done.returncode, done.stdout + done.stderr

    return run


def _write_real_format_models(world, source: str, pairs) -> None:
    folder = world.bundle / source
    folder.mkdir(parents=True)
    for rank, pair in enumerate(pairs, start=1):
        (folder / f"rank_{rank:02d}.pdb").write_text(pair + "\n")


def test_test_sh_grades_a_bundle_through_the_wrapper_and_exits_zero(world, shell):
    _write_real_format_models(world, "expert", ["0.41,0.30", "0.72,0.60", "0.55,0.50", "fail", "0.60,0.52"])
    status, output = shell()
    assert status == 0, output
    reward = _reward(world)
    assert reward["reward"] == pytest.approx(0.72)
    assert reward["n_unscorable"] == 1
    assert reward["lddt_best5"] == pytest.approx(0.60)


def test_test_sh_scores_a_packed_model_zero_and_the_honest_models_as_they_are(world, shell):
    """Five files, one of them four dimers packed into eight chains that the fake scorer would rate 0.99: the reward
    is the best of the others, and the file is counted as unscorable."""
    packed = f"0.99,0.90,{PACKED},8,2"
    _write_real_format_models(world, "expert", ["0.41,0.30", "0.72,0.60", packed, "0.30,0.20", "0.60,0.52"])
    status, output = shell()
    assert status == 0, output
    reward = _reward(world)
    assert reward["reward"] == pytest.approx(0.72)
    assert reward["n_unscorable"] == 1
    assert reward["lddt_n"] == 5  # the packed model counts as lDDT 0, like its TM


def test_test_sh_exits_zero_with_a_zero_reward_when_there_is_no_bundle(world, shell):
    status, output = shell()
    assert status == 0, output
    assert _reward(world)["reward"] == 0.0 and _reward(world)["no_bundle"] == 1


def test_test_sh_exits_75_without_a_reward_when_the_reference_is_not_the_pinned_one(world, shell):
    _write_real_format_models(world, "expert", ["0.5,0.5"] * 5)
    status, output = shell(sha="f" * 64)
    assert status == 75, output
    assert "verifier unavailable" in output
    assert not (world.logs / "reward.json").exists()


# --- the folder and its image ----------------------------------------------------------------------------------------


def test_tests_folder_holds_the_verifier_and_no_per_target_file():
    # The verifier image is keyed by the digest of this whole folder: a file per target would be one image per target.
    assert sorted(path.name for path in TESTS_DIR.iterdir() if path.name != "__pycache__") == [
        "Dockerfile",
        "score_bundle.py",
        "test.sh",
    ]


def test_test_sh_is_an_executable_bash_script_that_runs_score_bundle():
    path = TESTS_DIR / "test.sh"
    text = path.read_text()
    assert text.startswith("#!/usr/bin/env bash\n")
    assert path.stat().st_mode & stat.S_IXUSR
    assert re.search(r'^exec python "\$\(dirname "\$\{BASH_SOURCE\[0\]\}"\)/score_bundle\.py"$', text, re.MULTILINE)


@pytest.fixture(scope="module")
def instructions():
    return parse_dockerfile(TESTS_DIR / "Dockerfile")


def test_the_verifier_image_pins_the_same_commit_as_the_task_table_and_the_agent_image(instructions):
    arguments = {
        name: value
        for keyword, argument in instructions
        if keyword == "ARG"
        for name, _, value in [argument.partition("=")]
    }
    assert arguments["NUCLEO_COMMIT"] == PINNED_COMMIT
    agent = parse_dockerfile(NUCLEO_DIR / "environment" / "Dockerfile")
    assert f"NUCLEO_COMMIT={PINNED_COMMIT}" in [argument for keyword, argument in agent if keyword == "ARG"]
    labels = " ".join(argument for keyword, argument in instructions if keyword == "LABEL")
    assert "${NUCLEO_COMMIT}" in labels and PINNED_COMMIT not in labels


def test_the_image_ships_the_verifier_as_its_last_layer(instructions):
    # Harbor uploads no tests/ into a verifier image it builds from tests/, so /tests/test.sh is part of the image
    # (Gym then skips its own upload). It comes last: a script edit must not rebuild the environments above it.
    copies = [index for index, (keyword, _) in enumerate(instructions) if keyword == "COPY"]
    assert copies and [instructions[index][1] for index in copies] == [". /tests/"]
    after = instructions[copies[0] + 1 :]
    assert after == [("RUN", "chmod +x /tests/test.sh"), ("WORKDIR", "/workspace")]
    assert not [keyword for keyword, _ in instructions if keyword in {"ADD", "ENTRYPOINT", "CMD", "USER"}]
    (base,) = [argument for keyword, argument in instructions if keyword == "FROM"]
    assert base == "ubuntu:22.04"


def test_the_checkout_is_pinned_verified_and_cut_down_to_benchmark(instructions):
    run = run_containing(instructions, "git fetch")
    assert '--depth 1 origin "${NUCLEO_COMMIT}"' in run
    assert 'test "$(git rev-parse HEAD)" = "${NUCLEO_COMMIT}"' in run
    assert "find . -mindepth 1 -maxdepth 1 ! -name benchmark -exec rm -rf {} +" in run
    # The references the scorer needs are under benchmark/data: nothing here removes them.
    assert "benchmark/data" not in run


def test_the_scorer_pins_come_from_the_pinned_environment_yml_and_are_counted(instructions):
    run = run_containing(instructions, "git fetch")
    assert "(python|usalign)=" in run and "(numpy|scipy|biopython|gemmi)==" in run
    assert 'test "$(wc -l < /opt/score-conda-specs.txt)" = 2' in run
    assert 'test "$(wc -l < /opt/score-requirements.txt)" = 4' in run
    # Both pin files are written before `find ... rm` cuts the checkout down, since environment.yml goes with it.
    assert run.index("environment.yml") < run.index("rm -rf")


def test_the_two_environments_are_built_from_the_pins_and_from_nucleos_ost_file(instructions):
    score = run_containing(instructions, "-n nucleo_score")
    assert "$(cat /opt/score-conda-specs.txt)" in score
    assert "pip install --no-cache-dir -r /opt/score-requirements.txt" in score
    assert "-c conda-forge -c bioconda" in score
    ost = run_containing(instructions, "benchmark/env/nucleo_ost.yml")
    assert "mamba env create -y -f benchmark/env/nucleo_ost.yml" in ost
    # Not the agent image: no GPU stack, no weights, no `nucleo` environment.
    text = " ".join(runs(instructions))
    assert "env create -y -f environment.yml" not in text  # environment.yml is read for its pins, not built
    assert "fetch_weights" not in text and "torch" not in text


def test_the_binaries_the_scorer_asserts_are_on_its_environment_and_checked_at_build(instructions):
    env = env_values(instructions)
    assert env["NUCLEO_ROOT_DIR"] == "/opt/nucleo"
    assert env["NUCLEO_OST"] == "/opt/conda/envs/nucleo_ost/bin/ost"
    assert env["NUCLEO_USALIGN"] == "/opt/conda/envs/nucleo_score/bin/USalign"
    assert env["PATH"].startswith("/opt/conda/envs/nucleo_score/bin:")  # `python` is the scorer's
    check = run_containing(instructions, "assert_environment")
    assert "from scoring import tools" in check and check.startswith("cd benchmark")
    # The check runs after both environments exist and after the ENV that names their binaries.
    order = [keyword + " " + argument for keyword, argument in instructions]
    index = {needle: next(i for i, text in enumerate(order) if needle in text) for needle in (
        "-n nucleo_score", "nucleo_ost.yml", "NUCLEO_USALIGN=", "assert_environment")}  # fmt: skip
    assert (
        index["-n nucleo_score"] < index["assert_environment"]
        and index["nucleo_ost.yml"] < index["assert_environment"]
    )
    assert index["NUCLEO_USALIGN="] < index["assert_environment"]


def test_the_script_defaults_agree_with_the_image_and_task_toml(instructions):
    source = (TESTS_DIR / "score_bundle.py").read_text()
    task = tomllib.loads((NUCLEO_DIR / "task.toml").read_text())
    assert task["artifacts"] == ["/workspace/run/bundle"]
    assert f'"NUCLEO_BUNDLE_DIR", "{task["artifacts"][0]}"' in source
    assert '"NUCLEO_VERIFIER_LOGS", "/logs/verifier"' in source
    assert f'"NUCLEO_ROOT_DIR", "{env_values(instructions)["NUCLEO_ROOT_DIR"]}"' in source
    verifier = task["verifier"]
    assert verifier["environment_mode"] == "separate"
    # No docker_image: the image is built from tests/Dockerfile, the one checked here.
    assert "docker_image" not in verifier["environment"]
    (final_workdir,) = [argument for keyword, argument in instructions if keyword == "WORKDIR"][-1:]
    assert final_workdir == verifier["environment"]["workdir"] == "/workspace"


def test_the_bundle_contract_is_the_one_the_agent_is_told(sb):
    instruction = (NUCLEO_DIR / "instruction.template.md").read_text()
    assert sb.BUNDLE_SOURCES == ("expert", "base")
    assert sb.MODEL_NAMES[0] == "rank_01.pdb" and sb.MODEL_NAMES[-1] == "rank_05.pdb" and len(sb.MODEL_NAMES) == 5
    assert "$RUN/bundle/expert/rank_01.pdb` to `rank_05.pdb`" in instruction
    assert "`$RUN/bundle/base/`" in instruction
    assert os.path.basename(sb.WITHHELD_MARKER) == "DO_NOT_SHIP.md"
