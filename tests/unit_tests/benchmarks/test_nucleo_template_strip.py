# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The agent image's build step that blanks template slots naming an evaluation target or released after the cutoff.

The tables are synthetic: a slot's cells hold a value that names the slot and row it came from, so a test can see which
slot moved where. Results are read back with plain `csv` and `gzip`, not with the code under test.
"""

import csv
import gzip
import importlib.util
import sys
from pathlib import Path

import pytest


SCRIPT = Path(__file__).resolve().parents[3] / "environments" / "nucleo" / "environment" / "strip_eval_templates.py"
CUTOFF = "2025-06-30"
N_SLOTS, N_ROWS = 5, 3
MMSEQS_FAMILIES = ("x", "y", "z", "identity", "n_aligned")
JOHNTBM_FAMILIES = ("x", "y", "z", "template_id", "similarity")
HIT_COLUMNS = ["slot", "template_id", "release_date", "evalue", "status", "rank", "gate_pass"]


@pytest.fixture(scope="module")
def strip():
    """environment/strip_eval_templates.py as a module (it is a build script of a task folder, not a package).

    No bytecode is written: that folder is the image's build context, and a `__pycache__` there would be part of it."""
    spec = importlib.util.spec_from_file_location("nucleo_strip_eval_templates", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    write_bytecode, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = write_bytecode
    yield module
    del sys.modules[spec.name]


def _header(families, n_slots=N_SLOTS):
    return ["ID", "resname", "resid"] + [f"{family}_{slot}" for slot in range(1, n_slots + 1) for family in families]


def _value(family, slot, row):
    return f"{family}{slot}.{row}"


def _rows(header, in_use, ids=None):
    """N_ROWS rows; a slot in use holds `<family><slot>.<row>` in every cell (its template id, when `ids` has one)."""
    rows = []
    for row in range(N_ROWS):
        cells = [f"X_A_{row + 1}", "G", str(row + 1)]
        for name in header[3:]:
            family, slot = name.rsplit("_", 1)
            if int(slot) not in in_use:
                cells.append("")
            elif family == "template_id" and ids:
                cells.append(ids[int(slot) - 1])
            else:
                cells.append(_value(family, int(slot), row))
        rows.append(cells)
    return rows


def _stage(tmp_path, targets):
    """A staged set with the `targets.tsv` that stage_public.py writes; `targets` is {label: cutoff}."""
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    with open(inputs / "targets.tsv", "w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(("target", "part", "cutoff", "description"))
        for label, cutoff in targets.items():
            writer.writerow((label, "external", cutoff, "a target"))
    return inputs


def _write_mmseqs(inputs, target, chain, hits, *, n_slots=N_SLOTS):
    """One chain's MMseqs table and hit table; `hits` is [(template_id, release_date)], one per written slot."""
    folder = inputs / target / "templates_mmseqs"
    folder.mkdir(parents=True, exist_ok=True)
    header = _header(MMSEQS_FAMILIES, n_slots)
    with gzip.open(folder / f"{chain}.templates.csv.gz", "wt", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(_rows(header, set(range(1, len(hits) + 1))))
    with open(folder / f"{chain}.hits.tsv", "w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(HIT_COLUMNS)
        for slot, (template_id, released) in enumerate(hits, start=1):
            writer.writerow((slot, template_id, released, "1E-10", "ok", slot, 1))
    return folder


def _write_johntbm(inputs, target, chain, ids):
    folder = inputs / target / "templates_johntbm"
    folder.mkdir(parents=True, exist_ok=True)
    header = _header(JOHNTBM_FAMILIES)
    with open(folder / f"{chain}.templates.csv", "w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(_rows(header, set(range(1, len(ids) + 1)), ids))
    return folder / f"{chain}.templates.csv"


def _read(path, *, delimiter=","):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as handle:
        rows = list(csv.reader(handle, delimiter=delimiter))
    return rows[0], rows[1:]


def _cells(header, rows, name):
    return [row[header.index(name)] for row in rows]


# --- what counts as an evaluation target's entry ----------------------------------------------------------------------


def test_the_evaluation_pdb_ids_are_the_labels_that_start_with_one(strip):
    labels = ["9M6CMONO", "9M6DMONO", "23VW", "MOL9", "tC19Z", "MOL11BAMHIDIMER"]
    assert strip.evaluation_pdb_ids(labels) == {"9M6C", "9M6D", "23VW"}


@pytest.mark.parametrize("template_id", ["9M6D_A", "9m6d_a", "9M6D:B", " 9M6D ", "9M6D"])
def test_a_template_id_names_its_entry_however_the_chain_is_written(strip, template_id):
    assert strip.entry_id(template_id) == "9M6D"


# --- MMseqs tables: the hit table says which entry and when -----------------------------------------------------------


def test_a_slot_released_after_the_cutoff_is_removed_and_the_slots_after_it_move_up(strip, tmp_path):
    inputs = _stage(tmp_path, {"9AAA": CUTOFF})
    folder = _write_mmseqs(
        inputs, "9AAA", "A", [("1ABC_A", "2020-01-01"), ("5XYZ_A", "2026-09-16"), ("2DEF_B", "2021-05-05")]
    )

    removals = strip.strip_inputs(inputs, apply=True)

    assert [(removal.slot, removal.template_id) for removal in removals] == [(2, "5XYZ_A")]
    assert "2026-09-16" in removals[0].reason and CUTOFF in removals[0].reason
    header, rows = _read(folder / "A.templates.csv.gz")
    assert _cells(header, rows, "x_1") == ["x1.0", "x1.1", "x1.2"]  # slot 1 stays
    assert _cells(header, rows, "x_2") == ["x3.0", "x3.1", "x3.2"]  # what was slot 3 is now slot 2
    assert _cells(header, rows, "identity_2") == ["identity3.0", "identity3.1", "identity3.2"]
    for slot in (3, 4, 5):  # every later slot is empty, as Nucleo's register check expects
        for family in MMSEQS_FAMILIES:
            assert _cells(header, rows, f"{family}_{slot}") == [""] * N_ROWS, f"{family}_{slot}"
    assert _cells(header, rows, "ID") == ["X_A_1", "X_A_2", "X_A_3"]  # the rows themselves are not touched
    hit_header, hits = _read(folder / "A.hits.tsv", delimiter="\t")
    assert _cells(hit_header, hits, "slot") == ["1", "0", "2"]  # extracted but not written, as upstream marks it
    assert _cells(hit_header, hits, "template_id") == ["1ABC_A", "5XYZ_A", "2DEF_B"]  # the record of hits stays


def test_an_entry_that_is_an_evaluation_target_is_removed_whatever_its_date(strip, tmp_path):
    inputs = _stage(tmp_path, {"9AAA": CUTOFF, "9BBB": CUTOFF})
    _write_mmseqs(inputs, "9AAA", "A", [("9BBB_A", "2020-01-01"), ("1ABC_A", "2020-01-01")])

    removals = strip.strip_inputs(inputs, apply=True)

    assert [(removal.slot, removal.template_id) for removal in removals] == [(1, "9BBB_A")]
    assert "evaluation target" in removals[0].reason


def test_a_target_may_keep_a_template_of_its_own_family_that_is_not_an_evaluation_target(strip, tmp_path):
    inputs = _stage(tmp_path, {"9AAA": CUTOFF})
    _write_mmseqs(inputs, "9AAA", "A", [("9AAB_A", "2025-06-29")])  # a sibling entry, before the cutoff
    assert strip.strip_inputs(inputs, apply=True) == []


def test_the_cutoff_day_itself_is_not_before_the_cutoff(strip, tmp_path):
    inputs = _stage(tmp_path, {"9AAA": CUTOFF})
    _write_mmseqs(inputs, "9AAA", "A", [("1ABC_A", "2025-06-29"), ("2DEF_A", CUTOFF)])
    removals = strip.strip_inputs(inputs, apply=True)
    assert [(removal.slot, removal.template_id) for removal in removals] == [(2, "2DEF_A")]


@pytest.mark.parametrize("released", ["", "n/a", "2025-13-45"])
def test_a_slot_without_a_usable_date_is_removed(strip, tmp_path, released):
    inputs = _stage(tmp_path, {"9AAA": CUTOFF})
    _write_mmseqs(inputs, "9AAA", "A", [("1ABC_A", released)])
    (removal,) = strip.strip_inputs(inputs, apply=True)
    assert "cannot be shown to precede the cutoff" in removal.reason


def test_the_cutoff_is_the_one_of_the_slots_own_target(strip, tmp_path):
    inputs = _stage(tmp_path, {"9AAA": "2025-06-30", "9CCC": "2026-04-30"})
    for target in ("9AAA", "9CCC"):
        _write_mmseqs(inputs, target, "A", [("1ABC_A", "2025-12-01")])
    removals = strip.strip_inputs(inputs, apply=True)
    assert [removal.table for removal in removals] == ["9AAA/templates_mmseqs/A.hits.tsv"]


def test_a_chain_with_no_slot_left_becomes_the_header_only_file_of_a_blank_template(strip, tmp_path):
    inputs = _stage(tmp_path, {"9AAA": CUTOFF})
    folder = _write_mmseqs(inputs, "9AAA", "A", [("5XYZ_A", "2026-09-16"), ("5XYZ_B", "2026-09-16")])
    original_header, _ = _read(folder / "A.templates.csv.gz")

    strip.strip_inputs(inputs, apply=True)

    header, rows = _read(folder / "A.templates.csv.gz")
    assert (header, rows) == (original_header, [])  # every column kept, no row: what `check_csv` of Nucleo calls blank
    hit_header, hits = _read(folder / "A.hits.tsv", delimiter="\t")
    assert _cells(hit_header, hits, "slot") == ["0", "0"]


def test_a_table_with_nothing_to_remove_is_left_byte_for_byte(strip, tmp_path):
    inputs = _stage(tmp_path, {"9AAA": CUTOFF})
    folder = _write_mmseqs(inputs, "9AAA", "A", [("1ABC_A", "2020-01-01"), ("2DEF_B", "2021-05-05")])
    before = {path.name: path.read_bytes() for path in folder.iterdir()}

    assert strip.strip_inputs(inputs, apply=True) == []

    assert {path.name: path.read_bytes() for path in folder.iterdir()} == before


def test_a_rewritten_gzip_file_carries_no_timestamp(strip, tmp_path):
    inputs = _stage(tmp_path, {"9AAA": CUTOFF})
    folder = _write_mmseqs(inputs, "9AAA", "A", [("5XYZ_A", "2026-09-16")])
    strip.strip_inputs(inputs, apply=True)
    assert (folder / "A.templates.csv.gz").read_bytes()[4:8] == b"\0\0\0\0"  # the gzip header's mtime field


def test_a_table_the_hit_table_disagrees_with_is_an_error_and_not_left_half_done(strip, tmp_path, capsys):
    inputs = _stage(tmp_path, {"9AAA": CUTOFF})
    folder = _write_mmseqs(
        inputs, "9AAA", "A", [("1ABC_A", "2020-01-01"), ("5XYZ_A", "2026-09-16"), ("2DEF_B", "2021-05-05")], n_slots=2
    )  # the hit table names a third slot that the CSV has no columns for
    before = (folder / "A.templates.csv.gz").read_bytes(), (folder / "A.hits.tsv").read_bytes()

    assert strip.main([str(inputs)]) == 1

    assert "no columns for slot [3]" in capsys.readouterr().err
    assert ((folder / "A.templates.csv.gz").read_bytes(), (folder / "A.hits.tsv").read_bytes()) == before


# --- JohnTBM tables: the template id only -----------------------------------------------------------------------------


def test_a_johntbm_slot_naming_an_evaluation_target_is_removed_with_its_columns_moved_together(strip, tmp_path):
    inputs = _stage(tmp_path, {"9AAA": CUTOFF, "9BBB": CUTOFF})
    table = _write_johntbm(inputs, "9AAA", "A", ["6HYK", "9BBB", "1TOB"])

    removals = strip.strip_inputs(inputs, apply=True)

    assert [(removal.slot, removal.template_id) for removal in removals] == [(2, "9BBB")]
    header, rows = _read(table)
    assert _cells(header, rows, "template_id_1") == ["6HYK"] * N_ROWS
    assert _cells(header, rows, "template_id_2") == ["1TOB"] * N_ROWS  # id, coordinates and similarity of old slot 3
    assert _cells(header, rows, "x_2") == ["x3.0", "x3.1", "x3.2"]
    assert _cells(header, rows, "similarity_2") == ["similarity3.0", "similarity3.1", "similarity3.2"]
    assert all(_cells(header, rows, f"{family}_3") == [""] * N_ROWS for family in JOHNTBM_FAMILIES)


def test_a_johntbm_table_has_no_dates_so_an_old_looking_entry_stays(strip, tmp_path):
    inputs = _stage(tmp_path, {"9AAA": CUTOFF})
    table = _write_johntbm(inputs, "9AAA", "A", ["6HYK", "1TOB"])
    before = table.read_bytes()
    assert strip.strip_inputs(inputs, apply=True) == []
    assert table.read_bytes() == before


# --- the whole step ---------------------------------------------------------------------------------------------------


def test_the_step_reports_what_it_removed_and_a_second_run_finds_nothing(strip, tmp_path, capsys):
    inputs = _stage(tmp_path, {"9AAA": CUTOFF, "9BBB": CUTOFF})
    _write_mmseqs(inputs, "9AAA", "A", [("1ABC_A", "2020-01-01"), ("5XYZ_A", "2026-09-16")])
    _write_johntbm(inputs, "9BBB", "A", ["9AAA", "6HYK"])

    assert strip.main([str(inputs)]) == 0
    output = capsys.readouterr().out
    assert "removed 2 template slots" in output
    assert "9AAA/templates_mmseqs/A.hits.tsv: slot 2 (5XYZ_A)" in output

    assert strip.main([str(inputs)]) == 0
    assert "removed 0 template slots" in capsys.readouterr().out


def test_the_step_fails_the_build_when_a_slot_is_still_there_after_it_ran(strip, tmp_path, monkeypatch, capsys):
    inputs = _stage(tmp_path, {"9AAA": CUTOFF})
    _write_mmseqs(inputs, "9AAA", "A", [("5XYZ_A", "2026-09-16")])
    real = strip.strip_mmseqs_chain
    # A removal that reports itself done and writes nothing: the read-back pass must catch it.
    monkeypatch.setattr(strip, "strip_mmseqs_chain", lambda *args, apply, **kwargs: real(*args, apply=False, **kwargs))

    assert strip.main([str(inputs)]) == 1
    assert "STILL THERE" in capsys.readouterr().err


def test_a_folder_that_is_not_a_staged_set_is_an_error_and_not_a_pass(strip, tmp_path, capsys):
    assert strip.main([str(tmp_path)]) == 1  # no targets.tsv
    assert "targets.tsv" in capsys.readouterr().err
