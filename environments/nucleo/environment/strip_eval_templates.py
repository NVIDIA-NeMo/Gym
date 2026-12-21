# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Blank the staged template slots that would hand an agent the structure of an evaluation target.

The agent image stages the template candidates of all 32 targets under one folder (`/opt/nucleo_inputs`), and an agent
can read every target's folder. `stage_public.py` copies them byte for byte from the paper's cells and checks that. Two
kinds of slot in them are an answer, not a template:

- a slot whose entry is itself an evaluation target (the MMseqs table of 9M6CMONO holds two chains of 9M6D);
- a slot of an entry released on or after its target's cutoff (the same table holds 18, all released 2026-09-16, for a
  cutoff of 2025-06-30).

Run after `stage_public.py`, this removes both, then checks its own output and exits non-zero if a slot of either kind is
left. It is the image build's only change to the staged inputs, so those targets' inputs differ from the paper's cells.

How a table is read. `templates_mmseqs/<chain>.hits.tsv` says which entry each written slot of
`<chain>.templates.csv.gz` is (`slot`, `template_id`, `release_date`); a slot released on or after the cutoff, or whose
date is missing, is removed, as `scripts/templates/mmseqs_one.py` of Nucleo drops what is not before the cutoff.
`templates_johntbm/<chain>.templates.csv` has no dates, only `template_id_<k>`, so only the evaluation-target rule applies.

How a slot is removed. The surviving slots move up to 1, 2, ... and every later slot is emptied, the form Nucleo's own
register check expects (`check_csv` of `mmseqs_one.py`: the slots in use come first, a template with none is a header-only
file). In a hit table a removed row keeps its place with `slot` 0, as a hit that was extracted but not written does.
A table with nothing to remove is left untouched, byte for byte. The file formats are Nucleo's (a specification, not
copied code).

    python strip_eval_templates.py /opt/nucleo_inputs
"""

import argparse
import csv
import gzip
import io
import re
import sys
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path


MMSEQS_FOLDER = "templates_mmseqs"
JOHNTBM_FOLDER = "templates_johntbm"
PDB_ID = re.compile(r"[0-9][A-Za-z0-9]{3}")
SLOT_COLUMN = re.compile(r"(?P<family>.+)_(?P<slot>\d+)")


@dataclass(frozen=True)
class Removal:
    """One template slot taken out of one table."""

    table: str
    slot: int
    template_id: str
    reason: str

    def __str__(self) -> str:
        return f"{self.table}: slot {self.slot} ({self.template_id}) {self.reason}"


def evaluation_pdb_ids(labels: Iterable[str]) -> frozenset[str]:
    """The PDB ids of the evaluation targets: a label starts with its PDB id (`9M6CMONO` is 9M6C). The internal
    targets (`MOL9`, `tC19Z`) have none, so no template can be one of them."""
    return frozenset(label[:4].upper() for label in labels if PDB_ID.fullmatch(label[:4]))


def entry_id(template_id: str) -> str:
    """The PDB id a template id names: `9M6D_A`, `6hyk` and `1ABC:B` all start with it."""
    return template_id.strip()[:4].upper()


def removal_reason(
    template_id: str, released: str | None, cutoff: date, evaluation_ids: Collection[str]
) -> str | None:
    """Why this slot may not stay (None when it may). `released` is None for a table that carries no dates."""
    if entry_id(template_id) in evaluation_ids:
        return "is the entry of an evaluation target"
    if released is None:
        return None
    try:
        when = date.fromisoformat(released)
    except ValueError:
        return f"has no usable release date ({released!r}), so it cannot be shown to precede the cutoff {cutoff}"
    return None if when < cutoff else f"was released {when}, not before the cutoff {cutoff}"


def read_table(path: Path, *, delimiter: str) -> tuple[list[str], list[list[str]]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as handle:
        rows = list(csv.reader(handle, delimiter=delimiter))
    if not rows:
        raise ValueError(f"{path}: the file is empty, not even a header")
    return rows[0], rows[1:]


def write_table(path: Path, header: Sequence[str], rows: Iterable[Sequence[str]], *, delimiter: str) -> None:
    """Replace `path` atomically, in the form Nucleo writes it (a gzip file carries no timestamp)."""
    temporary = path.with_name(f".{path.name}.tmp")
    with open(temporary, "wb") as raw:
        sink = gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) if path.suffix == ".gz" else raw
        with io.TextIOWrapper(sink, encoding="utf-8", newline="") as text:
            writer = csv.writer(text, delimiter=delimiter, lineterminator="\n")
            writer.writerow(header)
            writer.writerows(rows)
    temporary.replace(path)


def slot_columns(header: Sequence[str]) -> dict[int, dict[str, int]]:
    """{slot: {column family: index}} of the `<family>_<slot>` columns (`x_3` is slot 3, family `x`)."""
    slots: dict[int, dict[str, int]] = {}
    for index, name in enumerate(header):
        match = SLOT_COLUMN.fullmatch(name)
        if match:
            slots.setdefault(int(match["slot"]), {})[match["family"]] = index
    return slots


def compact_slots(header: Sequence[str], rows: Iterable[Sequence[str]], keep: Sequence[int]) -> list[list[str]]:
    """`rows` with the slots in `keep` moved to slots 1, 2, ... in that order and every other slot emptied."""
    columns = slot_columns(header)
    missing = [slot for slot in keep if slot not in columns]
    if missing:
        raise ValueError(f"the table has no columns for slot {missing}")
    compacted = []
    for row in rows:
        moved = list(row)
        for slot, fields in columns.items():
            for family, index in fields.items():
                moved[index] = row[columns[keep[slot - 1]][family]] if slot <= len(keep) else ""
        compacted.append(moved)
    return compacted


def strip_mmseqs_chain(
    hits: Path, inputs: Path, cutoff: date, evaluation_ids: Collection[str], *, apply: bool
) -> list[Removal]:
    """The slots of one chain's MMseqs table that may not stay; with `apply`, removed from the table and its hits."""
    hit_header, hit_rows = read_table(hits, delimiter="\t")
    column = {name: index for index, name in enumerate(hit_header)}
    written = sorted((int(row[column["slot"]]), row) for row in hit_rows if row[column["slot"]] not in ("", "0"))
    removals: list[Removal] = []
    for slot, row in written:
        reason = removal_reason(row[column["template_id"]], row[column["release_date"]], cutoff, evaluation_ids)
        if reason:
            removals.append(Removal(str(hits.relative_to(inputs)), slot, row[column["template_id"]], reason))
    if not removals or not apply:
        return removals

    removed = {removal.slot for removal in removals}
    keep = [slot for slot, _ in written if slot not in removed]
    table = hits.with_name(hits.name.removesuffix(".hits.tsv") + ".templates.csv.gz")
    header, rows = read_table(table, delimiter=",")
    write_table(table, header, compact_slots(header, rows, keep) if keep else [], delimiter=",")
    new_slot = {old: new for new, old in enumerate(keep, start=1)}
    for old, row in written:
        row[column["slot"]] = str(new_slot.get(old, 0))
    write_table(hits, hit_header, hit_rows, delimiter="\t")
    return removals


def strip_johntbm_chain(table: Path, inputs: Path, evaluation_ids: Collection[str], *, apply: bool) -> list[Removal]:
    """The slots of one chain's JohnTBM table that name an evaluation target; with `apply`, removed from it."""
    header, rows = read_table(table, delimiter=",")
    columns = slot_columns(header)
    in_use = [slot for slot, fields in sorted(columns.items()) if any(row[i] for row in rows for i in fields.values())]
    removals: list[Removal] = []
    for slot in in_use:
        index = columns[slot].get("template_id")
        for template_id in sorted({row[index] for row in rows if index is not None and row[index]}):
            reason = removal_reason(template_id, None, date.max, evaluation_ids)
            if reason:
                removals.append(Removal(str(table.relative_to(inputs)), slot, template_id, reason))
    if not removals or not apply:
        return removals

    removed = {removal.slot for removal in removals}
    write_table(table, header, compact_slots(header, rows, [s for s in in_use if s not in removed]), delimiter=",")
    return removals


def read_cutoffs(inputs: Path) -> dict[str, date]:
    """{target: template cutoff} from the `targets.tsv` that `stage_public.py` writes beside the target folders."""
    with open(inputs / "targets.tsv", encoding="utf-8", newline="") as handle:
        return {row["target"]: date.fromisoformat(row["cutoff"]) for row in csv.DictReader(handle, delimiter="\t")}


def strip_inputs(inputs: Path, *, apply: bool) -> list[Removal]:
    """The slots of the whole staged set that may not stay; with `apply`, removed. Without it, a read-only check."""
    cutoffs = read_cutoffs(inputs)
    evaluation_ids = evaluation_pdb_ids(cutoffs)
    removals: list[Removal] = []
    for target, cutoff in sorted(cutoffs.items()):
        for hits in sorted((inputs / target / MMSEQS_FOLDER).glob("*.hits.tsv")):
            removals += strip_mmseqs_chain(hits, inputs, cutoff, evaluation_ids, apply=apply)
        for table in sorted((inputs / target / JOHNTBM_FOLDER).glob("*.templates.csv")):
            removals += strip_johntbm_chain(table, inputs, evaluation_ids, apply=apply)
    return removals


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n", 1)[0])
    parser.add_argument("inputs", type=Path, help="the staged input set: targets.tsv and one folder per target")
    args = parser.parse_args(argv)
    try:
        removals = strip_inputs(args.inputs, apply=True)
        left = strip_inputs(args.inputs, apply=False)  # the output, read again
    except (OSError, ValueError, KeyError) as error:
        print(f"strip_eval_templates: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    for removal in removals:
        print(f"removed {removal}")
    print(f"removed {len(removals)} template slots from the staged inputs")
    for removal in left:
        print(f"STILL THERE {removal}", file=sys.stderr)
    return 1 if left else 0


if __name__ == "__main__":
    sys.exit(main())
