"""Load the Fazelnia et al. (RE 2024) conflict-detection dataset (Task 3) into one clean model.

The workbook's sheets are laid out inconsistently, so this module is the single place that
knows about them. Everything downstream works with `Requirement`, `Document` and `Conflict`.

Cleaning rules (each one is a quirk of the released data):
- Whitespace is collapsed, since the sheets contain double spaces and stray line breaks.
- Excel character escapes (`_xHHHH_`) are decoded, and the C1 control characters they produce are
  read as Windows-1252: P6 and P10 store the apostrophe in "product's" as `_x0092_` (U+0092), the
  Windows-1252 right single quotation mark read under the wrong encoding.
- Duplicate requirement texts within a document are kept once (the first occurrence).
- Conflicts are unordered pairs; repeated rows count once.
- A conflict row whose two texts are identical is dropped (one exists in ETCS).
- Requirement IDs are `<doc>-<n>`: `n` is the sheet's ID column where there is one (P2, ETCS,
  Library, Coffee Machine) and the 1-based row number otherwise (P6, P10, Broker).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import openpyxl

DEFAULT_XLSX = Path(__file__).resolve().parents[2] / "data" / "raw" / "fazelnia2024nli" / "NLI-RE-Datasets.xlsx"

DEV_DOCUMENT = "Coffee"
TEST_DOCUMENTS = ("P2", "P6", "P10", "Broker", "ETCS", "Library")


@dataclass(frozen=True)
class Requirement:
    id: str  # e.g. "Broker-3"
    doc: str
    text: str


@dataclass(frozen=True)
class Document:
    name: str
    requirements: tuple[Requirement, ...]  # unique texts, in sheet order

    def by_id(self, req_id: str) -> Requirement:
        for r in self.requirements:
            if r.id == req_id:
                return r
        raise KeyError(req_id)

    @property
    def n_pairs(self) -> int:
        n = len(self.requirements)
        return n * (n - 1) // 2


@dataclass(frozen=True)
class Conflict:
    doc: str
    pair: frozenset[str]  # two requirement IDs; order carries no meaning
    type: str | None  # the dataset's "Detailed Label"; only P2, P6, P10 and Broker have one


@dataclass(frozen=True)
class Dataset:
    documents: dict[str, Document]
    conflicts: tuple[Conflict, ...]

    def conflicts_in(self, doc: str) -> list[Conflict]:
        return [c for c in self.conflicts if c.doc == doc]


_EXCEL_ESCAPE = re.compile(r"_x([0-9A-Fa-f]{4})_")
_C1_CONTROLS = re.compile("[\u0080-\u009f]")


def _cp1252(match: re.Match[str]) -> str:
    try:
        return bytes([ord(match.group())]).decode("cp1252")
    except UnicodeDecodeError:  # five C1 bytes are unassigned in Windows-1252
        return ""


def _norm(text: object) -> str:
    text = _EXCEL_ESCAPE.sub(lambda m: chr(int(m.group(1), 16)), str(text))
    text = _C1_CONTROLS.sub(_cp1252, text)
    return re.sub(r"\s+", " ", text).strip()


def _rows(wb: openpyxl.Workbook, sheet: str) -> list[tuple]:
    return list(wb[sheet].iter_rows(values_only=True))[1:]  # drop the header row


def _document(name: str, numbered_texts: list[tuple[int, str]]) -> Document:
    seen: set[str] = set()
    reqs = []
    for n, text in numbered_texts:
        if text not in seen:
            seen.add(text)
            reqs.append(Requirement(id=f"{name}-{n}", doc=name, text=text))
    return Document(name=name, requirements=tuple(reqs))


def load(path: Path | str = DEFAULT_XLSX) -> Dataset:
    wb = openpyxl.load_workbook(path, read_only=True)

    docs = {
        "P2": _document("P2", [(int(r[1]), _norm(r[2])) for r in _rows(wb, "task3-project2") if r[2]]),
        "P6": _document("P6", [(i, _norm(r[1])) for i, r in enumerate((r for r in _rows(wb, "task3-project6") if r[1]), 1)]),
        "P10": _document("P10", [(i, _norm(r[1])) for i, r in enumerate((r for r in _rows(wb, "task3-project10") if r[1]), 1)]),
        "Broker": _document("Broker", [(i, _norm(r[0])) for i, r in enumerate((r for r in _rows(wb, "task3-Broker-All") if r[0]), 1)]),
    }
    for name, sheet in [("ETCS", "task3-ETCS-GOLD"), ("Library", "task3-Library-Gold"), ("Coffee", "task3-Coffee-GOLD")]:
        docs[name] = _document(name, [(int(r[0]), _norm(r[1])) for r in _rows(wb, sheet) if r[0] is not None and r[1]])

    # Conflicts arrive as text; map each text to its document's (first-occurrence) requirement ID.
    id_of = {(d.name, r.text): r.id for d in docs.values() for r in d.requirements}
    raw: list[tuple[str, str, str, str | None]] = []
    project = {2: "P2", 6: "P6", 10: "P10"}
    for r in _rows(wb, "task3-conflicts-p2-p6-p10"):
        if r[0]:
            raw.append((project[int(r[0])], _norm(r[1]), _norm(r[2]), r[4]))
    for r in _rows(wb, "task3-conflicts-Broker"):
        if r[0]:
            raw.append(("Broker", _norm(r[0]), _norm(r[1]), r[3]))
    for name, sheet in [("ETCS", "task3-ETCS-GOLD-Conflict"), ("Library", "task3-Library-Gold-Conflict"), ("Coffee", "task3-Coffee-GOLD-Conflict")]:
        for r in _rows(wb, sheet):
            if r[0] is not None:
                raw.append((name, _norm(r[2]), _norm(r[3]), None))

    conflicts: dict[tuple[str, frozenset[str]], Conflict] = {}
    for doc, a, b, ctype in raw:
        ids = frozenset((id_of[(doc, a)], id_of[(doc, b)]))  # KeyError here means the answer key and requirement list disagree
        if len(ids) == 2:
            conflicts.setdefault((doc, ids), Conflict(doc=doc, pair=ids, type=ctype))
    return Dataset(documents=docs, conflicts=tuple(conflicts.values()))
