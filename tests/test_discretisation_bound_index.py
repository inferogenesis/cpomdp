"""The claim-to-check table in the hand derivation's write-up points at real code.

A reviewer reads a line of the derivation, asks how it is known, and looks up the
function that checks it. A row that names a function which was renamed or removed sends
them nowhere, so each row is resolved here.
"""

import importlib
import re
from pathlib import Path

WRITE_UP = (
    Path(__file__).parents[1] / "research" / "discretisation_bound_hand_derivation.md"
)
EVIDENCE = {
    "exact",
    "certified",
    "high-precision",
    "quadrature",
    "float",
    "sampled",
    "none",
}
STEPS = (
    "Prelims",
    "Step 1",
    "Step 1.4",
    "Step 1.5",
    "Step 1.6",
    "Step 1.7",
    "Step 1.8",
    "Step 2",
    "Step 3",
)


def _index() -> str:
    """Every `## INDEX` entry of the write-up. Other dated entries sit between them."""
    text = WRITE_UP.read_text(encoding="utf-8")
    return "\n".join(
        section for section in text.split("\n## ") if section.startswith("INDEX ")
    )


def _rows() -> list[tuple[str, str]]:
    """The check cell and the evidence cell of every row of every table."""
    rows = []
    for line in _index().splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if not line.startswith("| ") or cells[0] in {"Where", "Claim", "---"}:
            continue
        rows.append((cells[-2], cells[-1]))
    return rows


def test_every_step_of_part_two_has_a_table():
    index = _index()
    for step in STEPS:
        assert f"### {step}," in index, step


def test_every_row_states_a_known_kind_of_evidence():
    rows = _rows()
    assert len(rows) > 240
    for check, evidence in rows:
        assert evidence in EVIDENCE, (check, evidence)


def test_a_row_has_a_check_unless_its_evidence_is_none():
    for check, evidence in _rows():
        assert (check == "") == (evidence == "none"), (check, evidence)


def test_every_function_a_row_names_exists():
    named = {
        name for check, _ in _rows() for name in re.findall(r"`(\w+\.\w+)`", check)
    }
    assert len(named) > 60
    for name in sorted(named):
        module_name, function_name = name.split(".")
        module = importlib.import_module(f"research.discretisation_bound.{module_name}")
        assert callable(getattr(module, function_name, None)), name
