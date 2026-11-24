"""Registry of every frozen constant in VCIR-SAF, with its provenance.

A reviewer's first question about a training-free method is "where did these
numbers come from". Every constant below therefore carries

``value``
    The number the shipped code uses.
``source``
    ``"architecture"`` (a structural choice, not fitted), ``"dev-grid"`` (selected on
    the development seeds from a pre-declared grid), ``"frozen-protocol"`` (fixed
    by an earlier registered protocol and never re-selected), or ``"numerical"``
    (a guard against division by zero, not a modelling choice).
``fitted_on``
    The data the value was chosen on, or ``None``.
``evidence``
    Artifact or protocol that records the choice, or ``None``.

This is the single source of truth: ``configs/method/saf.yaml`` is refused by
:mod:`vcirsaf.cfg.config` unless it mirrors these values, and ``tests/test_constants.py``
fails if the module drifts from the registry.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class Constant:
    name: str
    value: Any
    source: str
    fitted_on: str | None
    evidence: str | None
    note: str = ""


# --- SAF: support-anchored filtering (vcirsaf/models/saf.py) ----------------
SAF = (
    Constant("saf_neighbours", 40, "dev-grid", "Real-IAD QS dev seeds",
             "candidate-neighbour size on a k-sweep plateau",
             "in-batch descriptor-neighbour candidate size n"),
    Constant("saf_quantile", 0.3, "frozen-protocol", "Real-IAD QS",
             "q of the per-panel support-score distribution; the sensitivity "
             "grid q in {0.2,0.3,0.4,0.5} is Table 10 of the paper and the "
             "frozen 0.3 is NOT the grid optimum (0.2 is +0.006 higher)",
             "within-batch quantile that decides which candidates are regular"),
    Constant("saf_min_keep", 8, "frozen-protocol", "Real-IAD QS",
             "floor on retained candidates when the quantile keeps too few "
             "(min_keep in {4,8,16} is Table 10)",
             "floor on the admission set"),
    Constant("top_fraction", 0.01, "architecture", None,
             "fraction of query tokens averaged into the image score",
             "top-1% distance pooling"),
    Constant("resolution", 448, "architecture", None,
             "DINOv2-S/14 input: short edge to 512, centre crop 448",
             "token grid is 32x32=1024 patches"),
)

GROUPS = {"saf": SAF}

SOURCES = ("architecture", "dev-grid", "frozen-protocol", "numerical")


def audit() -> list[dict]:
    """Every frozen constant as a flat record, in declaration order."""
    records = []
    for group, constants in GROUPS.items():
        for constant in constants:
            record = asdict(constant)
            record["group"] = group
            records.append(record)
    return records


def by_source(source: str) -> list[Constant]:
    if source not in SOURCES:
        raise ValueError(f"unknown source {source!r}; expected one of {SOURCES}")
    return [c for constants in GROUPS.values() for c in constants
            if c.source == source]


def get(name: str) -> Constant:
    for constants in GROUPS.values():
        for constant in constants:
            if constant.name == name:
                return constant
    raise KeyError(name)


def markdown() -> str:
    """The audit table as a Markdown section (paper appendix / README)."""
    lines = [
        "| constant | value | source | fitted on | evidence |",
        "|---|---:|---|---|---|",
    ]
    for record in audit():
        lines.append(
            f"| `{record['name']}` | {record['value']} | {record['source']} | "
            f"{record['fitted_on'] or '—'} | {record['evidence'] or '—'} |")
    return "\n".join(lines)
