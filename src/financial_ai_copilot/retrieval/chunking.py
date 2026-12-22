"""Deterministic retrieval units from the stored elements of one document version.

Every unit belongs to exactly one section, the unit of relevance of the benchmark, so different
chunking configurations remain comparable by ``section_id``. ``S0`` is what precedes the first
section: it is indexed, but it is not a canonical section.

The text of a unit holds only what the document itself shows: title, version, section headings,
paragraphs and table grids. Identifiers of tables, rows, columns and cells are kept apart, in
``structure``. Nothing of the source text is rewritten, instructions found in it included.
"""

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import groupby
from typing import Any

from financial_ai_copilot.ingestion.model import Element
from financial_ai_copilot.retrieval.config import ChunkingConfig

PREAMBLE = "S0"
_TEXT_TYPES = ("HEADING", "PARAGRAPH", "LIST", "LIST_ITEM", "CODE")
_SENTENCE = re.compile(r"(?<=[.!?;:])\s+")


@dataclass(frozen=True)
class Unit:
    retrieval_unit_id: str
    document_id: str
    document_version: str
    source_sha256: str
    application_id: str | None
    document_scope: str
    trust_level: str
    verification_status: str
    ingestion_status: str
    section_id: str
    section_path: list[str]
    unit_kind: str  # TEXT | TABLE
    element_ids: list[str]
    chunk_index: int  # within its section
    position: int  # sequence_no of its first element
    heading: str
    body: str
    structure: dict[str, Any] | None

    @property
    def content(self) -> str:
        return f"{self.heading}\n\n{self.body}" if self.body else self.heading

    @property
    def content_sha256(self) -> str:
        return hashlib.sha256(self.content.encode("utf-8")).hexdigest()


@dataclass
class _Draft:
    kind: str
    body: str
    element_ids: list[str]
    position: int
    path: list[str]
    structure: dict[str, Any] | None = None


def _split(text: str, limit: int) -> list[str]:
    """Pieces of at most ``limit`` characters, cut between sentences, then words."""
    if len(text) <= limit:
        return [text]
    pieces: list[str] = []
    for sentence in _SENTENCE.split(text):
        while len(sentence) > limit:
            cut = sentence.rfind(" ", 0, limit + 1)
            cut = cut if cut > 0 else limit
            pieces.append(sentence[:cut].rstrip())
            sentence = sentence[cut:].lstrip()
        if sentence:
            pieces.append(sentence)
    return pieces


def _text_drafts(elements: Sequence[Element], config: ChunkingConfig) -> list[_Draft]:
    """Consecutive text elements of a section, packed up to the target size."""
    pieces = [
        (piece, element)
        for element in elements
        if element.text
        for piece in _split(element.text, config.max_chars)
    ]
    groups: list[list[tuple[str, Element]]] = []
    current: list[tuple[str, Element]] = []
    for piece in pieces:
        size = sum(len(text) + 1 for text, _ in current)
        if current and size + len(piece[0]) > config.target_chars:
            groups.append(current)
            overlap: list[tuple[str, Element]] = []
            for previous in reversed(current):
                carried = sum(len(text) + 1 for text, _ in [previous, *overlap])
                if carried > config.overlap_chars or carried + len(piece[0]) > config.max_chars:
                    break
                overlap.insert(0, previous)
            current = overlap
        current.append(piece)
    if current:
        groups.append(current)
    # Containers without text of their own (LIST) stay traceable through the first unit.
    silent = [e.element_id for e in elements if not e.text]
    return [
        _Draft(
            "TEXT",
            "\n".join(text for text, _ in group),
            list(dict.fromkeys([*(silent if i == 0 else []), *(e.element_id for _, e in group)])),
            group[0][1].sequence_no,
            _common_path([e for _, e in group]),
        )
        for i, group in enumerate(groups)
    ]


def _common_path(elements: Sequence[Element]) -> list[str]:
    path = list(elements[0].section_path)
    for element in elements[1:]:
        size = 0
        for a, b in zip(path, element.section_path, strict=False):
            if a != b:
                break
            size += 1
        path = path[:size]
    return path


def _table_drafts(table: Element, cells: Sequence[Element], config: ChunkingConfig) -> list[_Draft]:
    """A table as one unit: each data row with the header of every value. Split by rows, with the
    header repeated, only above ``table_max_chars``."""
    rows = {
        index: sorted(group, key=lambda c: c.col_idx)
        for index, group in groupby(
            sorted(cells, key=lambda c: (c.row_idx, c.col_idx)), key=lambda c: c.row_idx
        )
    }
    headers = [
        i for i, row in rows.items() if i == 0 or all(c.is_column_header for c in row if c.text)
    ]
    labels: dict[int, list[str]] = {}
    for index in headers:
        for cell in rows[index]:
            for col in range(cell.col_idx, cell.col_idx + (cell.col_span or 1)):
                if cell.text and cell.text not in labels.setdefault(col, []):
                    labels[col].append(cell.text)
    columns = {col: " / ".join(texts) for col, texts in labels.items()}
    header_line = "Columnas: " + " | ".join(columns.get(c, "") for c in range(table.n_cols or 0))

    lines: list[tuple[str, int]] = []
    for index, row in rows.items():
        if index in headers:
            continue
        values = [
            f"{columns[c.col_idx]}: {c.text}" if columns.get(c.col_idx) else c.text
            for c in row
            if c.col_idx
        ]
        first = next((c.text for c in row if not c.col_idx), "")
        lines.append((" | ".join([first, *values]), index))

    parts: list[list[tuple[str, int]]] = [[]]
    for line in lines:
        size = len(header_line) + sum(len(text) + 1 for text, _ in parts[-1])
        if parts[-1] and size + len(line[0]) + 1 > config.table_max_chars:
            parts.append([])
        parts[-1].append(line)

    drafts = []
    for part in parts:
        indexes = [index for _, index in part]
        used = [*headers, *indexes]
        structure = {
            "table_id": table.table_id,
            "unit": table.unit,
            "header_rows": headers,
            "columns": [
                {"col_idx": c.col_idx, "column_id": c.column_id}
                for c in rows[max(headers)]
                if c.column_id
            ]
            or [
                {"col_idx": c.col_idx, "column_id": c.column_id}
                for c in rows.get(indexes[0] if indexes else 0, [])
                if c.column_id
            ],
            "rows": [
                {
                    "row_idx": index,
                    "row_id": rows[index][0].row_id,
                    "cells": [
                        {"element_id": c.element_id, "column_id": c.column_id, "col_idx": c.col_idx}
                        for c in rows[index]
                    ],
                }
                for index in used
            ],
        }
        drafts.append(
            _Draft(
                "TABLE",
                "\n".join([header_line, *(text for text, _ in part)]),
                [table.element_id, *(c.element_id for i in used for c in rows[i])],
                table.sequence_no,
                list(table.section_path),
                structure,
            )
        )
    return drafts


def build_units(elements: Sequence[Element], config: ChunkingConfig) -> list[Unit]:
    """Units of one document version, in document order."""
    ordered = sorted(elements, key=lambda e: e.sequence_no)
    if not ordered:
        return []
    if len({(e.document_id, e.document_version) for e in ordered}) != 1:
        raise ValueError("elements of one document version are required")
    first = ordered[0]
    title = first.section_path[0] if first.section_path else first.document_id
    cells: dict[str, list[Element]] = {}
    for element in ordered:
        if element.element_type == "CELL":
            cells.setdefault(element.parent_element_id, []).append(element)

    units: list[Unit] = []
    sections: dict[str, list[Element]] = {}
    for element in ordered:
        if element.element_type != "CELL":
            sections.setdefault(element.section_id or PREAMBLE, []).append(element)

    for section_id, members in sections.items():
        # The heading of the section titles every unit of it; it is not repeated in a body.
        opening = None
        head = members[0]
        if head.element_type == "HEADING" and (
            section_id != PREAMBLE or head.section_path == [title]
        ):
            opening, members = head, members[1:]
        drafts: list[_Draft] = []
        for is_table, run in groupby(members, key=lambda e: e.element_type == "TABLE"):
            run = list(run)
            if is_table:
                for table in run:
                    drafts += _table_drafts(table, cells.get(table.element_id, []), config)
            elif any(e.element_type in _TEXT_TYPES and e.text for e in run):
                drafts += _text_drafts(run, config)
        if opening is not None:
            if drafts:
                drafts[0].element_ids.insert(0, opening.element_id)
            elif section_id != PREAMBLE:  # a heading alone is still findable
                drafts.append(
                    _Draft(
                        "TEXT",
                        "",
                        [opening.element_id],
                        opening.sequence_no,
                        list(opening.section_path),
                    )
                )
        for index, draft in enumerate(drafts, 1):
            headings = [name for name in draft.path if name != title]
            heading = f"{title} — versión {first.document_version}"
            if headings:
                heading += "\n" + " > ".join(headings)
            identity = "\x00".join(
                (
                    first.source_sha256,
                    first.document_id,
                    first.document_version,
                    section_id,
                    heading,
                    draft.body,
                )
            )
            digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:12]
            units.append(
                Unit(
                    retrieval_unit_id=(
                        f"{first.document_id}/{first.document_version}/{section_id}/"
                        f"U{index}-{digest}"
                    ),
                    document_id=first.document_id,
                    document_version=first.document_version,
                    source_sha256=first.source_sha256,
                    application_id=first.application_id,
                    document_scope=first.document_scope,
                    trust_level=first.trust_level,
                    verification_status=first.verification_status,
                    ingestion_status=first.ingestion_status,
                    section_id=section_id,
                    section_path=draft.path,
                    unit_kind=draft.kind,
                    element_ids=draft.element_ids,
                    chunk_index=index,
                    position=draft.position,
                    heading=heading,
                    body=draft.body,
                    structure=draft.structure,
                )
            )
    return sorted(units, key=lambda u: (u.position, u.chunk_index))
