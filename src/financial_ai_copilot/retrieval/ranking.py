"""Pure ranking rules: section depth and Reciprocal Rank Fusion.

The depth rule is the one of the frozen benchmark (``scoring_rules.ranked_sections``), applied
the same way to every strategy; a test keeps both equal.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from financial_ai_copilot.retrieval.chunking import PREAMBLE
from financial_ai_copilot.retrieval.config import MAX_CANDIDATES, SECTIONS


@dataclass(frozen=True)
class Candidate:
    """An authorized retrieval unit."""

    retrieval_unit_id: str
    document_id: str
    document_version: str
    section_id: str
    position: int
    unit_kind: str
    content: str
    content_sha256: str
    source_sha256: str
    application_id: str | None
    document_scope: str
    trust_level: str
    verification_status: str
    ingestion_status: str
    element_ids: tuple[str, ...]
    effective_from: date | None = None  # only policies have a validity interval
    effective_to: date | None = None
    validity_status: str = "NOT_APPLICABLE"  # temporal.ValidityStatus at the reference date

    @property
    def section_key(self) -> str:
        return f"{self.document_id}/{self.document_version}/{self.section_id}"

    @property
    def canonical_section(self) -> str | None:
        """None for the preamble, which is not a section of the benchmark."""
        return None if self.section_id == PREAMBLE else self.section_key


@dataclass(frozen=True)
class Scored:
    unit: Candidate
    score: float
    detail: dict[str, Any] = field(default_factory=dict)  # why it got the score


def order_key(item: Scored) -> tuple[float, str, str, int, str]:
    """Score, then document, version and position: the tie-break of the benchmark."""
    unit = item.unit
    return (
        -item.score,
        unit.document_id,
        unit.document_version,
        unit.position,
        unit.retrieval_unit_id,
    )


def top_sections(
    ranked: Sequence[Scored], k: int = SECTIONS, max_candidates: int = MAX_CANDIDATES
) -> tuple[list[tuple[str, Scored]], int]:
    """First ``k`` distinct canonical sections, each with its best unit, and the candidates read
    to find them."""
    found: dict[str, Scored] = {}
    examined = 0
    for item in ranked[:max_candidates]:
        examined += 1
        if section := item.unit.canonical_section:
            found.setdefault(section, item)
        if len(found) >= k:
            break
    return list(found.items())[:k], examined


def section_ranks(ranked: Sequence[Scored]) -> dict[str, tuple[int, Scored]]:
    """Rank of each distinct section of a list: many chunks of one section count once."""
    ranks: dict[str, tuple[int, Scored]] = {}
    for item in ranked:
        ranks.setdefault(item.unit.section_key, (len(ranks) + 1, item))
    return ranks


@dataclass(frozen=True)
class Fused:
    section: str
    score: float
    lexical_rank: int | None
    vector_rank: int | None
    lexical_score: float | None
    vector_score: float | None
    representative: Candidate
    units: tuple[Candidate, ...]  # every unit of the section that either list returned

    def as_scored(self) -> Scored:
        return Scored(
            self.representative,
            self.score,
            {
                "rrf_score": self.score,
                "lexical_rank": self.lexical_rank,
                "vector_rank": self.vector_rank,
                "lexical_score": self.lexical_score,
                "vector_score": self.vector_score,
                "section_unit_ids": [u.retrieval_unit_id for u in self.units],
            },
        )


def reciprocal_rank_fusion(
    lexical: Sequence[Scored], vector: Sequence[Scored], *, k: int
) -> list[Fused]:
    """RRF over the section ranks of both lists. The representative unit of a section is the one
    of the list that ranked the section best (lexical on a tie)."""
    lex, vec = section_ranks(lexical), section_ranks(vector)
    fused = []
    for section in dict.fromkeys([*lex, *vec]):
        found = [
            (ranks[section], order) for order, ranks in enumerate((lex, vec)) if section in ranks
        ]
        representative = min(found, key=lambda f: (f[0][0], f[1]))[0][1].unit
        units = {
            item.unit.retrieval_unit_id: item.unit
            for items in (lexical, vector)
            for item in items
            if item.unit.section_key == section
        }
        fused.append(
            Fused(
                section=section,
                score=sum(1.0 / (k + rank) for (rank, _), _ in found),
                lexical_rank=lex[section][0] if section in lex else None,
                vector_rank=vec[section][0] if section in vec else None,
                lexical_score=lex[section][1].score if section in lex else None,
                vector_score=vec[section][1].score if section in vec else None,
                representative=representative,
                units=tuple(units.values()),
            )
        )
    return sorted(fused, key=lambda f: order_key(Scored(f.representative, f.score)))
