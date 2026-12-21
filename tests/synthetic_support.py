"""Shared builders and test doubles for the tests that use the SYNTHETIC regulatory corpus.

Everything here is read-only and needs no database, network or API key.
``SyntheticRegisterRetriever`` is a *test double* of the PostgreSQL retriever: it applies the
registry's eligibility in Python and matches every query term (AND) against a crude stem (accents
removed, a plural ``s`` dropped) after removing a few Spanish stop words, so it does NOT reproduce
PostgreSQL's ``spanish`` dictionary or its ranking. What it proves is the behaviour of the graph,
the gate and the citation checks over the canonical synthetic corpus, not the behaviour of the SQL
retrieval (which needs a real database).
"""

import re
import unicodedata
from datetime import date
from pathlib import Path

from financial_ai_copilot.evidence import CITATION_FORM_REGISTRY_SUMMARY_EXCERPT
from financial_ai_copilot.regulatory_registry import (
    PROVISION_REGISTER_PATH,
    SOURCE_REGISTER_PATH,
    ProvisionChunk,
    RegisterSnapshot,
    load_registers,
)
from financial_ai_copilot.regulatory_retrieval import (
    RESULT_LIMIT,
    RetrievalOutcome,
    RetrievedProvision,
    precheck_provision_id,
    precheck_query,
)

SNAPSHOT = load_registers()
CHUNKS = {c.provision_id: c for c in SNAPSHOT.chunks}
SOURCES = {s.source_id: s for s in SNAPSHOT.sources}

# Provision ids by role in the synthetic scenarios.
FOUNDATION = "PRV-SYN-E01"  # unrestricted foundation, no reservation
CONDITIONAL = "PRV-SYN-E02"  # ACCEPTED_CONDITIONAL reservation (grounds, with its condition)
UNRESTRICTED_AUTHORISED = (
    "PRV-SYN-E01",
    "PRV-SYN-E02",
    "PRV-SYN-E03",
    "PRV-SYN-E04",
    "PRV-SYN-E05",
    "PRV-SYN-E06",
    "PRV-SYN-E07",
    "PRV-SYN-TYP-01",
    "PRV-SYN-TYP-02",
)
HUMAN_REVIEW = "PRV-SYN-HR1"
PENDING_RESERVATION = "PRV-SYN-PD1"
CONTEXT_ONLY = "PRV-SYN-CX1"
NOT_APPLICABLE = "PRV-SYN-NA1"
TEMPORAL_TARGET = "PRV-SYN-TMP-01"
EXCLUDED_BY_REGISTRY = (
    "PRV-SYN-X01",
    "PRV-SYN-X02",
    "PRV-SYN-X03",
    "PRV-SYN-X04",
    "PRV-SYN-X05",
    "PRV-SYN-X06",
    "PRV-SYN-X07",
    "PRV-SYN-TMP-02",
    "PRV-SYN-TMP-03",
)
INVENTED = ("SRC-SYN-ALPHA", "PRV-SYN-N99")
# Names of real regulators, and the *structure* of a regulation number (three to five digits, a
# dash and a four-digit year), that must never appear in the public corpus, code or tests (this
# module and ``test_public_package_isolation`` are the only places allowed to hold the deny-list
# itself). No individual real number is listed here.
REAL_WORLD = re.compile(
    r"\b(?:SBS|SMV|BCRP|Perú|Peru|El Peruano|COOPAC)\b|\bLey\s+\d|\b\d{3,5}-\d{4}\b",
    re.IGNORECASE,
)
TEMPORAL = "TEMPORAL_VALIDITY"


def retrieved(
    provision_id: str, /, *, snapshot: RegisterSnapshot = SNAPSHOT, **changes
) -> RetrievedProvision:
    chunks = {c.provision_id: c for c in snapshot.chunks}
    sources = {s.source_id: s for s in snapshot.sources}
    chunk = chunks[provision_id]
    source = sources[chunk.source_id]
    row = chunk.row
    data = {
        "chunk_id": chunk.chunk_id,
        "provision_id": chunk.provision_id,
        "source_id": chunk.source_id,
        "provision_ref": row["provision_ref"],
        "content": chunk.content,
        "content_type": chunk.content_type,
        "is_registry_summary": True,
        "is_verified_literal": False,
        **{
            k: row[k]
            for k in (
                "regulatory_role",
                "subject_scope",
                "text_verification",
                "status_at_cutoff",
                "mvp_applicability",
                "effective_from",
                "effective_to",
                "effective_date_basis",
                "evidence_location",
            )
        },
        "effective_from_date": chunk.effective_from_date,
        "effective_to_date": chunk.effective_to_date,
        "evidence_url": chunk.evidence_url,
        "used_as_grounding": chunk.used_as_grounding,
        "grounding_eligible": chunk.grounding_eligible,
        "reference_date": chunk.reference_date,
        "source_short_name": source.row["short_name"],
        "source_official_title": source.row["official_title"],
        "source_issuer": source.row["issuer"],
        "source_verification_status": source.row["verification_status"],
        "source_used_as_grounding": source.used_as_grounding,
        "source_controls_passed": source.source_controls_passed,
        "source_url_primary": source.url_primary,
        "rank": 0.5,
    }
    return RetrievedProvision(**{**data, **changes})


def outcome(*results: RetrievedProvision, excluded: int = 0) -> RetrievalOutcome:
    return RetrievalOutcome(query_status="OK", results=results, excluded_match_count=excluded)


def cite(result: RetrievedProvision, **changes) -> dict:
    return {
        "source_id": result.source_id,
        "provision_id": result.provision_id,
        "fragment": result.content,
        "form": CITATION_FORM_REGISTRY_SUMMARY_EXCERPT,
        **changes,
    }


_STOP_WORDS = frozenset(
    [
        "el",
        "la",
        "los",
        "las",
        "un",
        "una",
        "unos",
        "unas",
        "de",
        "del",
        "al",
        "en",
        "y",
        "o",
        "a",
        "con",
        "por",
        "para",
        "que",
        "qué",
        "eso",
        "esto",
        "esa",
        "este",
        "esta",
        "es",
        "son",
        "se",
        "su",
        "sus",
        "lo",
        "como",
    ]
)


def _stem(word: str) -> str:
    plain = "".join(
        c for c in unicodedata.normalize("NFD", word.lower()) if unicodedata.category(c) != "Mn"
    )
    return plain[:-1] if len(plain) > 4 and plain.endswith("s") else plain


def _stems(text: str) -> set[str]:
    return {_stem(w) for w in re.findall(r"\w+", text) if w.lower() not in _STOP_WORDS}


def _terms(query: str) -> list[str]:
    return sorted(_stems(query))


class SyntheticRegisterRetriever:
    """In-memory test double of ``PostgresRegulatoryRetriever`` over a register snapshot."""

    def __init__(self, snapshot: RegisterSnapshot = SNAPSHOT) -> None:
        self._snapshot = snapshot
        self.searches: list[str] = []
        self.lookups: list[str] = []

    def _result(self, chunk: ProvisionChunk, rank: float | None) -> RetrievedProvision:
        return retrieved(chunk.provision_id, snapshot=self._snapshot, rank=rank)

    def search(self, query: str) -> RetrievalOutcome:
        self.searches.append(query)
        status = precheck_query(query)
        if status is not None:
            return RetrievalOutcome(query_status=status)
        terms = _terms(query)
        if not terms:
            return RetrievalOutcome(query_status="NO_SEARCH_TERMS")
        matches = []
        for chunk in self._snapshot.chunks:
            words = f"{chunk.row['provision_ref']} {chunk.content}"
            if set(terms) <= _stems(words):
                matches.append((len(terms), chunk))
        eligible = sorted(
            (m for m in matches if m[1].grounding_eligible),
            key=lambda m: (-m[0], m[1].provision_id),
        )
        return RetrievalOutcome(
            query_status="OK",
            results=tuple(self._result(c, float(n)) for n, c in eligible[:RESULT_LIMIT]),
            excluded_match_count=sum(1 for m in matches if not m[1].grounding_eligible),
        )

    def get_by_provision_id(self, provision_id: str) -> RetrievalOutcome:
        self.lookups.append(provision_id)
        if precheck_provision_id(provision_id) is not None:
            return RetrievalOutcome(query_status="QUERY_INVALID")
        chunk = next((c for c in self._snapshot.chunks if c.provision_id == provision_id), None)
        if chunk is None:
            return RetrievalOutcome(query_status="OK")
        if chunk.grounding_eligible:
            return RetrievalOutcome(query_status="OK", results=(self._result(chunk, None),))
        return RetrievalOutcome(query_status="OK", excluded_match_count=1)


def variant_registers(tmp_path: Path, *, provision_edits: dict[str, dict[str, str]]):
    """Write a copy of the canonical registers with edited provision fields; return its paths.

    Used to build scenarios (for example, a closed interval of application) without touching the
    canonical corpus."""
    import csv

    source_copy = tmp_path / "SOURCE_REGISTER.csv"
    source_copy.write_bytes(SOURCE_REGISTER_PATH.read_bytes())
    with PROVISION_REGISTER_PATH.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []
        rows = list(reader)
    for row in rows:
        row.update(provision_edits.get(row["provision_id"], {}))
    provision_copy = tmp_path / "PROVISION_REGISTER.csv"
    with provision_copy.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=columns, quoting=csv.QUOTE_ALL, lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)
    return source_copy, provision_copy


def snapshot_at(reference_date: date) -> RegisterSnapshot:
    return load_registers(reference_date=reference_date)
