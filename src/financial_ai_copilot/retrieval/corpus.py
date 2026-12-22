"""Whether the persisted index is exactly the frozen synthetic corpus of the benchmark.

This concerns the evaluation only. A search of the product may hold any ingested document; a
benchmark figure is only meaningful over these documents, in this state and with these units.

What is expected is derived again from the frozen files (conversion and chunking) and compared
with what is stored. The vectors themselves are not checked: they are identified by the hash of
the text they were computed from.
"""

from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any

import psycopg
from psycopg.rows import dict_row

from financial_ai_copilot.ingestion import catalog as catalogue
from financial_ai_copilot.ingestion.conversion import convert
from financial_ai_copilot.ingestion.model import content_sha256
from financial_ai_copilot.retrieval.chunking import build_units
from financial_ai_copilot.retrieval.config import RetrievalConfig, _digest
from financial_ai_copilot.retrieval.normalize import exact_terms, search_text
from financial_ai_copilot.retrieval.store import SCHEMA, _elements

CORPUS_PREFIX = "evals/v2/corpus/"
_METADATA = (
    "source_path",
    "source_format",
    "document_type",
    "document_scope",
    "application_id",
    "trust_level",
    "origin",
    "verification_status",
    "published_at",
    "effective_from",
    "effective_to",
)
_UNIT_FIELDS = (
    "section_id",
    "section_path",
    "unit_kind",
    "content_sha256",
    "heading_search",
    "body_search",
    "exact_terms",
    "structure",
    "element_ids",
)

Documents = dict[str, dict[str, Any]]  # "document/version" -> what is compared


class CorpusMismatchError(RuntimeError):
    """The index is not the frozen corpus: no figure can be computed over it."""


@dataclass(frozen=True)
class CorpusReport:
    problems: tuple[str, ...]
    documents: int  # stored
    snapshot_sha256: str  # of what is stored

    @property
    def ok(self) -> bool:
        return not self.problems


def _text(value: Any) -> str | None:
    return None if value is None else str(value)


def expected_corpus(config: RetrievalConfig, manifest: dict) -> tuple[Documents, list[str]]:
    """What the index must hold, from the frozen files of the manifest."""
    frozen = {
        PurePosixPath(name).name: digest
        for name, digest in manifest["files"].items()
        if name.startswith("corpus/")
    }
    entries = {
        PurePosixPath(e.source_path).name: e
        for e in catalogue.load_catalog().documents
        if e.source_path.startswith(CORPUS_PREFIX)
    }
    problems = [
        f"{name}: not in the source catalogue" for name in sorted(set(frozen) - set(entries))
    ]
    documents: Documents = {}
    for name in sorted(set(frozen) & set(entries)):
        entry = entries[name]
        if entry.source_sha256 != frozen[name]:
            problems.append(f"{entry.key}: the catalogue has another hash than the manifest")
            continue
        elements = convert(entry, catalogue.read_source(entry)).elements
        digest = content_sha256(elements)
        documents[entry.key] = {
            "source_sha256": frozen[name],
            "ingestion_status": "INGESTED",
            "content_sha256": digest,
            "elements_sha256": digest,
            **{field: _text(getattr(entry, field)) for field in _METADATA},
            "units": {
                unit.retrieval_unit_id: {
                    "section_id": unit.section_id,
                    "section_path": unit.section_path,
                    "unit_kind": unit.unit_kind,
                    "content_sha256": unit.content_sha256,
                    "heading_search": search_text(unit.heading),
                    "body_search": search_text(unit.body),
                    "exact_terms": exact_terms(unit.content),
                    "structure": unit.structure,
                    "element_ids": unit.element_ids,
                }
                for unit in build_units(elements, config.chunking)
            },
        }
    return documents, problems


def stored_corpus(conn: psycopg.Connection, index_id: str) -> Documents:
    documents: Documents = {}
    with conn.cursor(row_factory=dict_row) as cursor:
        rows = cursor.execute(
            f"SELECT document_id, document_version, source_sha256, ingestion_status, "
            f"content_sha256, {', '.join(_METADATA)} FROM {SCHEMA}.documents ORDER BY 1, 2"
        ).fetchall()
        for row in rows:
            key = (row["document_id"], row["document_version"])
            units = cursor.execute(
                f"SELECT u.retrieval_unit_id, {', '.join(f'u.{f}' for f in _UNIT_FIELDS[:-1])}, "
                f"ARRAY(SELECT x.element_id FROM {SCHEMA}.retrieval_unit_elements x "
                "WHERE x.index_id = u.index_id AND x.retrieval_unit_id = u.retrieval_unit_id "
                f"ORDER BY x.ordinal) AS element_ids FROM {SCHEMA}.retrieval_units u "
                "WHERE u.index_id = %s AND u.document_id = %s AND u.document_version = %s",
                (index_id, *key),
            ).fetchall()
            documents["/".join(key)] = {
                "source_sha256": row["source_sha256"],
                "ingestion_status": row["ingestion_status"],
                "content_sha256": row["content_sha256"],
                "elements_sha256": content_sha256(_elements(conn, *key)),
                **{field: _text(row[field]) for field in _METADATA},
                "units": {
                    unit["retrieval_unit_id"]: {f: unit[f] for f in _UNIT_FIELDS} for unit in units
                },
            }
    return documents


def differences(expected: Documents, stored: Documents) -> list[str]:
    problems = [
        f"{key}: expected document is missing" for key in sorted(set(expected) - set(stored))
    ]
    problems += [
        f"{key}: document outside the frozen corpus ({stored[key]['ingestion_status']})"
        for key in sorted(set(stored) - set(expected))
    ]
    for key in sorted(set(expected) & set(stored)):
        problems += [
            f"{key}: {field} differs"
            for field, value in expected[key].items()
            if stored[key][field] != value
        ]
    return problems


def verify_corpus(
    conn: psycopg.Connection, config: RetrievalConfig, manifest: dict, analyst_id: str
) -> CorpusReport:
    """``manifest``: the verified one of the frozen benchmark."""
    expected, problems = expected_corpus(config, manifest)
    stored = stored_corpus(conn, config.chunking.index_id)
    problems += differences(expected, stored)
    assigned = {
        row[0]
        for row in conn.execute(
            "SELECT application_id FROM public.applications WHERE assigned_analyst_id = %s",
            (analyst_id,),
        )
    }
    needed = {d["application_id"] for d in expected.values() if d["application_id"]}
    problems += [
        f"{application}: not assigned to the analyst of the benchmark"
        for application in sorted(needed - assigned)
    ]
    return CorpusReport(tuple(problems), len(stored), _digest(stored))
