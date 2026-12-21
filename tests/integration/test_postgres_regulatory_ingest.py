"""``ingest_regulatory`` and the regulatory part of ``schema.sql`` on a real, ISOLATED PostgreSQL.

SYNTHETIC corpus only. Case ids (I1..) appear in the test names. Each test starts from an
empty ``documents``/``chunks`` (never touching ``applications``) and leaves the canonical corpus
loaded. Rollback cases distinguish two paths: the contract of the registers rejects a bad register
before any SQL runs (I5a), and a row that passes the contract but violates a table constraint is
rolled back by PostgreSQL itself (I5b/I6/I7).
"""

import dataclasses
import hashlib
import inspect
import re

import psycopg
import pytest
from psycopg.conninfo import conninfo_to_dict, make_conninfo
from psycopg.types.json import Jsonb

import pg_regulatory_support as support
from financial_ai_copilot import ingest_regulatory as ing
from financial_ai_copilot import regulatory_retrieval as retrieval
from financial_ai_copilot.db_setup import apply_schema
from financial_ai_copilot.regulatory_registry import NOT_IN_CURRENT_REGISTER, RegisterContractError
from financial_ai_copilot.regulatory_retrieval import PostgresRegulatoryRetriever
from pg_isolation import clear_working_settings, verify_isolated_server

CONNINFO = support.database_url()
if CONNINFO is None:
    pytest.skip(
        "TEST_DATABASE_URL not set: these tests need the isolated test database",
        allow_module_level=True,
    )

SNAPSHOT = support.canonical_snapshot()
ELIGIBLE = {c.provision_id for c in SNAPSHOT.chunks if c.grounding_eligible}
TARGET = "PRV-SYN-TMP-01"
EMPTY_SCHEMA = "fac_g135_ingest_empty"


@pytest.fixture(scope="module", autouse=True)
def database():
    verify_isolated_server(CONNINFO)
    with psycopg.connect(CONNINFO) as conn:
        apply_schema(conn)
    yield
    support.reset_to(CONNINFO, SNAPSHOT)


@pytest.fixture(autouse=True)
def empty_regulatory_tables():
    support.wipe_regulatory(CONNINFO)
    yield
    support.wipe_regulatory(CONNINFO)


def applications_count() -> int:
    with psycopg.connect(CONNINFO) as conn:
        return conn.execute("SELECT count(*) FROM applications").fetchone()[0]


def chunk_row(provision_id: str) -> dict:
    with psycopg.connect(CONNINFO) as conn:
        cur = conn.execute(
            "SELECT content, content_sha256, grounding_eligible, exclusion_reasons, updated_at, "
            "effective_from_date FROM chunks WHERE provision_id = %s",
            (provision_id,),
        )
        names = [d.name for d in cur.description]
        row = cur.fetchone()
    return dict(zip(names, row, strict=True)) if row else {}


# --- loading ----------------------------------------------------------------------------------


def test_i1_the_first_load_inserts_the_whole_synthetic_corpus():
    before = applications_count()

    result = support.ingest_snapshot(CONNINFO, SNAPSHOT)

    assert result["documents"] == {"inserted": 5, "updated": 0, "unchanged": 0}
    assert result["chunks"] == {"inserted": 23, "updated": 0, "unchanged": 0}
    assert (result["stale_chunks_marked"], result["stale_documents_marked"]) == (0, 0)
    assert result["stored_eligible"] == 14
    assert support.counts(CONNINFO) == {"documents": 5, "chunks": 23, "eligible": 14}
    assert support.eligible_ids(CONNINFO) == ELIGIBLE
    assert applications_count() == before  # the regulatory ingest never touches applications
    with psycopg.connect(CONNINFO) as conn:
        stored = dict(conn.execute("SELECT provision_id, exclusion_reasons FROM chunks"))
    for chunk in SNAPSHOT.chunks:
        assert stored[chunk.provision_id] == list(chunk.exclusion_reasons), chunk.provision_id


def test_i2_a_second_identical_load_changes_nothing():
    support.ingest_snapshot(CONNINFO, SNAPSHOT)
    versions = support.row_versions(CONNINFO)
    fingerprint = support.table_fingerprint(CONNINFO)

    result = support.ingest_snapshot(CONNINFO, SNAPSHOT)

    assert result["documents"] == {"inserted": 0, "updated": 0, "unchanged": 5}
    assert result["chunks"] == {"inserted": 0, "updated": 0, "unchanged": 23}
    assert (result["stale_chunks_marked"], result["stale_documents_marked"]) == (0, 0)
    assert support.row_versions(CONNINFO) == versions  # not even a new tuple version
    assert support.table_fingerprint(CONNINFO) == fingerprint


def test_i3_a_changed_provision_is_updated_in_place_and_nothing_else_is():
    support.ingest_snapshot(CONNINFO, SNAPSHOT)
    versions = support.row_versions(CONNINFO)
    old = chunk_row("PRV-SYN-E01")
    new_text = "Texto sintético revisado de la disposición uno: umbral ficticio nuevo [SINTÉTICO]"
    template = next(c for c in SNAPSHOT.chunks if c.provision_id == "PRV-SYN-E01")
    revised = dataclasses.replace(
        template,
        content=new_text,
        row={**template.row, "normative_content": new_text},
        content_sha256=hashlib.sha256(new_text.encode()).hexdigest(),
    )
    edited = dataclasses.replace(
        SNAPSHOT, chunks=tuple(revised if c is template else c for c in SNAPSHOT.chunks)
    )

    result = support.ingest_snapshot(CONNINFO, edited)

    assert result["chunks"] == {"inserted": 0, "updated": 1, "unchanged": 22}
    assert support.counts(CONNINFO)["chunks"] == 23  # updated, not duplicated
    new = chunk_row("PRV-SYN-E01")
    assert new["content"] == new_text and new["content_sha256"] != old["content_sha256"]
    assert new["updated_at"] > old["updated_at"]
    changed = {
        pid for pid, version in support.row_versions(CONNINFO).items() if version != versions[pid]
    }
    assert changed == {"PRV-SYN-E01"}
    retriever = PostgresRegulatoryRetriever(CONNINFO)
    assert [r.provision_id for r in retriever.search("umbral ficticio nuevo").results] == [
        "PRV-SYN-E01"
    ]
    assert retriever.search("flujo mensual disponible").results == ()  # the old wording is gone


def test_i3_any_edit_of_the_register_file_restamps_every_row_by_design(tmp_path):
    # ``content_sha256`` hashes the whole row *and* the register's own SHA-256 (see
    # ``regulatory_registry._build_chunk``): a different register file updates every row.
    support.ingest_snapshot(CONNINFO, SNAPSHOT)
    edited = support.variant_snapshot(
        tmp_path, {"PRV-SYN-E01": {"normative_content": "Contenido revisado [SINTÉTICO]"}}
    )

    result = support.ingest_snapshot(CONNINFO, edited)

    assert result["chunks"] == {"inserted": 0, "updated": 23, "unchanged": 0}
    assert support.counts(CONNINFO)["chunks"] == 23
    assert chunk_row("PRV-SYN-E01")["content"] == "Contenido revisado [SINTÉTICO]"
    assert chunk_row("PRV-SYN-E02")["content"] == SNAPSHOT.chunks[1].content


def test_i4_a_change_of_eligibility_is_stored_and_reverted(tmp_path):
    support.ingest_snapshot(CONNINFO, SNAPSHOT)
    retriever = PostgresRegulatoryRetriever(CONNINFO)
    assert retriever.get_by_provision_id(TARGET).results
    future = support.variant_snapshot(tmp_path, {TARGET: {"effective_from": "2026-12-19"}})

    to_future = support.ingest_snapshot(CONNINFO, future)

    assert to_future["stored_eligible"] == 13
    assert chunk_row(TARGET)["exclusion_reasons"] == ["NOT_YET_EFFECTIVE"]
    outcome = retriever.get_by_provision_id(TARGET)
    assert (outcome.results, outcome.excluded_match_count) == ((), 1)

    back = support.ingest_snapshot(CONNINFO, SNAPSHOT)

    assert back["stored_eligible"] == 14
    assert retriever.get_by_provision_id(TARGET).results


# --- rollback ---------------------------------------------------------------------------------


def test_i5a_a_register_that_breaks_the_contract_is_rejected_before_any_sql(tmp_path):
    support.ingest_snapshot(CONNINFO, SNAPSHOT)
    before = support.table_fingerprint(CONNINFO)

    with pytest.raises(RegisterContractError):
        support.variant_snapshot(tmp_path, {"PRV-SYN-E01": {"provision_id": "PRV-OTHER-9"}})
    with pytest.raises(RegisterContractError):
        support.variant_snapshot(tmp_path, {"PRV-SYN-E02": {"source_id": "SRC-SYN-NOPE"}})

    assert support.table_fingerprint(CONNINFO) == before  # nothing reached the database


@pytest.mark.parametrize(
    ("overrides", "error", "constraint"),
    [
        ({"content_sha256": "zz"}, psycopg.errors.CheckViolation, "chunks_content_sha256_format"),
        (
            {"source_id": "SRC-SYN-NOPE"},
            psycopg.errors.ForeignKeyViolation,
            "chunks_source_id_fkey",
        ),
    ],
    ids=["bad-hash", "unknown-source"],
)
def test_i5b_a_failure_after_some_rows_were_written_leaves_the_previous_state_intact(
    tmp_path, overrides, error, constraint
):
    support.ingest_snapshot(CONNINFO, SNAPSHOT)
    before = support.table_fingerprint(CONNINFO)
    versions = support.row_versions(CONNINFO)
    revised = support.variant_snapshot(
        tmp_path,
        {"PRV-SYN-E01": {"normative_content": "Contenido sintético intermedio [SINTÉTICO]"}},
    )
    broken_last = dataclasses.replace(revised.chunks[-1], **overrides)
    doomed = dataclasses.replace(revised, chunks=(*revised.chunks[:-1], broken_last))

    with pytest.raises(error) as raised:
        support.ingest_snapshot(CONNINFO, doomed)

    assert raised.value.diag.constraint_name == constraint
    assert chunk_row("PRV-SYN-E01")["content"] == SNAPSHOT.chunks[0].content  # E01 NOT updated
    assert support.table_fingerprint(CONNINFO) == before
    assert support.row_versions(CONNINFO) == versions


def test_i6_the_first_ingest_rolls_back_even_the_schema_it_creates():
    options = f"-c search_path={EMPTY_SCHEMA}"
    isolated = make_conninfo(CONNINFO, options=options)
    with psycopg.connect(CONNINFO) as conn:
        conn.execute(f"DROP SCHEMA IF EXISTS {EMPTY_SCHEMA} CASCADE")
        conn.execute(f"CREATE SCHEMA {EMPTY_SCHEMA}")
    broken_last = dataclasses.replace(SNAPSHOT.chunks[-1], content_sha256="zz")
    doomed = dataclasses.replace(SNAPSHOT, chunks=(*SNAPSHOT.chunks[:-1], broken_last))
    try:
        with pytest.raises(psycopg.errors.CheckViolation):
            support.ingest_snapshot(isolated, doomed)
        with psycopg.connect(CONNINFO) as conn:
            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT table_name FROM information_schema.tables WHERE table_schema = %s",
                    (EMPTY_SCHEMA,),
                )
            }
        assert tables == set()  # CREATE TABLE ran inside the same transaction and was undone

        support.ingest_snapshot(isolated, SNAPSHOT)  # the same schema then loads normally
        with psycopg.connect(isolated) as conn:
            assert conn.execute("SELECT count(*) FROM chunks").fetchone()[0] == 23
    finally:
        with psycopg.connect(CONNINFO) as conn:
            conn.execute(f"DROP SCHEMA IF EXISTS {EMPTY_SCHEMA} CASCADE")


def test_i7_an_eligibility_mismatch_detected_after_writing_rolls_everything_back():
    flip = (
        "CREATE FUNCTION fac_g135_flip() RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN "
        "IF NEW.provision_id = 'PRV-SYN-E01' THEN NEW.grounding_eligible := false; "
        "NEW.exclusion_reasons := ARRAY['PROVISION_NOT_GROUNDING']::text[]; END IF; "
        "RETURN NEW; END $$"
    )
    with psycopg.connect(CONNINFO) as conn:
        conn.execute(flip)
        conn.execute(
            "CREATE TRIGGER fac_g135_flip_trg BEFORE INSERT OR UPDATE ON chunks "
            "FOR EACH ROW EXECUTE FUNCTION fac_g135_flip()"
        )
    try:
        with pytest.raises(RuntimeError, match="rolled back"):
            support.ingest_snapshot(CONNINFO, SNAPSHOT)
        assert support.counts(CONNINFO) == {"documents": 0, "chunks": 0, "eligible": 0}
    finally:
        with psycopg.connect(CONNINFO) as conn:
            conn.execute("DROP TRIGGER IF EXISTS fac_g135_flip_trg ON chunks")
            conn.execute("DROP FUNCTION IF EXISTS fac_g135_flip()")


# --- no destructive operations ------------------------------------------------------------------


def test_i8_rows_missing_from_the_registers_are_kept_and_marked_never_deleted():
    support.ingest_snapshot(CONNINFO, SNAPSHOT)
    dropped = {"PRV-SYN-TMP-03", "PRV-SYN-X01", "PRV-SYN-E07"}
    smaller = dataclasses.replace(
        support.without_provisions(SNAPSHOT, *dropped),
        sources=tuple(s for s in SNAPSHOT.sources if s.source_id != "SRC-SYN-REPEALED"),
    )

    result = support.ingest_snapshot(CONNINFO, smaller)

    assert (result["stale_chunks_marked"], result["stale_documents_marked"]) == (3, 1)
    assert support.counts(CONNINFO)["chunks"] == 23 and support.counts(CONNINFO)["documents"] == 5
    for provision_id in dropped:
        row = chunk_row(provision_id)
        assert row["grounding_eligible"] is False
        assert row["exclusion_reasons"] == [NOT_IN_CURRENT_REGISTER]
    assert (
        support.eligible_ids(CONNINFO) == ELIGIBLE - {"PRV-SYN-E07"}
        and result["stored_eligible"] == 13
    )
    retriever = PostgresRegulatoryRetriever(CONNINFO)
    outcome = retriever.get_by_provision_id("PRV-SYN-E07")
    assert (outcome.results, outcome.excluded_match_count) == ((), 1)
    with psycopg.connect(CONNINFO) as conn:
        passing = conn.execute(
            "SELECT source_controls_passed FROM documents WHERE source_id = 'SRC-SYN-REPEALED'"
        ).fetchone()[0]
    assert passing is False

    again = support.ingest_snapshot(CONNINFO, smaller)  # idempotent: nothing left to mark
    assert (again["stale_chunks_marked"], again["stale_documents_marked"]) == (0, 0)


def test_i8_the_ingest_and_retrieval_code_contain_no_destructive_sql():
    write_verbs = re.compile(r"\b(DELETE|TRUNCATE|DROP|ALTER)\b", re.IGNORECASE)
    assert not write_verbs.search(inspect.getsource(ing))
    reads = (
        retrieval.COUNT_TERMS_SQL,
        retrieval.SEARCH_SQL,
        retrieval.EXCLUDED_MATCHES_SQL,
        retrieval.PROVISION_BY_ID_SQL,
        retrieval.EXCLUDED_BY_ID_SQL,
    )
    forbidden = re.compile(r"\b(INSERT|UPDATE|DELETE|TRUNCATE|DROP|ALTER|CREATE)\b", re.IGNORECASE)
    assert not any(forbidden.search(sql) for sql in reads)


# --- schema -----------------------------------------------------------------------------------


def _chunk_params(provision_id: str = "PRV-SYN-T01") -> dict:
    """A valid row (a copy of E01 under another identifier) for the constraint tests."""
    template = next(c for c in SNAPSHOT.chunks if c.provision_id == "PRV-SYN-E01")
    params = ing._chunk_params(template, SNAPSHOT.provision_register_sha256)
    params["provision_id"] = provision_id
    params["chunk_id"] = f"CHK-{provision_id}"
    params["register_row"] = Jsonb({**template.row, "provision_id": provision_id})
    return params


def _document_params(source_id: str = "SRC-SYN-T01") -> dict:
    template = next(s for s in SNAPSHOT.sources if s.source_id == "SRC-SYN-ALPHA")
    params = ing._document_params(template, SNAPSHOT.source_register_sha256)
    params["source_id"] = source_id
    params["register_row"] = Jsonb({**template.row, "source_id": source_id})
    return params


def test_i9_the_valid_template_row_is_accepted_so_each_violation_is_caused_by_its_edit():
    support.ingest_snapshot(CONNINFO, SNAPSHOT)
    with psycopg.connect(CONNINFO) as conn, conn.transaction(force_rollback=True):
        conn.execute(ing.UPSERT_CHUNK_SQL, _chunk_params())
        conn.execute(ing.UPSERT_DOCUMENT_SQL, _document_params())
    assert support.counts(CONNINFO)["chunks"] == 23  # rolled back


@pytest.mark.parametrize(
    ("overrides", "error", "constraint"),
    [
        (
            {"provision_id": "PRV-syn-t01", "chunk_id": "CHK-PRV-syn-t01"},
            "check",
            "chunks_provision_id_format",
        ),
        ({"chunk_id": "CHK-OTHER"}, "check", "chunks_chunk_id_derived"),
        (
            {"grounding_eligible": True, "exclusion_reasons": ["NO_LONGER_EFFECTIVE"]},
            "check",
            "chunks_eligible_iff_no_exclusion_reason",
        ),
        ({"status_at_cutoff": "SCHEDULED"}, "check", "chunks_eligible_requires_validity"),
        ({"content_type": "other"}, "check", "chunks_content_type_known"),
        (
            {"grounding_eligible": False, "exclusion_reasons": ["MADE_UP_REASON"]},
            "check",
            "chunks_exclusion_reasons_known",
        ),
        ({"content": "   "}, "check", "chunks_content_not_blank"),
        ({"content_sha256": "zz"}, "check", "chunks_content_sha256_format"),
        ({"evidence_url": "http://example.invalid/x"}, "check", "chunks_evidence_url_https"),
        ({"source_id": "SRC-SYN-NOPE"}, "fk", "chunks_source_id_fkey"),
    ],
    ids=[
        "provision-id-format",
        "chunk-id-not-derived",
        "eligible-with-reasons",
        "eligible-but-scheduled",
        "unknown-content-type",
        "unknown-exclusion-reason",
        "blank-content",
        "bad-hash",
        "http-evidence-url",
        "unknown-source",
    ],
)
def test_i9_the_schema_rejects_invalid_chunk_rows(overrides, error, constraint):
    support.ingest_snapshot(CONNINFO, SNAPSHOT)
    expected = (
        psycopg.errors.CheckViolation if error == "check" else psycopg.errors.ForeignKeyViolation
    )

    with pytest.raises(expected) as raised, psycopg.connect(CONNINFO) as conn:
        base = _chunk_params(overrides.get("provision_id", "PRV-SYN-T01"))
        conn.execute(ing.UPSERT_CHUNK_SQL, {**base, **overrides})

    assert raised.value.diag.constraint_name == constraint
    assert support.counts(CONNINFO)["chunks"] == 23


@pytest.mark.parametrize(
    ("overrides", "constraint"),
    [
        (
            # also unflagged as passing, so that only the vocabulary constraint is violated
            {"verification_status": "MADE_UP", "source_controls_passed": False},
            "documents_verification_status_known",
        ),
        (
            {"source_controls_passed": True, "used_as_grounding": False},
            "documents_controls_require_grounding_and_verification",
        ),
        ({"url_primary": "http://example.invalid/x"}, "documents_url_primary_https"),
        ({"source_id": "SRC-syn-t01"}, "documents_source_id_format"),
    ],
)
def test_i9_the_schema_rejects_invalid_document_rows(overrides, constraint):
    support.ingest_snapshot(CONNINFO, SNAPSHOT)

    base = _document_params(overrides.get("source_id", "SRC-SYN-T01"))
    with pytest.raises(psycopg.errors.CheckViolation) as raised, psycopg.connect(CONNINFO) as conn:
        conn.execute(ing.UPSERT_DOCUMENT_SQL, {**base, **overrides})

    assert raised.value.diag.constraint_name == constraint
    assert support.counts(CONNINFO)["documents"] == 5


def test_i10_the_regulatory_schema_objects_exist_and_are_idempotent():
    from financial_ai_copilot.db_setup import apply_schema

    support.ingest_snapshot(CONNINFO, SNAPSHOT)
    with psycopg.connect(CONNINFO) as conn:
        apply_schema(conn)
        apply_schema(conn)
        index = conn.execute(
            "SELECT indexdef FROM pg_indexes WHERE indexname = 'chunks_search_vector_idx'"
        ).fetchone()[0]
        generated = conn.execute(
            "SELECT is_generated FROM information_schema.columns "
            "WHERE table_name = 'chunks' AND column_name = 'search_vector'"
        ).fetchone()[0]
        spanish = conn.execute(
            "SELECT count(*) FROM pg_ts_config WHERE cfgname = 'spanish'"
        ).fetchone()
    assert "USING gin" in index and "search_vector" in index
    assert generated == "ALWAYS"
    assert spanish[0] == 1
    assert support.counts(CONNINFO) == {"documents": 5, "chunks": 23, "eligible": 14}


# --- the command ------------------------------------------------------------------------------


def test_i11_main_loads_twice_reports_synthetic_data_and_reveals_nothing(monkeypatch, capsys):
    clear_working_settings(monkeypatch, CONNINFO)
    password = conninfo_to_dict(CONNINFO)["password"]

    assert ing.main() == 0
    first = capsys.readouterr()
    assert ing.main() == 0
    second = capsys.readouterr()

    assert "23 insertadas" in first.out and "5 insertadas" in first.out
    assert "0 insertadas, 0 actualizadas, 23 sin cambios" in second.out
    assert "0 insertadas, 0 actualizadas, 5 sin cambios" in second.out
    assert "SINTÉTICO" in first.out and "14 habilitadas" in first.out
    for captured in (first, second):
        assert password not in captured.out + captured.err
        assert "postgresql://" not in captured.out + captured.err
    assert support.counts(CONNINFO) == {"documents": 5, "chunks": 23, "eligible": 14}


def test_i11_main_with_a_wrong_password_fails_with_only_the_exception_class(monkeypatch, capsys):
    clear_working_settings(monkeypatch, CONNINFO)
    monkeypatch.setenv("POSTGRES_PASSWORD", "wrong-password-for-g135")

    assert ing.main() == 2

    captured = capsys.readouterr()
    assert "OperationalError" in captured.err
    assert "wrong-password-for-g135" not in captured.out + captured.err
    assert support.counts(CONNINFO)["chunks"] == 0
