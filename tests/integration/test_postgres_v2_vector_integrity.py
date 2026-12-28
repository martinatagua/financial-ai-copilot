"""Vector integrity on a real, ISOLATED PostgreSQL 17 with pgvector (I1 to I15). SYNTHETIC data.

No Cohere call. Every test starts from a fresh ``v2_ingestion``, so each may drop constraints and
tamper with rows. Skipped on the plain postgres image, where there are no vectors.
"""

import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import uuid
from dataclasses import fields, replace
from pathlib import Path

import httpx
import psycopg
import pytest

import pg_regulatory_support as support
from financial_ai_copilot.ingestion import store as ingestion_store
from financial_ai_copilot.retrieval import __main__ as cli
from financial_ai_copilot.retrieval import billing, evaluation, providers, search, store
from financial_ai_copilot.retrieval import vector_integrity as integrity
from financial_ai_copilot.retrieval.config import DIMENSION, ChunkingConfig, ConfigError
from financial_ai_copilot.retrieval.search import Retriever, Strategy
from financial_ai_copilot.retrieval.temporal import TemporalContext, parse_date
from financial_ai_copilot.tools import AnalystContext
from pg_isolation import clear_working_settings, verify_isolated_server
from v2_retrieval_support import (
    Aside,
    CohereDouble,
    RecordingEmbeddings,
    build_and_embed,
    cohere_embeddings,
    cohere_reranker,
    config,
    reset_database,
    terminate_backend,
    two_file_root,
    wait_for_no_advisory_locks,
)

CONNINFO = support.database_url()
if CONNINFO is None:
    pytest.skip(
        "TEST_DATABASE_URL not set: these tests need the isolated test database",
        allow_module_level=True,
    )

CONFIG = config()
INDEX = CONFIG.chunking.index_id
NOW = TemporalContext.current(parse_date("2026-12-18"))
ANA = AnalystContext(analyst_id="ANL-DEMO-001")  # files 0001 to 0003
BRUNO = AnalystContext(analyst_id="ANL-DEMO-002")  # file 0004
SIMULATED = integrity.identity_of("simulated", CONFIG)
QUERY = "ventas netas"
DENSE_STRATEGIES = (Strategy.DENSE, Strategy.HYBRID, Strategy.RERANK)
TABLE = "v2_ingestion.retrieval_embeddings"
ROLLBACK_008 = """
    ALTER TABLE v2_ingestion.retrieval_embeddings
        DROP COLUMN embedding_sha256, DROP COLUMN parameters_sha256;
    DELETE FROM v2_ingestion.schema_migrations WHERE name = '008_embedding_integrity';
"""


def _connect() -> psycopg.Connection:
    return psycopg.connect(CONNINFO, autocommit=True)


def _execute(statement: str, *params) -> int:
    with _connect() as conn:
        return conn.execute(statement, params or None).rowcount


def _all(statement: str, *params) -> list[tuple]:
    with _connect() as conn:
        return conn.execute(statement, params or None).fetchall()


def _one(statement: str, *params):
    return _all(statement, *params)[0][0]


@pytest.fixture(scope="module", autouse=True)
def database():
    verify_isolated_server(CONNINFO)  # before any write, and before any drop
    with _connect() as conn:
        if ingestion_store.pgvector_version(conn) is None:
            available = conn.execute(
                "SELECT 1 FROM pg_available_extensions WHERE name = 'vector'"
            ).fetchone()
            if not available:
                pytest.skip("pgvector is not installed on this server")
    yield
    with _connect() as conn:
        conn.execute("DROP SCHEMA IF EXISTS v2_ingestion CASCADE")


@pytest.fixture(scope="module")
def two_files(tmp_path_factory):
    return two_file_root(tmp_path_factory.mktemp("vector_two_files"))


def _index(root) -> None:
    reset_database(CONNINFO, root)
    build_and_embed(CONNINFO, CONFIG)


@pytest.fixture
def canonical(database):
    _index(None)


@pytest.fixture
def mixed(database, two_files):
    """The canonical corpus and SYN-EXP-0004, of another analyst."""
    _index(two_files)


@pytest.fixture
def command_line(monkeypatch):
    clear_working_settings(monkeypatch, CONNINFO)
    monkeypatch.delenv(providers.ENDPOINT_VARIABLE, raising=False)
    monkeypatch.delenv(cli.ANALYST_VARIABLE, raising=False)


@pytest.fixture
def statements(monkeypatch):
    """The SQL that every cursor of the process runs."""
    run: list[str] = []
    original = psycopg.Cursor.execute

    def execute(self, query, *args, **kwargs):
        run.append(str(query))
        return original(self, query, *args, **kwargs)

    monkeypatch.setattr(psycopg.Cursor, "execute", execute)
    return run


def _ranked(run: list[str]) -> list[str]:
    return [statement for statement in run if "<=>" in statement]


def _retriever(**overrides) -> Retriever:
    values = {
        "embeddings": providers.SimulatedEmbeddings(),
        "reranker": providers.SimulatedReranker(),
        **overrides,
    }
    return Retriever(CONNINFO, CONFIG, **values)


def _search(strategy: Strategy, context: AnalystContext = ANA, query: str = QUERY, **overrides):
    return _retriever(**overrides).search(query, context=context, strategy=strategy, temporal=NOW)


def _results(outcome) -> list[tuple[str, float]]:
    return [(item.unit.retrieval_unit_id, item.score) for item in outcome.ranked]


def _text_of(document_id: str) -> str:
    """The content hash of one unit of a document."""
    return _one(
        "SELECT content_sha256 FROM v2_ingestion.retrieval_units "
        "WHERE index_id = %s AND document_id = %s ORDER BY retrieval_unit_id LIMIT 1",
        INDEX,
        document_id,
    )


def _units_of(content_sha256: str) -> set[str]:
    return {
        row[0]
        for row in _all(
            "SELECT retrieval_unit_id FROM v2_ingestion.retrieval_units WHERE content_sha256 = %s",
            content_sha256,
        )
    }


def _stored(content_sha256: str) -> tuple:
    [row] = _all(
        f"SELECT vector_send(embedding), embedding_sha256, parameters_sha256, run_id::text "
        f"FROM {TABLE} WHERE content_sha256 = %s AND model = %s",
        content_sha256,
        SIMULATED.model,
    )
    return row


def _snapshot() -> list[tuple]:
    return _all(f"SELECT content_sha256, model, vector_send(embedding) FROM {TABLE} ORDER BY 1, 2")


def _drop_check(name: str = "retrieval_embeddings_sealed") -> None:
    _execute(f"ALTER TABLE {TABLE} DROP CONSTRAINT {name}")


def _other_vector(seed: int = 5) -> list[float]:
    values = [0.0] * DIMENSION
    values[seed], values[seed + 1] = 0.6, 0.8
    return values


def _write_coherently(content_sha256: str, vector: list[float]) -> None:
    """What someone who knows the format writes: vector and hash together. The CHECK accepts it."""
    values = list(struct.unpack(f">{DIMENSION}f", struct.pack(f">{DIMENSION}f", *vector)))
    digest = integrity.embedding_sha256(content_sha256, SIMULATED, integrity.vector_bytes(values))
    assert (
        _execute(
            f"UPDATE {TABLE} SET embedding = %s::vector, embedding_sha256 = %s "
            "WHERE content_sha256 = %s AND model = %s",
            store.vector_literal(values),
            digest,
            content_sha256,
            SIMULATED.model,
        )
        == 1
    )


def _tamper(content_sha256: str) -> None:
    """A vector altered behind the back of the hash."""
    _execute(
        f"UPDATE {TABLE} SET embedding = %s::vector WHERE content_sha256 = %s AND model = %s",
        store.vector_literal(_other_vector()),
        content_sha256,
        SIMULATED.model,
    )


def _codes(error: integrity.EmbeddingIntegrityError) -> set[str]:
    return {problem["code"] for problem in error.record["problems"]}


def _refused(strategy: Strategy = Strategy.DENSE, **options) -> integrity.EmbeddingIntegrityError:
    with pytest.raises(integrity.EmbeddingIntegrityError) as failed:
        _search(strategy, **options)
    return failed.value


def _embed(embeddings=None) -> store.EmbedReport:
    with _connect() as conn:
        return store.embed_index(conn, CONFIG, embeddings or providers.SimulatedEmbeddings())


def _last_run(run_type: str) -> tuple:
    [row] = _all(
        "SELECT status, config, outcome FROM v2_ingestion.retrieval_runs "
        "WHERE run_type = %s ORDER BY started_at DESC LIMIT 1",
        run_type,
    )
    return row


# --------------------------------------------------------------------------- I1 to I3


def test_i01_an_intact_index_serves_every_strategy_and_embeds_nothing(canonical):
    for strategy in Strategy:
        outcome = _search(strategy)
        assert outcome.ranked
        assert ("vector_integrity" in outcome.trace["latency_ms"]) == strategy.needs_embeddings

    report = _embed()

    assert (report.created, report.calls) == (0, 0) and report.reused == 50
    with _connect() as conn:
        inspected = integrity.inspect_index(conn, INDEX, SIMULATED)
    assert inspected.require(SIMULATED, strict=True).units == 50


def test_i02_python_and_postgresql_compute_the_same_hash_for_the_50_vectors(canonical):
    rows = _all(
        f"SELECT content_sha256, embedding_sha256, vector_send(embedding), "
        "encode(sha256(convert_to('fac-embedding/1' || E'\\n' || content_sha256 || E'\\n' || "
        "provider || E'\\n' || model || E'\\n' || embedding_space || E'\\n' || input_type || "
        "E'\\n' || dimension::text || E'\\n' || parameters_sha256 || E'\\n', 'UTF8') || "
        f"vector_send(embedding)), 'hex') FROM {TABLE}"
    )

    assert len(rows) == 50
    for content, stored, data, computed_by_postgresql in rows:
        computed = integrity.embedding_sha256(content, SIMULATED, bytes(data))
        assert computed == stored == computed_by_postgresql
    # The stored bytes are the float32 values that the provider gave.
    texts = dict(_all("SELECT content_sha256, content FROM v2_ingestion.retrieval_units"))
    for content, _, data, _ in rows:
        [vector] = (
            providers.SimulatedEmbeddings()
            .embed([texts[content]], input_type="search_document")
            .vectors
        )
        assert bytes(data) == integrity.vector_bytes(integrity.canonical_vector(vector))


class Midpoints(providers.SimulatedEmbeddings):
    """Components halfway between float32 values, minus zero and a subnormal."""

    def embed(self, texts, *, input_type):
        response = super().embed(texts, input_type=input_type)
        vectors = [
            [1.0 + 2.0**-24, -0.0, 1.4e-45] + [v * (1 + 2.0**-25) for v in vector[3:]]
            for vector in response.vectors
        ]
        return providers.EmbeddingResponse(vectors, response.model, response.input_type)


def test_i02_values_that_could_be_rounded_twice_are_stored_as_hashed(canonical):
    _execute(f"DELETE FROM {TABLE}")

    report = _embed(Midpoints())  # the CHECK compares what PostgreSQL parsed with the hash

    assert report.created == 50
    with _connect() as conn:
        integrity.inspect_index(conn, INDEX, SIMULATED).require(SIMULATED)


@pytest.mark.parametrize(
    "statement",
    [
        f"UPDATE {TABLE} SET embedding = (SELECT embedding FROM {TABLE} "
        "ORDER BY content_sha256 DESC LIMIT 1)",
        f"UPDATE {TABLE} SET provider = 'cohere'",
        f"UPDATE {TABLE} SET embedding_sha256 = NULL",
        f"INSERT INTO {TABLE} (content_sha256, model, input_type, provider, embedding_space, "
        "dimension, embedding, run_id) SELECT content_sha256, 'another-model', input_type, "
        f"provider, embedding_space, dimension, embedding, run_id FROM {TABLE} LIMIT 1",
    ],
    ids=["vector", "provider", "no-hash", "unsealed-insert"],
)
def test_i03_the_database_refuses_an_unsealed_write(canonical, statement):
    before = _snapshot()

    with pytest.raises(psycopg.errors.CheckViolation):
        _execute(statement)

    assert _snapshot() == before


# --------------------------------------------------------------------------- I4: the audit


def test_i04_the_attack_of_the_audit_stops_b_c_d_and_leaves_a_as_it_was(
    canonical, command_line, capsys
):
    lexical_before = _results(_search(Strategy.LEXICAL))
    _drop_check()
    _execute(
        f"UPDATE {TABLE} SET provider = 'cohere', embedding = "
        f"(SELECT embedding FROM {TABLE} ORDER BY content_sha256 LIMIT 1)"
    )
    queries = RecordingEmbeddings()

    for strategy in DENSE_STRATEGIES:
        error = _refused(strategy, embeddings=queries)
        assert {"HASH_MISMATCH", "PROVIDER_MISMATCH"} <= _codes(error)
        status, _, trace = _last_run("SEARCH")
        assert status == "FAILED" and trace["error"] == "EmbeddingIntegrityError"
        assert trace["vector_integrity"] == error.record and "results" not in trace

    assert queries.calls == []
    assert _results(_search(Strategy.LEXICAL)) == lexical_before
    with pytest.raises(integrity.EmbeddingIntegrityError):
        _retriever().check_ready(ANA, Strategy.DENSE)
    _retriever().check_ready(ANA, Strategy.LEXICAL)
    assert cli.main(["search", "--provider", "simulated", "--strategy", "hybrid", QUERY]) == 3
    assert cli.main(["search", QUERY]) == 0
    capsys.readouterr()
    assert cli.main(["check"]) == 3
    printed = capsys.readouterr().out
    assert "PROVIDER_MISMATCH" in printed and "HASH_MISMATCH" in printed


# --------------------------------------------------------------------------- I5: one field


def _one_component() -> None:
    content = _text_of("SYN-ESF-0003")
    data = _stored(content)[0]
    values = list(struct.unpack(f">{DIMENSION}f", data[4:]))
    position = next(i for i, v in enumerate(values) if v)
    bits = struct.unpack(">I", struct.pack(">f", values[position]))[0]
    values[position] = struct.unpack(">f", struct.pack(">I", bits + 1))[0]  # one ULP
    _execute(
        f"UPDATE {TABLE} SET embedding = %s::vector WHERE content_sha256 = %s",
        store.vector_literal(values),
        content,
    )
    assert _stored(content)[0] != data


def _set(column: str, value: str):
    def alter() -> None:
        _execute(
            f"UPDATE {TABLE} SET {column} = %s WHERE content_sha256 = %s",
            value,
            _text_of("SYN-ESF-0003"),
        )

    return alter


def _another_run(**changes):
    """Points a row to another run. The run is not part of the hash: the CHECK accepts it."""

    def alter() -> None:
        content = _text_of("SYN-ESF-0003")
        run = _stored(content)[3]
        other = _one(
            "INSERT INTO v2_ingestion.retrieval_runs (run_id, run_type, status, finished_at, "
            "index_id, config) SELECT gen_random_uuid(), 'EMBED', 'SUCCEEDED', now(), index_id, "
            "config || %s::jsonb FROM v2_ingestion.retrieval_runs WHERE run_id = %s "
            "RETURNING run_id::text",
            json.dumps(changes),
            run,
        )
        _set("run_id", other)()

    return alter


def _build_run() -> None:
    build = _one("SELECT run_id::text FROM v2_ingestion.retrieval_runs WHERE run_type = 'BUILD'")
    _set("run_id", build)()


def _no_run() -> None:
    _drop_check("retrieval_embeddings_run_fkey")
    _set("run_id", str(uuid.UUID(int=0)))()


def _unit_text() -> None:
    _execute(
        "ALTER TABLE v2_ingestion.retrieval_units DROP CONSTRAINT retrieval_units_content_hash"
    )
    _execute(
        "UPDATE v2_ingestion.retrieval_units SET content = 'Texto sintetico alterado' "
        "WHERE content_sha256 = %s",
        _text_of("SYN-ESF-0003"),
    )


def _sealed_vector(vector: list[float]):
    def alter() -> None:
        _write_coherently(_text_of("SYN-ESF-0003"), vector)

    return alter


@pytest.mark.parametrize(
    "alter, code, drop",
    [
        (_one_component, "HASH_MISMATCH", True),
        (_set("embedding_sha256", "f" * 64), "HASH_MISMATCH", True),
        (_set("provider", "cohere"), "PROVIDER_MISMATCH", True),
        (_set("embedding_space", "another-space"), "SPACE_MISMATCH", True),
        (_set("parameters_sha256", "a" * 64), "PARAMETERS_MISMATCH", True),
        (_another_run(provider="cohere"), "RUN_MISMATCH", False),
        (_another_run(model="another-model"), "RUN_MISMATCH", False),
        (_another_run(input_type="search_query"), "RUN_MISMATCH", False),
        (_another_run(dimension=1024), "RUN_MISMATCH", False),
        (_another_run(parameters_sha256="a" * 64), "RUN_MISMATCH", False),
        (_build_run, "RUN_MISMATCH", False),
        (_no_run, "RUN_MISMATCH", False),
        (_unit_text, "UNIT_CONTENT_MISMATCH", False),
        (_sealed_vector([0.0] * DIMENSION), "VECTOR_INVALID", False),
        (_sealed_vector([1e-30] * DIMENSION), "VECTOR_INVALID", False),
    ],
    ids=[
        "one-ulp",
        "hash",
        "provider",
        "space",
        "parameters",
        "run-provider",
        "run-model",
        "run-input-type",
        "run-dimension",
        "run-parameters",
        "build-run",
        "missing-run",
        "unit-text",
        "zero-vector",
        "tiny-vector",
    ],
)
def test_i05_any_altered_field_stops_the_dense_search(canonical, alter, code, drop):
    if drop:  # the CHECK would refuse the alteration itself
        _drop_check()
    alter()

    assert code in _codes(_refused(Strategy.DENSE))


@pytest.mark.parametrize(
    "column, value, checks",
    [
        ("model", "another-model", ["retrieval_embeddings_sealed"]),
        (
            "input_type",
            "search_query",
            ["retrieval_embeddings_sealed", "retrieval_embeddings_input_type_known"],
        ),
    ],
)
def test_i05_a_vector_that_left_its_model_or_input_type_is_a_missing_one(
    canonical, column, value, checks
):
    for name in checks:
        _drop_check(name)
    _set(column, value)()

    with pytest.raises(store.IndexNotReadyError, match="units lack an embedding"):
        _search(Strategy.DENSE)


def test_i05_another_run_of_the_same_identity_and_a_failed_one_are_accepted(canonical):
    before = _results(_search(Strategy.DENSE))
    _another_run()()
    _execute("UPDATE v2_ingestion.retrieval_runs SET status = 'FAILED' WHERE run_type = 'EMBED'")

    assert _results(_search(Strategy.DENSE)) == before


# --------------------------------------------------------------------------- I6 and I7


def test_i06_over_an_invalid_index_nothing_is_ranked_or_sent(canonical, statements):
    _drop_check()
    _tamper(_text_of("SYN-ESF-0003"))
    queries = RecordingEmbeddings()
    statements.clear()

    for strategy in DENSE_STRATEGIES:
        _refused(strategy, embeddings=queries)

    assert queries.calls == [] and _ranked(statements) == []
    # The decisive check is the one of vector_search, whatever called it.
    vector = providers.SimulatedEmbeddings().embed([QUERY], input_type="search_query").vectors[0]
    with _retriever()._reading() as conn:
        filters = search._filters(ANA, INDEX, None, NOW)
        with pytest.raises(integrity.EmbeddingIntegrityError):
            search.vector_search(conn, vector, SIMULATED, filters, 50, NOW, None)
    assert _ranked(statements) == []


def test_i06_a_vector_altered_while_the_query_is_embedded_is_not_ranked(canonical, statements):
    _drop_check()
    content = _text_of("SYN-ESF-0003")

    class Slow(RecordingEmbeddings):
        def embed(self, texts, *, input_type):
            _tamper(content)  # after the first verification
            return super().embed(texts, input_type=input_type)

    queries = Slow()
    statements.clear()

    assert "HASH_MISMATCH" in _codes(_refused(Strategy.DENSE, embeddings=queries))
    assert len(queries.calls) == 1 and _ranked(statements) == []


@pytest.mark.parametrize("strategy", [Strategy.DENSE, Strategy.HYBRID])
def test_i07_verification_and_ranking_see_the_same_snapshot(canonical, monkeypatch, strategy):
    baseline = _results(_search(strategy))
    _drop_check()
    content = _text_of("SYN-ESF-0003")
    verify = search.verify_embeddings
    calls = []

    def verify_then_alter(*args):
        report = verify(*args)
        calls.append(report)
        if len(calls) == 2:  # the decisive one: the ranking comes next
            _tamper(content)  # committed by another connection
        return report

    monkeypatch.setattr(search, "verify_embeddings", verify_then_alter)

    outcome = _search(strategy)

    assert len(calls) == 2 and _results(outcome) == baseline
    monkeypatch.setattr(search, "verify_embeddings", verify)
    assert "HASH_MISMATCH" in _codes(_refused(strategy))  # the next search sees it


# --------------------------------------------------------------------------- I8 and I9


def test_i08_an_altered_vector_of_another_analyst_neither_blocks_nor_shows(mixed):
    content = _text_of("SYN-EXP-0004")
    shared = _all(
        "SELECT 1 FROM v2_ingestion.retrieval_units WHERE content_sha256 = %s "
        "AND document_id <> 'SYN-EXP-0004'",
        content,
    )
    assert not shared
    baseline = {s: _results(_search(s)) for s in DENSE_STRATEGIES}
    _drop_check()
    _tamper(content)

    for strategy in DENSE_STRATEGIES:
        outcome = _search(strategy)
        assert _results(outcome) == baseline[strategy]
        assert "SYN-EXP-0004" not in json.dumps(outcome.trace)
    _retriever().check_ready(ANA, Strategy.DENSE)
    error = _refused(Strategy.DENSE, context=BRUNO)
    assert {unit for p in error.record["problems"] for unit in p["units"]} == _units_of(content)


def _add_row(content_sha256: str, vector: list[float]) -> None:
    """A correctly sealed row, as a run of the simulated provider would leave it."""
    values, digest = integrity.seal(content_sha256, SIMULATED, vector)
    _execute(
        f"INSERT INTO {TABLE} (content_sha256, model, input_type, provider, embedding_space, "
        "dimension, embedding, run_id, parameters_sha256, embedding_sha256) "
        "SELECT %s, model, input_type, provider, embedding_space, dimension, %s::vector, run_id, "
        f"parameters_sha256, %s FROM {TABLE} WHERE model = %s LIMIT 1",
        content_sha256,
        store.vector_literal(values),
        digest,
        SIMULATED.model,
    )


def _orphan() -> str:
    content = hashlib.sha256(b"synthetic text of no unit").hexdigest()
    _add_row(content, _other_vector(20))
    return "ORPHAN"


def _duplicate() -> str:
    first, second = _text_of("SYN-ESF-0003"), _text_of("SYN-CRO-0003")
    values = list(struct.unpack(f">{DIMENSION}f", _stored(first)[0][4:]))
    _write_coherently(second, values)
    return "DUPLICATE_VECTOR"


@pytest.mark.parametrize("defect", [_orphan, _duplicate], ids=["orphan", "duplicate"])
def test_i09_an_orphan_or_a_duplicate_stops_an_evaluation_but_not_a_search(
    canonical, command_line, tmp_path, capsys, defect
):
    code = defect()

    assert _search(Strategy.DENSE).ranked
    assert cli.main(["evaluate-dev", "--provider", "simulated", "--output", str(tmp_path)]) == 3
    assert code in capsys.readouterr().err
    assert not _all("SELECT 1 FROM v2_ingestion.retrieval_runs WHERE run_type = 'EVALUATE'")
    assert cli.main(["check"]) == 0
    assert code in capsys.readouterr().out
    # Lexical alone never reads the vectors.
    assert cli.main(["evaluate-dev", "--strategies", "lexical", "--output", str(tmp_path)]) == 0


# --------------------------------------------------------------------------- I10 and I11


def test_i10_embed_neither_reuses_nor_replaces_an_altered_vector(canonical):
    _drop_check()
    content = _text_of("SYN-ESF-0003")
    _tamper(content)
    _execute(f"DELETE FROM {TABLE} WHERE content_sha256 = %s", _text_of("SYN-CRO-0003"))
    before = _snapshot()
    provider = RecordingEmbeddings()

    with pytest.raises(integrity.EmbeddingIntegrityError):
        _embed(provider)

    assert provider.calls == [] and _snapshot() == before  # nothing paid, nothing written
    status, _, outcome = _last_run("EMBED")
    assert status == "FAILED" and outcome["vector_integrity"]["problems"]


def test_i10_embed_sends_nothing_to_cohere_over_an_altered_vector(canonical):
    double = CohereDouble()
    cohere = cohere_embeddings(double.client())
    _embed(cohere)
    _drop_check()
    _execute(
        f"UPDATE {TABLE} SET provider = 'simulated' WHERE content_sha256 = %s "
        "AND model = 'embed-v5.0-pro'",
        _text_of("SYN-ESF-0003"),
    )
    double.requests.clear()

    with pytest.raises(integrity.EmbeddingIntegrityError):
        _embed(cohere)

    assert double.requests == []


def _discard(*arguments: str) -> int:
    return cli.main(["discard-embeddings", "--provider", "simulated", *arguments])


def _inspect(capsys) -> tuple[str, str, str]:
    """What the inspection printed, its plan and its target."""
    capsys.readouterr()
    assert _discard() == 0
    printed = capsys.readouterr().out
    plan = re.search(r"^Plan: ([0-9a-f]{64})$", printed, re.MULTILINE).group(1)
    target = re.search(r"^Destino: (\S+) ", printed, re.MULTILINE).group(1)
    return printed, plan, target


def _confirm(plan: str, target: str) -> int:
    return _discard("--confirm", "--plan", plan, "--target", target)


def test_i11_discard_lists_first_deletes_only_on_confirm_and_embed_rebuilds(
    canonical, command_line, capsys
):
    baseline = _results(_search(Strategy.DENSE))
    _embed(cohere_embeddings(CohereDouble().client()))
    documents = _all("SELECT document_id, document_version FROM v2_ingestion.documents")
    units = _one("SELECT count(*) FROM v2_ingestion.retrieval_units")
    _drop_check()
    altered = _text_of("SYN-ESF-0003")
    _tamper(altered)
    _orphan()
    before = _snapshot()

    listed, plan, target = _inspect(capsys)

    assert "No se ha borrado nada" in listed and ": 2 de 51" in listed
    assert "HASH_MISMATCH" in listed and "ORPHAN" in listed and altered[:12] in listed
    assert _snapshot() == before
    assert not _all("SELECT 1 FROM v2_ingestion.retrieval_runs WHERE config ? 'operation'")

    assert _confirm(plan, target) == 0

    assert "2 vectores borrados" in capsys.readouterr().out
    left = _snapshot()
    assert len(before) - len(left) == 2 and set(left) <= set(before)  # nothing else was touched
    assert sum(model == "embed-v5.0-pro" for _, model, _ in left) == 50  # another model
    status, settings, outcome = _last_run("EMBED")
    assert (status, settings["operation"], outcome["deleted"]) == ("SUCCEEDED", "DISCARD", 2)
    assert {row["content_sha256"] for row in outcome["rows"]} >= {altered}
    assert _all("SELECT document_id, document_version FROM v2_ingestion.documents") == documents
    assert _one("SELECT count(*) FROM v2_ingestion.retrieval_units") == units

    assert cli.main(["embed", "--provider", "simulated"]) == 0
    assert _results(_search(Strategy.DENSE)) == baseline


# --------------------------------------------------------------------------- I12 and rollback


def _legacy_index(monkeypatch) -> None:
    """A database as V2.2 left it: migrations 006 and 007, vectors without a seal."""
    with monkeypatch.context() as patch:
        patch.setattr(store, "MIGRATIONS", store.MIGRATIONS[:2])
        reset_database(CONNINFO, None)
    with _connect() as conn:
        store.build_index(conn, CONFIG)
        with store.recorded_run(conn, "EMBED", INDEX, {"model": SIMULATED.model}) as (run_id, _):
            rows = conn.execute(
                "SELECT DISTINCT content_sha256, content FROM v2_ingestion.retrieval_units"
            ).fetchall()
            vectors = (
                providers.SimulatedEmbeddings()
                .embed([content for _, content in rows], input_type="search_document")
                .vectors
            )
            for (content_sha256, _), vector in zip(rows, vectors, strict=True):
                conn.execute(
                    f"INSERT INTO {TABLE} (content_sha256, model, input_type, provider, "
                    "embedding_space, dimension, embedding, run_id) "
                    "VALUES (%s, %s, 'search_document', 'simulated', %s, 1536, %s::vector, %s)",
                    (
                        content_sha256,
                        SIMULATED.model,
                        SIMULATED.space,
                        store.vector_literal(vector),
                        run_id,
                    ),
                )


def test_i12_older_vectors_are_unsealed_until_discarded_and_rebuilt(
    database, monkeypatch, command_line, capsys
):
    _legacy_index(monkeypatch)
    lexical = _results(_search(Strategy.LEXICAL))

    with pytest.raises(store.IndexNotReadyError, match="migration 008"):
        _search(Strategy.DENSE)
    with pytest.raises(store.IndexNotReadyError, match="migration 008"):
        _embed()
    assert _discard() == 3 and "migration 008" in capsys.readouterr().err
    assert _confirm("0" * 64, "host:1/db") == 3 and "migration 008" in capsys.readouterr().err

    with _connect() as conn:
        assert store.apply_migrations(conn)["008_embedding_integrity"] == "APPLIED"

    assert _codes(_refused(Strategy.DENSE)) == {"UNSEALED"}
    with pytest.raises(integrity.EmbeddingIntegrityError):
        _embed()
    assert _one(f"SELECT count(embedding_sha256) FROM {TABLE}") == 0  # never filled in
    assert _results(_search(Strategy.LEXICAL)) == lexical
    listed, plan, target = _inspect(capsys)
    assert "UNSEALED" in listed
    assert _confirm(plan, target) == 0
    assert _embed().created == 50
    assert _search(Strategy.DENSE).ranked


def test_the_rollback_of_008_keeps_the_vectors_and_the_earlier_migrations(canonical):
    before = _snapshot()
    with _connect() as conn, conn.transaction():
        conn.execute(ROLLBACK_008)

    columns = {
        row[0]
        for row in _all(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema = 'v2_ingestion' AND table_name = 'retrieval_embeddings'"
        )
    }
    assert not {"parameters_sha256", "embedding_sha256"} & columns
    assert not _all("SELECT 1 FROM pg_constraint WHERE conname = 'retrieval_embeddings_sealed'")
    applied = {row[0] for row in _all("SELECT name FROM v2_ingestion.schema_migrations")}
    assert {"006_retrieval_units", "007_retrieval_embeddings"} <= applied
    assert "008_embedding_integrity" not in applied
    assert _snapshot() == before
    with pytest.raises(store.IndexNotReadyError, match="migration 008"):
        _search(Strategy.DENSE)

    with _connect() as conn:
        assert store.apply_migrations(conn)["008_embedding_integrity"] == "APPLIED"

    assert _codes(_refused(Strategy.DENSE)) == {"UNSEALED"}  # the seals are gone: not remade


# --------------------------------------------------------------------------- I13 and I14


def _experiment() -> dict:
    with _connect() as conn:
        _, _, experiment = cli._preflight(
            conn, CONFIG, {Strategy.DENSE: _retriever()}, evaluation.load_temporal_plan()
        )
    return experiment


def _dev_passed(digest: str) -> None:
    """The record of a DEV evaluation with real providers. No provider was called for it."""
    strategy = {
        "corpus_verified": True,
        "simulated_provider": False,
        "run": {"execution_error_count": 0},
    }
    _execute(
        "INSERT INTO v2_ingestion.retrieval_runs "
        "(run_id, run_type, status, finished_at, config, outcome) "
        "VALUES (gen_random_uuid(), 'EVALUATE', 'SUCCEEDED', now(), %s, %s)",
        json.dumps({"set": "dev", "fingerprint": digest}),
        json.dumps({"strategies": {s.label: strategy for s in Strategy}}),
    )


def test_i13_a_coherent_replacement_passes_the_search_but_not_the_gates_of_test(
    canonical, command_line, tmp_path
):
    """The documented limit: a hash in the same database authenticates nothing."""
    first = _experiment()
    _dev_passed(first["digest"])
    clean = {"clean": True}
    with _connect() as conn:
        cli._check_test_gates(conn, first | {"working_tree": clean})

    _write_coherently(_text_of("SYN-ESF-0003"), _other_vector())

    assert _search(Strategy.DENSE).ranked  # accepted
    second = _experiment()
    assert first["identity"]["vectors"]["count"] == 50
    assert second["identity"]["vectors"] != first["identity"]["vectors"]
    assert second["digest"] != first["digest"]
    with _connect() as conn, pytest.raises(ConfigError, match="previous DEV"):
        cli._check_test_gates(conn, second | {"working_tree": clean})
    # Nor between the gates and the run.
    with pytest.raises(ConfigError, match="changed after the gates"):
        cli._evaluate(
            CONFIG,
            "dev",
            {Strategy.DENSE: _retriever()},
            [],
            tmp_path,
            gated=first["digest"],
        )


@pytest.mark.parametrize("coherent", [True, False], ids=["coherent", "broken"])
def test_i14_vectors_that_change_during_an_evaluation_fail_it(
    canonical, command_line, tmp_path, monkeypatch, coherent
):
    arguments = ["evaluate-dev", "--provider", "simulated", "--output", str(tmp_path)]
    assert cli.main(arguments) == 0  # the control: untouched, it succeeds
    report = _last_run("EVALUATE")[2]
    assert report["experiment"]["identity"]["vectors"]["count"] == 50
    evaluate = evaluation.evaluate_strategy
    content = _text_of("SYN-ESF-0003")
    if not coherent:
        _drop_check()

    def evaluate_then_alter(retriever, strategy, *args, **kwargs):
        result = evaluate(retriever, strategy, *args, **kwargs)
        if strategy is Strategy.RERANK:  # the last one: every case has run
            if coherent:
                _write_coherently(content, _other_vector())
            else:
                _tamper(content)
        return result

    monkeypatch.setattr(evaluation, "evaluate_strategy", evaluate_then_alter)

    assert cli.main(arguments) == 3

    status, _, outcome = _last_run("EVALUATE")
    assert status == "FAILED" and outcome["error"] == "EmbeddingIntegrityError"


# --------------------------------------------------------------------------- I15


def test_i15_another_chunking_reuses_the_vectors_of_identical_texts(canonical):
    other = CONFIG.model_copy(update={"chunking": ChunkingConfig(target_chars=300, max_chars=600)})
    before = {content: _stored(content) for content, _, _ in _snapshot()}
    with _connect() as conn:
        store.build_index(conn, other)
        report = store.embed_index(conn, other, providers.SimulatedEmbeddings())
        for index in (INDEX, other.chunking.index_id):
            integrity.inspect_index(conn, index, SIMULATED).require(SIMULATED)

    assert report.reused > 0 and report.created > 0
    assert {content: _stored(content) for content in before} == before  # reused, not rewritten
    retriever = Retriever(CONNINFO, other, embeddings=providers.SimulatedEmbeddings())
    assert retriever.search(QUERY, context=ANA, strategy=Strategy.DENSE, temporal=NOW).ranked


def test_i15_the_identity_is_compared_and_not_only_the_dimension(canonical):
    other = replace(SIMULATED, parameters={"algorithm": "feature-hash-v2"})
    with _connect() as conn:
        report = integrity.inspect_index(conn, INDEX, other)

    assert {p.code for p in report.problems} == {"PARAMETERS_MISMATCH", "RUN_MISMATCH"}


# --------------------------------------------------------------------------- M1: the discard plan


def _discard_runs() -> list[tuple]:
    return _all(
        "SELECT status, outcome FROM v2_ingestion.retrieval_runs "
        "WHERE config ->> 'operation' = 'DISCARD' ORDER BY started_at"
    )


def _defective(content_sha256: str | None = None) -> str:
    """One altered vector, without the CHECK: a plan of one row."""
    _drop_check()
    content_sha256 = content_sha256 or _text_of("SYN-ESF-0003")
    _tamper(content_sha256)
    return content_sha256


def _plan() -> store.DiscardPlan:
    with _connect() as conn:
        return store.plan_discard(conn, SIMULATED)


def test_m1_the_inspection_only_reads_and_shows_where_and_what(
    canonical, command_line, capsys, statements
):
    altered = _defective()
    _orphan()
    before = _snapshot()
    runs = _one("SELECT count(*) FROM v2_ingestion.retrieval_runs")
    statements.clear()

    printed, plan, target = _inspect(capsys)

    assert not [q for q in statements if re.match(r"\s*(INSERT|UPDATE|DELETE|LOCK|ALTER)", q)]
    assert "SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY" in statements
    assert _snapshot() == before
    assert _one("SELECT count(*) FROM v2_ingestion.retrieval_runs") == runs
    settings = psycopg.conninfo.conninfo_to_dict(CONNINFO)
    assert target == f"{settings['host']}:{settings['port']}/{settings['dbname']}"
    assert settings["password"] not in printed
    for shown in (
        "v2_ingestion",
        "proveedor simulated",
        SIMULATED.model,
        "2 de 51 del modelo",
        altered,
        "HASH_MISMATCH",
        "ORPHAN",
    ):
        assert shown in printed
    for (content,) in _all("SELECT content FROM v2_ingestion.retrieval_units"):
        assert content not in printed
    assert _inspect(capsys)[1] == plan == _plan().digest  # deterministic


def test_m1_every_part_of_the_destination_and_of_a_row_is_in_the_plan_hash(canonical):
    _defective()
    plan = _plan()
    [row] = plan.rows

    for field in fields(store.Destination):
        value = getattr(plan.destination, field.name)
        other = value + 1 if isinstance(value, int) else value + "x"
        moved = replace(plan, destination=replace(plan.destination, **{field.name: other}))
        assert moved.digest != plan.digest, field.name
    for field in fields(integrity.DefectiveRow):
        value = getattr(row, field.name)
        if isinstance(value, int):
            other = value + 1
        else:
            other = (*value, "x") if isinstance(value, tuple) else f"{value}x"
        changed = replace(plan, rows=(replace(row, **{field.name: other}),))
        assert changed.digest != plan.digest, field.name
    assert replace(plan, stored=plan.stored + 1).digest != plan.digest
    other = replace(SIMULATED, parameters={"algorithm": "feature-hash-v2"})
    assert replace(plan, identity=other).digest != plan.digest


@pytest.mark.parametrize(
    "arguments",
    [
        ("--confirm",),
        ("--confirm", "--plan", "PLAN"),
        ("--confirm", "--target", "TARGET"),
        ("--plan", "PLAN", "--target", "TARGET"),
    ],
    ids=["neither", "no-target", "no-plan", "no-confirm"],
)
def test_m1_a_confirmation_needs_the_plan_and_the_target(
    canonical, command_line, capsys, arguments
):
    _defective()
    _, plan, target = _inspect(capsys)
    before = _snapshot()

    given = [{"PLAN": plan, "TARGET": target}.get(a, a) for a in arguments]

    assert _discard(*given) == 1
    assert _snapshot() == before and not _discard_runs()


def test_m1_another_plan_or_another_target_deletes_nothing(canonical, command_line, capsys):
    _defective()
    _, plan, target = _inspect(capsys)
    before = _snapshot()

    assert _confirm(plan, target + "x") == 3
    assert "not this database" in capsys.readouterr().err
    assert not _discard_runs()  # nothing at all is written to a database that was not meant
    assert _confirm("0" * 64, target) == 3
    assert "not the confirmed plan" in capsys.readouterr().err
    [(status, outcome)] = _discard_runs()
    assert (status, outcome) == ("FAILED", {"error": "DiscardRefusedError"})
    assert _snapshot() == before

    assert _confirm(plan, target) == 0  # the inspected one
    assert len(before) - len(_snapshot()) == 1
    assert _confirm(plan, target) == 3  # and it cannot be used twice


def _alter_another_row() -> None:
    _tamper(_text_of("SYN-CRO-0003"))


def _alter_the_listed_row_again() -> None:
    _execute(
        f"UPDATE {TABLE} SET embedding = %s::vector WHERE content_sha256 = %s",
        store.vector_literal(_other_vector(40)),
        _text_of("SYN-ESF-0003"),
    )


def _heal_the_listed_row() -> None:
    content = _text_of("SYN-ESF-0003")
    text = _one(
        "SELECT content FROM v2_ingestion.retrieval_units WHERE content_sha256 = %s LIMIT 1",
        content,
    )
    [vector] = providers.SimulatedEmbeddings().embed([text], input_type="search_document").vectors
    _write_coherently(content, vector)


def _remove_a_healthy_row() -> None:
    _execute(f"DELETE FROM {TABLE} WHERE content_sha256 = %s", _text_of("SYN-CRO-0003"))


def _remove_the_units_of_a_healthy_row() -> None:
    content = _text_of("SYN-CRO-0003")
    _execute(
        "DELETE FROM v2_ingestion.retrieval_unit_elements WHERE (index_id, retrieval_unit_id) "
        "IN (SELECT index_id, retrieval_unit_id FROM v2_ingestion.retrieval_units "
        "WHERE content_sha256 = %s)",
        content,
    )
    assert _execute("DELETE FROM v2_ingestion.retrieval_units WHERE content_sha256 = %s", content)


def _alter_the_config_of_the_runs() -> None:
    _execute(
        "UPDATE v2_ingestion.retrieval_runs SET config = config || '{\"dimension\": 1024}' "
        "WHERE run_type = 'EMBED'"
    )


@pytest.mark.parametrize(
    "change",
    [
        _alter_another_row,
        _alter_the_listed_row_again,
        _heal_the_listed_row,
        _orphan,
        _remove_a_healthy_row,
        _remove_the_units_of_a_healthy_row,
        _alter_the_config_of_the_runs,
        _another_run(),
    ],
    ids=[
        "another-row",
        "listed-row",
        "healed",
        "new-row",
        "removed-row",
        "units",
        "run-config",
        "run-id",
    ],
)
def test_m1_any_change_after_the_inspection_deletes_nothing(
    canonical, command_line, capsys, change
):
    _defective()
    _, plan, target = _inspect(capsys)
    change()
    before = _snapshot()

    assert _confirm(plan, target) == 3

    assert _snapshot() == before
    assert [status for status, _ in _discard_runs()] == ["FAILED"]
    assert _inspect(capsys)[1] != plan


def test_m1_new_provider_parameters_show_the_whole_index_and_void_the_plan(
    canonical, command_line, capsys, monkeypatch
):
    """The case of the audit: healthy vectors look defective under other parameters."""
    _defective()
    _, plan, target = _inspect(capsys)
    before = _snapshot()
    monkeypatch.setattr(
        providers.SimulatedEmbeddings,
        "parameters",
        property(lambda _: {"algorithm": "feature-hash-v2"}),
    )

    assert _confirm(plan, target) == 3
    assert _snapshot() == before
    listed = _inspect(capsys)[0]
    assert "50 de 50 del modelo" in listed and "PARAMETERS_MISMATCH" in listed


def test_m1_the_bytes_of_an_unsealed_vector_are_part_of_the_plan(
    database, monkeypatch, command_line, capsys
):
    _legacy_index(monkeypatch)
    with _connect() as conn:
        store.apply_migrations(conn)
    _, plan, target = _inspect(capsys)
    _drop_check()  # NOT VALID still refuses to update a row without a seal
    _tamper(_text_of("SYN-ESF-0003"))  # no recomputed hash would show it
    before = _snapshot()

    assert _confirm(plan, target) == 3
    assert _snapshot() == before


def test_m1_a_plan_of_one_database_deletes_nothing_in_a_copy_of_it(canonical):
    _defective()
    here = _plan()
    name = "h3_copy"
    server = psycopg.conninfo.make_conninfo(CONNINFO, dbname="postgres")
    source = psycopg.conninfo.conninfo_to_dict(CONNINFO)["dbname"]
    with psycopg.connect(server, autocommit=True) as admin:
        admin.execute(f"CREATE DATABASE {name} TEMPLATE {source}")
    try:
        copy = psycopg.conninfo.make_conninfo(CONNINFO, dbname=name)
        with psycopg.connect(copy, autocommit=True) as conn:
            there = store.plan_discard(conn, SIMULATED)
            assert there.rows == here.rows and there.digest != here.digest
            for target in (here.destination.target, there.destination.target):
                with pytest.raises(store.DiscardRefusedError):
                    store.discard_embeddings(
                        conn, SIMULATED, plan_sha256=here.digest, target=target
                    )
            assert conn.execute(f"SELECT count(*) FROM {TABLE}").fetchone()[0] == 50
        assert len(_snapshot()) == 50
    finally:
        with psycopg.connect(server, autocommit=True) as admin:
            admin.execute(f"DROP DATABASE {name} WITH (FORCE)")


def _discard_directly(plan: store.DiscardPlan) -> store.DiscardReport:
    with _connect() as conn:
        return store.discard_embeddings(
            conn, SIMULATED, plan_sha256=plan.digest, target=plan.destination.target
        )


def test_m1_a_row_committed_while_the_discard_waits_for_the_lock_stops_it(canonical):
    _defective()
    plan = _plan()
    content = hashlib.sha256(b"a row of a concurrent writer").hexdigest()
    with psycopg.connect(CONNINFO) as writer:
        values, digest = integrity.seal(content, SIMULATED, _other_vector(60))
        writer.execute(
            f"INSERT INTO {TABLE} (content_sha256, model, input_type, provider, "
            "embedding_space, dimension, embedding, run_id, parameters_sha256, "
            "embedding_sha256) SELECT %s, model, input_type, provider, embedding_space, "
            f"dimension, %s::vector, run_id, parameters_sha256, %s FROM {TABLE} LIMIT 1",
            (content, store.vector_literal(values), digest),
        )
        discarding = Aside(lambda: _discard_directly(plan))
        for _ in range(200):  # until it is waiting for the writer
            if _one("SELECT count(*) FROM pg_locks WHERE NOT granted"):
                break
            assert not discarding.wait(0.05), "it did not wait for the writer"
        else:
            pytest.fail("the discard never asked for the lock")
        writer.commit()

    with pytest.raises(store.DiscardRefusedError):
        discarding.outcome()
    assert len(_snapshot()) == 51


def test_m1_nothing_can_be_written_between_the_verdict_and_the_deletion(canonical, monkeypatch):
    altered = _defective()
    plan = _plan()
    read = store.defective_rows
    blocked = []

    def read_then_try_to_write(conn, identity):
        rows = read(conn, identity)
        with _connect() as other:
            other.execute("SET lock_timeout = '300ms'")
            for statement in (
                f"UPDATE {TABLE} SET created_at = now()",
                f"DELETE FROM {TABLE}",
                "UPDATE v2_ingestion.retrieval_units SET position = position",
                "UPDATE v2_ingestion.retrieval_runs SET config = config",
            ):
                with pytest.raises(psycopg.errors.LockNotAvailable):
                    other.execute(statement)
                blocked.append(statement)
            assert other.execute(f"SELECT count(*) FROM {TABLE}").fetchone()[0] == 50  # reads
        return rows

    monkeypatch.setattr(store, "defective_rows", read_then_try_to_write)

    report = _discard_directly(plan)

    assert len(blocked) == 4 and report.deleted == 1
    assert altered not in {content for content, _, _ in _snapshot()}


# --------------------------------------------------------------------------- M2: the evidence

TOKENS = {"embed": {"input_tokens": 7}, "rerank": {"input_tokens": 11, "search_units": 1}}
NO_CALLS = {
    "calls_with_reported_billing": 0,
    "calls_with_unknown_billing": 0,
    "provider_errors": 0,
    "billed_units": {},
}


class Billed(CohereDouble):
    """The double, with something that happens while it answers the nth call of one kind."""

    def __init__(self):
        super().__init__()
        self.at: dict[tuple[str, int], object] = {}

    def handle(self, request):
        kind = request.url.path.rsplit("/", 1)[-1]
        number = 1 + sum(path.endswith(kind) for path, _ in self.requests)
        response = super().handle(request)
        action = self.at.get((kind, number))
        return (action() if action else None) or response


@pytest.fixture
def paid(canonical, command_line):
    """An index of Cohere vectors written by the double: no call leaves the process."""
    double = Billed()
    _embed(cohere_embeddings(double.client()))
    double.requests.clear()
    return double


def _paid_evaluation(double, tmp_path, *strategies) -> int:
    retrievers = {
        strategy: Retriever(
            CONNINFO,
            CONFIG,
            embeddings=cohere_embeddings(double.client()),
            reranker=cohere_reranker(double.client()),
        )
        for strategy in strategies or Strategy
    }
    return cli._evaluate(CONFIG, "dev", retrievers, [], tmp_path)


def _tamper_cohere() -> None:
    _drop_check()
    _execute(
        f"UPDATE {TABLE} SET embedding = %s::vector WHERE content_sha256 = %s "
        "AND model = 'embed-v5.0-pro'",
        store.vector_literal(_other_vector()),
        _text_of("SYN-ESF-0003"),
    )


def _no_text(outcome: dict) -> None:
    stored = json.dumps(outcome, ensure_ascii=False)
    for case in evaluation.load_cases("dev"):
        assert case.user_query not in stored
    for (content,) in _all("SELECT content FROM v2_ingestion.retrieval_units"):
        assert content not in stored
    assert '"matched_terms"' not in stored and '"matched_lexemes"' not in stored


def test_m2_a_stop_before_the_first_case_leaves_nothing_invented(paid, tmp_path, monkeypatch):
    def stop(*_args, **_kwargs):
        raise integrity.EmbeddingIntegrityError("synthetic")

    monkeypatch.setattr(evaluation, "evaluate_strategy", stop)

    with pytest.raises(integrity.EmbeddingIntegrityError):
        _paid_evaluation(paid, tmp_path, Strategy.DENSE)

    status, _, outcome = _last_run("EVALUATE")
    assert status == "FAILED" and outcome["error"] == "EmbeddingIntegrityError"
    assert (outcome["cases"], outcome["open_calls"]) == ([], [])
    assert outcome["billing"] == NO_CALLS and "unverified_report" not in outcome


def test_m2_the_first_case_stopped_by_the_index_sent_and_billed_nothing(
    paid, tmp_path, monkeypatch
):
    evaluate = evaluation.evaluate_strategy

    def alter_then_evaluate(*args, **kwargs):
        _tamper_cohere()
        return evaluate(*args, **kwargs)

    monkeypatch.setattr(evaluation, "evaluate_strategy", alter_then_evaluate)

    with pytest.raises(integrity.EmbeddingIntegrityError):
        _paid_evaluation(paid, tmp_path, Strategy.DENSE)

    status, _, outcome = _last_run("EVALUATE")
    [case] = outcome["cases"]
    assert paid.requests == [] and status == "FAILED"
    assert (case["execution_status"], case["billed_units"]) == ("ABORTED", {})
    assert case["provider_calls"] == [] and outcome["billing"] == NO_CALLS


def test_m2_the_cases_that_ended_and_what_they_billed_outlast_a_later_stop(paid, tmp_path, capsys):
    paid.at[("embed", 4)] = _tamper_cohere  # after the query of the 4th case was sent

    with pytest.raises(integrity.EmbeddingIntegrityError):
        _paid_evaluation(paid, tmp_path, Strategy.DENSE)

    status, settings, outcome = _last_run("EVALUATE")
    assert status == "FAILED" and outcome["error"] == "EmbeddingIntegrityError"
    assert settings["fingerprint"] and "evidencia" in capsys.readouterr().err
    cases = outcome["cases"]
    assert [c["execution_status"] for c in cases] == ["OK", "OK", "OK", "ABORTED"]
    assert [c["case_id"] for c in cases] == [c.case_id for c in evaluation.load_cases("dev")[:4]]
    assert cases[0]["ranking"] and cases[0]["metrics"] is not None
    assert cases[3]["billed_units"] == {"embed": TOKENS["embed"]}  # billed, then refused
    assert outcome["billing"] == NO_CALLS | {
        "calls_with_reported_billing": 4,
        "billed_units": {"embed": {"input_tokens": 4 * 7}},
    }
    assert outcome["open_calls"] == []
    assert outcome["vector_integrity"] and cases[3]["vector_integrity"]["problems"]
    assert "strategies" not in outcome and "unverified_report" not in outcome
    assert not list(tmp_path.iterdir())
    _no_text(outcome)


def test_m2_a_report_refused_by_the_final_check_is_kept_and_counts_for_nothing(
    paid, tmp_path, monkeypatch, capsys
):
    evaluate = evaluation.evaluate_strategy

    def evaluate_then_alter(retriever, strategy, *args, **kwargs):
        result = evaluate(retriever, strategy, *args, **kwargs)
        if strategy is Strategy.RERANK:  # the last one
            _execute(f"DELETE FROM {TABLE} WHERE model <> 'embed-v5.0-pro'")
            content = _text_of("SYN-ESF-0003")
            identity = integrity.EmbeddingIdentity.of(retriever.embeddings)
            values, digest = integrity.seal(content, identity, _other_vector())
            _execute(
                f"UPDATE {TABLE} SET embedding = %s::vector, embedding_sha256 = %s "
                "WHERE content_sha256 = %s",
                store.vector_literal(values),
                digest,
                content,
            )
        return result

    monkeypatch.setattr(evaluation, "evaluate_strategy", evaluate_then_alter)

    with pytest.raises(integrity.EmbeddingIntegrityError, match="changed during"):
        _paid_evaluation(paid, tmp_path)

    status, settings, outcome = _last_run("EVALUATE")
    report = outcome["unverified_report"]
    assert status == "FAILED" and outcome["evidence_only"]
    assert set(report["strategies"]) == {s.label for s in Strategy}
    assert all(len(v["cases"]) == 12 for v in report["strategies"].values())
    assert len(outcome["cases"]) == 48
    assert outcome["billing"] == report["billing"] == evaluation.run_billing(report["strategies"])
    assert report["billing"]["calls_with_reported_billing"] == 48  # 12 B, 12 C, 24 D
    assert report["billing"]["calls_with_unknown_billing"] == 0
    totals = report["billing"]["billed_units"]
    assert totals["embed"]["input_tokens"] == 7 * 36 and totals["rerank"]["search_units"] == 12
    _no_text(outcome)
    # It would qualify for TEST if it were a result. It is not.
    assert cli._qualifies_for_test(report)
    with _connect() as conn, pytest.raises(ConfigError, match="previous DEV"):
        cli._check_test_gates(conn, settings["experiment"] | {"working_tree": {"clean": True}})
    assert cli.main(["report", "--set", "dev"]) != 0
    assert not list(tmp_path.iterdir())


def test_m2_a_finished_run_holds_its_report_and_nothing_else(paid, tmp_path):
    assert _paid_evaluation(paid, tmp_path) == 0

    status, settings, outcome = _last_run("EVALUATE")
    [saved] = tmp_path.glob("*.json")
    report = json.loads(saved.read_text(encoding="utf-8"))
    history = report.pop("attempt_history")  # audit metadata of the file, never stored
    assert status == "SUCCEEDED" and outcome == report
    [(run_id,)] = _all(
        "SELECT run_id::text FROM v2_ingestion.retrieval_runs WHERE run_type = 'EVALUATE'"
    )
    assert outcome["run_id"] == run_id and settings["attempt"]["number"] == 1
    assert len(paid.requests) == 48  # 36 query embeddings and 12 rerankings
    assert history == {
        "set": "dev",
        "run_id": run_id,
        "original_run_id": run_id,
        "attempts": [
            {
                "run_id": run_id,
                "number": 1,
                "status": "SUCCEEDED",
                "repeat_of": None,
                "reason": None,
                "sent_calls": 48,
                "unknown_billing": 0,
            }
        ],
    }
    # The history only follows the results in the readable report: nothing before it changes.
    assert saved.with_suffix(".md").read_text(encoding="utf-8") == (
        evaluation.ablation_table(report) + "\n".join(evaluation.attempt_lines(history)) + "\n"
    )
    assert not {"evidence_only", "cases", "open_calls", "unverified_report"} & set(outcome)
    with _connect() as conn:
        cli._check_test_gates(conn, settings["experiment"] | {"working_tree": {"clean": True}})


def _provider_fails():
    return httpx.Response(500, json={"message": "synthetic failure"})


def _interrupted():
    raise KeyboardInterrupt


@pytest.mark.parametrize(
    "action, raised, state, errors",
    [
        (_provider_fails, providers.RerankError, "FAILED", 1),
        (_interrupted, KeyboardInterrupt, "INTERRUPTED", 0),  # nobody knows what became of it
    ],
    ids=["provider-error", "interrupt"],
)
def test_m2_a_call_without_a_reported_bill_is_unknown_and_never_estimated(
    paid, tmp_path, action, raised, state, errors
):
    paid.at[("rerank", 1)] = action

    with pytest.raises(raised):
        _paid_evaluation(paid, tmp_path, Strategy.RERANK)

    status, _, outcome = _last_run("EVALUATE")
    [case] = outcome["cases"]  # the first one stops the run
    assert status == "FAILED" and outcome["error"] == raised.__name__
    assert case["execution_status"] == "ABORTED" and len(paid.requests) == 2
    embed, rerank = case["provider_calls"]
    assert (embed["status"], embed["billing_reported"]) == ("SUCCEEDED", True)
    assert (rerank["status"], rerank["sent"], rerank["billing_reported"]) == (state, True, False)
    assert case["billed_units"] == {"embed": TOKENS["embed"]}
    assert outcome["billing"] == {
        "calls_with_reported_billing": 1,
        "calls_with_unknown_billing": 1,
        "provider_errors": errors,
        "billed_units": {"embed": {"input_tokens": 7}},  # no rerank figure at all
    }


def test_m2_what_was_saved_outlasts_the_connection_of_the_evaluation(paid, tmp_path, monkeypatch):
    opened = []
    connect = cli._connect

    def remember():
        opened.append(connect())
        return opened[-1]

    seen = []

    def lose_the_connection():
        seen.append(_last_run("EVALUATE"))  # committed: another session reads it
        terminate_backend(CONNINFO, opened[-1].info.backend_pid)

    monkeypatch.setattr(cli, "_connect", remember)
    paid.at[("embed", 3)] = lose_the_connection

    with pytest.raises(store.RetrievalStoreError, match="could not be recorded"):
        _paid_evaluation(paid, tmp_path, Strategy.DENSE)

    [(status, _, outcome)] = seen
    assert status == "RUNNING" and len(outcome["cases"]) == 2
    assert [c["status"] for c in outcome["open_calls"]] == ["IN_FLIGHT"]  # before its answer
    status, _, outcome = _last_run("EVALUATE")
    assert status == "RUNNING"  # it could not even be marked: it is no result either way
    assert [c["execution_status"] for c in outcome["cases"]] == ["OK", "OK"]
    assert [c["status"] for c in outcome["open_calls"]] == ["IN_FLIGHT"]
    assert outcome["billing"] == NO_CALLS | {
        "calls_with_reported_billing": 2,
        "calls_with_unknown_billing": 1,
        "billed_units": {"embed": {"input_tokens": 14}},
    }


_KILLED = """
import os, sys
from pathlib import Path

import test_postgres_v2_vector_integrity as tests

double = tests.Billed()
double.at[("embed", 3)] = lambda: os._exit(9)  # no handler, no finally, no rollback
tests._paid_evaluation(double, Path(sys.argv[1]), tests.Strategy.DENSE)
"""


def test_m2_a_killed_process_leaves_the_call_in_flight_with_nothing_known(paid, tmp_path):
    paths = [str(Path(__file__).parent), str(Path(__file__).parents[1])]
    paths.append(os.environ.get("PYTHONPATH", ""))

    done = subprocess.run(
        [sys.executable, "-B", "-c", _KILLED, str(tmp_path)],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, paths))},
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert done.returncode == 9, done.stderr
    wait_for_no_advisory_locks(CONNINFO)  # the next test must not find those of the dead session
    status, _, outcome = _last_run("EVALUATE")
    [call] = outcome["open_calls"]
    assert status == "RUNNING" and len(outcome["cases"]) == 2
    assert call["case_id"] == evaluation.load_cases("dev")[2].case_id
    assert (call["operation"], call["status"], call["sent"]) == ("embed", "IN_FLIGHT", True)
    assert (call["responded"], call["billing_reported"], call["billed_units"]) == (None, False, {})
    assert outcome["billing"]["calls_with_unknown_billing"] == 1
    assert outcome["billing"]["billed_units"] == {"embed": {"input_tokens": 14}}
    with _connect() as conn, pytest.raises(ConfigError, match="previous DEV"):
        settings = _last_run("EVALUATE")[1]
        cli._check_test_gates(conn, settings["experiment"] | {"working_tree": {"clean": True}})


class Unbilled(Billed):
    """Every call succeeds and none reports its units."""

    def handle(self, request):
        response = super().handle(request)
        body = json.loads(response.content)
        del body["meta"]
        return httpx.Response(response.status_code, json=body)


def test_m2_a_success_without_units_stops_the_evaluation_and_stays_unknown(
    paid, tmp_path, monkeypatch
):
    """The case of the audit: successful calls and no billed units were reported as zero."""
    double = Unbilled()
    saved: list[dict] = []
    save = store.save_progress

    def keep(conn, run_id, outcome):
        saved.append(json.loads(json.dumps(outcome["billing"])))
        save(conn, run_id, outcome)

    monkeypatch.setattr(store, "save_progress", keep)

    with pytest.raises(billing.UnknownBillingError):
        _paid_evaluation(double, tmp_path, Strategy.RERANK)

    status, _, outcome = _last_run("EVALUATE")
    expected = NO_CALLS | {"calls_with_unknown_billing": 1}
    assert len(double.requests) == 1 and status == "FAILED"
    assert outcome["billing"] == saved[-1] == expected
    assert "strategies" not in outcome and not list(tmp_path.iterdir())


# --------------------------------------------------------------------------- L1


@pytest.mark.parametrize(
    "autocommit, setup",
    [
        (True, None),
        (True, "SET default_transaction_isolation = 'repeatable read'"),
        (False, None),
        (True, "BEGIN ISOLATION LEVEL READ COMMITTED"),
    ],
    ids=["autocommit", "autocommit-repeatable-default", "read-committed", "explicit-committed"],
)
def test_l1_vector_search_ranks_nothing_without_a_stable_snapshot(
    canonical, statements, autocommit, setup
):
    vector = providers.SimulatedEmbeddings().embed([QUERY], input_type="search_query").vectors[0]
    filters = search._filters(ANA, INDEX, None, NOW)
    with psycopg.connect(CONNINFO, autocommit=autocommit) as conn:
        if setup:
            conn.execute(setup)
        statements.clear()

        with pytest.raises(store.RetrievalStoreError, match="REPEATABLE READ"):
            search.vector_search(conn, vector, SIMULATED, filters, 50, NOW, None)

    assert _ranked(statements) == []
