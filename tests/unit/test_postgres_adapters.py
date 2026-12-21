"""The PostgreSQL adapters verified with connection DOUBLES (no database, no network).

These cover the paths that need no server: configuration, error mapping (a failure is never "not
found" nor "no evidence"), parameters, statement order, the short circuits that avoid any
connection, and the conversion of rows to the domain. What a double cannot prove (the SQL itself,
full-text ranking, constraints, transactions) is covered by the isolated-database integration
modules. Case ids (A1..) appear in the test names. Every secret below is an invented
placeholder.
"""

import re

import psycopg
import pytest
from psycopg.conninfo import conninfo_to_dict
from psycopg.rows import dict_row

from financial_ai_copilot import postgres_repository as repo
from financial_ai_copilot import regulatory_retrieval as retrieval
from financial_ai_copilot.postgres_repository import (
    DatabaseConfigError,
    PostgresApplicationRepository,
    RepositoryDataError,
    RepositoryUnavailableError,
    conninfo_from_env,
    upsert_assignments,
)
from financial_ai_copilot.regulatory_registry import REGULATORY_REFERENCE_DATE
from financial_ai_copilot.regulatory_retrieval import (
    RESULT_LIMIT,
    PostgresRegulatoryRetriever,
    RetrievalUnavailableError,
    _to_provision,
)
from synthetic_support import retrieved

PLACEHOLDER = "placeholder-secret-for-doubles"
ENVIRONMENT = {
    "POSTGRES_HOST": "db.invalid",
    "POSTGRES_PORT": "5999",
    "POSTGRES_DB": "fac_double_db",
    "POSTGRES_USER": "fac_double_user",
    "POSTGRES_PASSWORD": PLACEHOLDER,
}
CONNINFO = "host=db.invalid dbname=fac_double_db user=fac_double_user password=" + PLACEHOLDER


class FakeResult:
    def __init__(self, rows):
        self._rows = list(rows)

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def fetchall(self):
        return list(self._rows)


class FakeCursor:
    def __init__(self, conn, row_factory):
        self._conn, self.row_factory = conn, row_factory

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, sql, params=None):
        return self._conn.execute(sql, params)


class FakeConnection:
    """Answers each statement from ``script`` (SQL text -> rows) and records every call."""

    def __init__(self, script=None, *, fail_on=None):
        self.script = dict(script or {})
        self.fail_on = fail_on
        self.statements: list[tuple[str, dict | None]] = []
        self.read_only = None
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.closed = True
        return False

    def execute(self, sql, params=None):
        self.statements.append((sql, params))
        if self.fail_on is not None and sql == self.fail_on:
            raise psycopg.OperationalError(f"server said: {PLACEHOLDER} {CONNINFO}")
        return FakeResult(self.script.get(sql, []))

    def cursor(self, *, row_factory=None):
        return FakeCursor(self, row_factory)


class Connector:
    """A ``connect=`` replacement that returns one fake connection and records the conninfo."""

    def __init__(self, connection=None, *, error=None):
        self.connection, self.error, self.calls = connection, error, []

    def __call__(self, conninfo, **kwargs):
        self.calls.append((conninfo, kwargs))
        if self.error is not None:
            raise self.error
        return self.connection


@pytest.fixture(autouse=True)
def no_json_loader(monkeypatch):
    seen = []
    monkeypatch.setattr(repo, "configure_connection", seen.append)
    monkeypatch.setattr(retrieval, "configure_connection", seen.append)
    return seen


# --- configuration ----------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(ENVIRONMENT))
@pytest.mark.parametrize("blank", [None, "", "   "], ids=["absent", "empty", "blank"])
def test_a1_a_missing_or_blank_setting_is_named_without_any_value(name, blank):
    environ = {k: v for k, v in ENVIRONMENT.items() if k != name}
    if blank is not None:
        environ[name] = blank

    with pytest.raises(DatabaseConfigError) as raised:
        conninfo_from_env(environ)

    message = str(raised.value)
    assert name in message
    assert not any(value in message for value in ENVIRONMENT.values())


def test_a1_a_complete_environment_builds_a_conninfo_with_timeout_and_application_name():
    parts = conninfo_to_dict(conninfo_from_env(ENVIRONMENT))

    assert (parts["host"], parts["port"], parts["dbname"], parts["user"]) == (
        "db.invalid",
        "5999",
        "fac_double_db",
        "fac_double_user",
    )
    assert parts["password"] == PLACEHOLDER
    assert parts["connect_timeout"] == str(repo.CONNECT_TIMEOUT_SECONDS) == "5"
    assert parts["application_name"] == "financial-ai-copilot"


# --- application repository -------------------------------------------------------------------


def test_a2_get_assigned_reads_one_row_with_bound_parameters_in_a_read_only_connection(
    make_record, no_json_loader
):
    record = make_record(application_id="SYN-APP-0001")
    connection = FakeConnection({repo.SELECT_ASSIGNED_SQL: [(record.model_dump(mode="json"),)]})
    connector = Connector(connection)

    found = PostgresApplicationRepository(CONNINFO, connect=connector).get_assigned(
        "SYN-APP-0001", "ANL-DOUBLE"
    )

    assert found == record
    assert connection.read_only is True and connection.closed is True
    assert connection.statements == [
        (repo.SELECT_ASSIGNED_SQL, {"application_id": "SYN-APP-0001", "analyst_id": "ANL-DOUBLE"})
    ]
    assert no_json_loader == [connection]  # the exact-decimal JSON loader is installed
    assert connector.calls == [(CONNINFO, {})]


def test_a2_no_row_means_none_which_the_tool_reports_as_not_found_or_denied():
    connection = FakeConnection({repo.SELECT_ASSIGNED_SQL: []})

    result = PostgresApplicationRepository(CONNINFO, connect=Connector(connection)).get_assigned(
        "SYN-APP-0001", "ANL-DOUBLE"
    )

    assert result is None


@pytest.mark.parametrize("where", ["connect", "query"])
def test_a2_a_driver_failure_is_unavailable_never_none_and_reveals_nothing(where):
    if where == "connect":
        connector = Connector(error=psycopg.OperationalError(CONNINFO))
    else:
        connector = Connector(FakeConnection(fail_on=repo.SELECT_ASSIGNED_SQL))

    with pytest.raises(RepositoryUnavailableError) as raised:
        PostgresApplicationRepository(CONNINFO, connect=connector).get_assigned("SYN-APP-0001", "A")

    assert str(raised.value) == "application repository unavailable (OperationalError)"
    assert raised.value.__cause__ is None
    assert PLACEHOLDER not in str(raised.value)


def test_a2_a_stored_record_that_does_not_validate_is_a_data_error_without_its_content():
    corrupt = {"application_id": "SYN-APP-0001", "secret_note": PLACEHOLDER}
    connection = FakeConnection({repo.SELECT_ASSIGNED_SQL: [(corrupt,)]})

    with pytest.raises(RepositoryDataError) as raised:
        PostgresApplicationRepository(CONNINFO, connect=Connector(connection)).get_assigned(
            "SYN-APP-0001", "A"
        )

    assert PLACEHOLDER not in str(raised.value)
    assert not isinstance(raised.value, RepositoryUnavailableError)


class RecordingConnection:
    def __init__(self, results):
        self.results, self.statements = list(results), []

    def execute(self, sql, params):
        self.statements.append((sql, params))
        return FakeResult([self.results.pop(0)] if self.results[0] is not None else [])


def test_a3_upsert_counts_inserted_updated_and_unchanged_rows(make_record):
    records = [(make_record(application_id=f"SYN-APP-000{n}"), "ANL-DOUBLE") for n in (1, 2, 3)]
    connection = RecordingConnection([(True,), (False,), None])

    counts = upsert_assignments(connection, records)

    assert counts == {"inserted": 1, "updated": 1, "unchanged": 1}
    assert [params["application_id"] for _, params in connection.statements] == [
        "SYN-APP-0001",
        "SYN-APP-0002",
        "SYN-APP-0003",
    ]
    assert all(sql == repo.UPSERT_SQL for sql, _ in connection.statements)


@pytest.mark.parametrize(
    ("assignments", "error"),
    [
        ([({"application_id": "SYN-APP-0001"}, "ANL-DOUBLE")], TypeError),
        ([("record", "ANL-DOUBLE")], TypeError),
    ],
    ids=["plain-dict", "string"],
)
def test_a3_only_validated_records_can_be_stored(assignments, error):
    connection = RecordingConnection([])

    with pytest.raises(error):
        upsert_assignments(connection, assignments)

    assert connection.statements == []


@pytest.mark.parametrize("analyst", ["", "   ", None, 7])
def test_a3_an_assignment_needs_a_non_empty_analyst_and_writes_nothing(make_record, analyst):
    connection = RecordingConnection([])

    with pytest.raises(ValueError, match="assigned analyst_id must be non-empty"):
        upsert_assignments(connection, [(make_record(), analyst)])

    assert connection.statements == []


def test_a3_duplicate_application_ids_in_one_load_are_rejected_before_any_write(make_record):
    connection = RecordingConnection([])
    record = make_record(application_id="SYN-APP-0001")

    with pytest.raises(ValueError, match="duplicate application_id"):
        upsert_assignments(connection, [(record, "ANL-A"), (record, "ANL-B")])

    assert connection.statements == []


# --- regulatory retriever ---------------------------------------------------------------------


def _row(provision_id: str, rank: float | None = 0.5) -> dict:
    data = retrieved(provision_id).model_dump()
    data.pop("is_registry_summary")
    data.pop("is_verified_literal")
    return {**data, "rank": rank}


def test_a4_a_search_runs_count_then_search_then_excluded_and_binds_the_fixed_parameters():
    connection = FakeConnection(
        {
            retrieval.COUNT_TERMS_SQL: [(2,)],
            retrieval.SEARCH_SQL: [_row("PRV-SYN-E01", 0.1234567)],
            retrieval.EXCLUDED_MATCHES_SQL: [(3,)],
        }
    )
    connector = Connector(connection)

    outcome = PostgresRegulatoryRetriever(CONNINFO, connect=connector).search("capacidad de pago")

    assert [sql for sql, _ in connection.statements] == [
        retrieval.COUNT_TERMS_SQL,
        retrieval.SEARCH_SQL,
        retrieval.EXCLUDED_MATCHES_SQL,
    ]
    expected = {
        "query": "capacidad de pago",
        "reference_date": REGULATORY_REFERENCE_DATE,
        "limit": RESULT_LIMIT,
    }
    assert all(params == expected for _, params in connection.statements)
    assert connection.read_only is True and connection.closed is True
    assert outcome.query_status == "OK" and outcome.excluded_match_count == 3
    assert [r.provision_id for r in outcome.results] == ["PRV-SYN-E01"]
    assert outcome.results[0].rank == 0.123457  # rounded to six decimals


def test_a4_a_query_without_search_terms_stops_before_the_search_statement():
    connection = FakeConnection({retrieval.COUNT_TERMS_SQL: [(0,)]})

    outcome = PostgresRegulatoryRetriever(CONNINFO, connect=Connector(connection)).search("de la")

    assert outcome.query_status == "NO_SEARCH_TERMS" and outcome.results == ()
    assert [sql for sql, _ in connection.statements] == [retrieval.COUNT_TERMS_SQL]


@pytest.mark.parametrize("query", ["", "   ", "x\x00", "x" * 501, None, 5])
def test_a4_queries_that_fail_the_precheck_never_open_a_connection(query):
    connector = Connector(FakeConnection())

    PostgresRegulatoryRetriever(CONNINFO, connect=connector).search(query)

    assert connector.calls == []


@pytest.mark.parametrize("provision_id", ["", "PRV-", "prv-syn-e01", "PRV-SYN E01", None, 3])
def test_a4_identifiers_that_fail_the_precheck_never_open_a_connection(provision_id):
    connector = Connector(FakeConnection())

    outcome = PostgresRegulatoryRetriever(CONNINFO, connect=connector).get_by_provision_id(
        provision_id
    )

    assert outcome.query_status == "QUERY_INVALID" and connector.calls == []


def test_a4_a_lookup_that_finds_the_row_skips_the_excluded_count():
    connection = FakeConnection({retrieval.PROVISION_BY_ID_SQL: [_row("PRV-SYN-TMP-01", None)]})

    outcome = PostgresRegulatoryRetriever(
        CONNINFO, connect=Connector(connection)
    ).get_by_provision_id("PRV-SYN-TMP-01")

    assert [sql for sql, _ in connection.statements] == [retrieval.PROVISION_BY_ID_SQL]
    assert connection.statements[0][1] == {
        "provision_id": "PRV-SYN-TMP-01",
        "reference_date": REGULATORY_REFERENCE_DATE,
    }
    assert outcome.results[0].rank is None and outcome.excluded_match_count == 0


def test_a4_a_lookup_without_a_row_counts_the_excluded_one_and_an_absent_one_as_zero():
    present = FakeConnection(
        {retrieval.PROVISION_BY_ID_SQL: [], retrieval.EXCLUDED_BY_ID_SQL: [(1,)]}
    )
    absent = FakeConnection(
        {retrieval.PROVISION_BY_ID_SQL: [], retrieval.EXCLUDED_BY_ID_SQL: [(0,)]}
    )

    excluded = PostgresRegulatoryRetriever(CONNINFO, connect=Connector(present))
    missing = PostgresRegulatoryRetriever(CONNINFO, connect=Connector(absent))

    assert excluded.get_by_provision_id("PRV-SYN-X01").excluded_match_count == 1
    assert missing.get_by_provision_id("PRV-SYN-N99").excluded_match_count == 0
    assert [sql for sql, _ in present.statements] == [
        retrieval.PROVISION_BY_ID_SQL,
        retrieval.EXCLUDED_BY_ID_SQL,
    ]


@pytest.mark.parametrize("call", ["search", "lookup"])
@pytest.mark.parametrize("where", ["connect", "query"])
def test_a4_a_driver_failure_is_unavailable_not_empty_and_reveals_nothing(call, where):
    if where == "connect":
        connector = Connector(error=psycopg.OperationalError(CONNINFO))
    else:
        sql = retrieval.COUNT_TERMS_SQL if call == "search" else retrieval.PROVISION_BY_ID_SQL
        connector = Connector(FakeConnection(fail_on=sql))
    retriever = PostgresRegulatoryRetriever(CONNINFO, connect=connector)

    with pytest.raises(RetrievalUnavailableError) as raised:
        if call == "search":
            retriever.search("capacidad de pago")
        else:
            retriever.get_by_provision_id("PRV-SYN-TMP-01")

    assert str(raised.value) == "regulatory retrieval unavailable (OperationalError)"
    assert PLACEHOLDER not in str(raised.value) and raised.value.__cause__ is None


# --- conversion -------------------------------------------------------------------------------


def test_a5_the_conversion_keeps_none_rounds_the_rank_and_derives_the_content_flags():
    assert _to_provision(_row("PRV-SYN-E01", None)).rank is None
    assert _to_provision(_row("PRV-SYN-E01", 0.9999996)).rank == 1.0
    converted = _to_provision({**_row("PRV-SYN-E01"), "content_type": "registry_summary"})
    assert (converted.is_registry_summary, converted.is_verified_literal) == (True, False)


def test_a5_an_unexpected_column_is_rejected_so_schema_drift_is_noticed():
    with pytest.raises(ValueError):
        _to_provision({**_row("PRV-SYN-E01"), "surprise_column": "x"})


def test_a5_the_dictionary_row_factory_is_what_the_queries_use():
    connection = FakeConnection({retrieval.PROVISION_BY_ID_SQL: [_row("PRV-SYN-E01", None)]})
    seen = []
    original = connection.cursor
    connection.cursor = lambda **kwargs: (seen.append(kwargs), original(**kwargs))[1]

    PostgresRegulatoryRetriever(CONNINFO, connect=Connector(connection)).get_by_provision_id(
        "PRV-SYN-E01"
    )

    assert seen == [{"row_factory": dict_row}]


# --- statically: the read side never writes ---------------------------------------------------


def test_a5_the_application_read_query_and_the_five_retrieval_queries_are_read_only():
    forbidden = re.compile(r"\b(INSERT|UPDATE|DELETE|TRUNCATE|DROP|ALTER|CREATE)\b", re.IGNORECASE)
    reads = (
        repo.SELECT_ASSIGNED_SQL,
        retrieval.COUNT_TERMS_SQL,
        retrieval.SEARCH_SQL,
        retrieval.EXCLUDED_MATCHES_SQL,
        retrieval.PROVISION_BY_ID_SQL,
        retrieval.EXCLUDED_BY_ID_SQL,
    )

    assert not any(forbidden.search(sql) for sql in reads)
    assert all("%(" in sql for sql in reads)  # every value is a bound parameter
