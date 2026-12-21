"""Integration tests against a real, ISOLATED PostgreSQL instance.

They run only when ``TEST_DATABASE_URL`` points to an independent test database (a throwaway
cluster started with ``cluster_name=fac_isolated_test``; see ``tests/pg_isolation.py`` and
``docs/GROUNDING_AND_ABSTENTION_POLICY.md``). They never use the ``POSTGRES_*`` settings of
``.env`` nor the working database: without ``TEST_DATABASE_URL`` the module is skipped, and a
target that is not provably the isolated test database is an explicit failure.

Safety: the tests write only synthetic data to the isolated database: the demo records (idempotent)
and the reserved identifiers in ``TEST_IDS``, which they delete afterwards.
"""

import os

import psycopg
import pytest
from psycopg.conninfo import conninfo_to_dict, make_conninfo
from psycopg.types.json import Jsonb

import pg_isolation
from financial_ai_copilot import agent_demo, postgres_agent_demo
from financial_ai_copilot.agent import (
    build_agent_graph,
    build_agent_graph_for_repository,
    run_agent,
)
from financial_ai_copilot.db_setup import apply_schema
from financial_ai_copilot.domain.models import ApplicationRecord
from financial_ai_copilot.postgres_repository import (
    PostgresApplicationRepository,
    RepositoryUnavailableError,
    upsert_assignments,
)
from financial_ai_copilot.seed_demo import seed
from financial_ai_copilot.synthetic_data import (
    DEMO_ANALYST_ID,
    OTHER_ANALYST_ID,
    build_demo_repository,
    demo_assignments,
)
from financial_ai_copilot.tools import AnalystContext, CreditTools, ToolStatus
from pg_isolation import TEST_URL_VARIABLE, clear_working_settings, verify_isolated_server

if not os.environ.get(TEST_URL_VARIABLE):
    pytest.skip(
        f"{TEST_URL_VARIABLE} not set: these tests write to the database and run only against an "
        "isolated test database (never the working one)",
        allow_module_level=True,
    )
CONNINFO = os.environ[TEST_URL_VARIABLE]

TEST_IDS = tuple(f"SYN-APP-98{n:02d}" for n in range(1, 6))
DEMO_IDS = tuple(record.application_id for record, _ in demo_assignments())
ANALYST_A = "ANL-TEST-A"
ANALYST_B = "ANL-TEST-B"


def _delete_test_rows() -> None:
    with psycopg.connect(CONNINFO) as conn:
        conn.execute("DELETE FROM applications WHERE application_id = ANY(%s)", (list(TEST_IDS),))


@pytest.fixture(scope="module", autouse=True)
def database():
    verify_isolated_server(CONNINFO)  # explicit failure when the target is not the isolated DB
    patch = pytest.MonkeyPatch()
    clear_working_settings(patch, CONNINFO)  # main() functions read POSTGRES_*: the test DB's
    assert not set(TEST_IDS) & {*DEMO_IDS, "SYN-APP-9999"}
    with psycopg.connect(CONNINFO) as conn:
        apply_schema(conn)
        seed(conn)
    _delete_test_rows()
    yield
    _delete_test_rows()
    patch.undo()


@pytest.fixture
def clean():
    _delete_test_rows()
    yield
    _delete_test_rows()


def store(record: ApplicationRecord, analyst_id: str) -> dict[str, int]:
    with psycopg.connect(CONNINFO) as conn, conn.transaction():
        return upsert_assignments(conn, [(record, analyst_id)])


def fetch_row(application_id: str):
    with psycopg.connect(CONNINFO) as conn:
        return conn.execute(
            "SELECT assigned_analyst_id, jsonb_typeof(record_data), record_data, created_at, "
            "updated_at FROM applications WHERE application_id = %s",
            (application_id,),
        ).fetchone()


def conninfo_with(**changes) -> str:
    return make_conninfo(CONNINFO, **changes)


# --- storage ----------------------------------------------------------------------------------


def test_records_persist_across_independent_connections(clean, make_record):
    record = make_record(application_id="SYN-APP-9801")

    assert store(record, ANALYST_A) == {"inserted": 1, "updated": 0, "unchanged": 0}
    retrieved = PostgresApplicationRepository(CONNINFO).get_assigned("SYN-APP-9801", ANALYST_A)

    assert retrieved == record
    analyst, json_type, data, created_at, updated_at = fetch_row("SYN-APP-9801")
    assert (analyst, json_type) == (ANALYST_A, "object")
    assert "assigned_analyst_id" not in data
    assert created_at == updated_at


def test_reassignment_updates_the_row_and_moves_access(clean, make_record):
    record = make_record(application_id="SYN-APP-9802")
    store(record, ANALYST_A)
    repo = PostgresApplicationRepository(CONNINFO)

    assert store(record, ANALYST_B) == {"inserted": 0, "updated": 1, "unchanged": 0}
    assert store(record, ANALYST_B) == {"inserted": 0, "updated": 0, "unchanged": 1}
    assert repo.get_assigned("SYN-APP-9802", ANALYST_A) is None
    assert repo.get_assigned("SYN-APP-9802", ANALYST_B) == record
    _, _, _, created_at, updated_at = fetch_row("SYN-APP-9802")
    assert updated_at > created_at


def test_missing_and_unassigned_records_are_indistinguishable(clean, make_record):
    store(make_record(application_id="SYN-APP-9803"), ANALYST_A)
    repo = PostgresApplicationRepository(CONNINFO)
    tools = CreditTools(repo)
    context = AnalystContext(analyst_id=ANALYST_B)

    assert repo.get_assigned("SYN-APP-9803", ANALYST_B) is None
    assert repo.get_assigned("SYN-APP-9804", ANALYST_B) is None
    unassigned = tools.get_application_record({"application_id": "SYN-APP-9803"}, context=context)
    missing = tools.get_application_record({"application_id": "SYN-APP-9804"}, context=context)
    assert unassigned.status == ToolStatus.NOT_FOUND_OR_DENIED
    assert unassigned == missing
    assert unassigned.data is None and unassigned.errors == ()


def test_decimals_and_nulls_are_preserved(clean):
    source = next(r for r, _ in demo_assignments() if r.application_id == "SYN-APP-0003")
    data = source.model_dump()
    data["application_id"] = "SYN-APP-9804"
    data["proposed_loan"]["tea"] = "0.2200"
    record = ApplicationRecord.model_validate(data)
    store(record, ANALYST_A)

    retrieved = PostgresApplicationRepository(CONNINFO).get_assigned("SYN-APP-9804", ANALYST_A)

    assert retrieved == record
    assert str(retrieved.proposed_loan.tea) == "0.2200"
    assert retrieved.rcc_months[0].total_debt_pen is None
    assert retrieved.existing_obligations[1].monthly_installment_pen is None
    with psycopg.connect(CONNINFO) as conn:
        stored = conn.execute(
            "SELECT jsonb_typeof(record_data #> '{proposed_loan,tea}'), "
            "jsonb_typeof(record_data #> '{rcc_months,0,total_debt_pen}') "
            "FROM applications WHERE application_id = %s",
            ("SYN-APP-9804",),
        ).fetchone()
    assert stored == ("string", "null")


def test_json_numbers_are_read_back_as_exact_decimals(clean, make_record):
    payload = make_record(application_id="SYN-APP-9805").model_dump(mode="json")
    with psycopg.connect(CONNINFO) as conn:
        conn.execute(
            "INSERT INTO applications (application_id, assigned_analyst_id, record_data) "
            "VALUES (%s, %s, jsonb_set(%s, '{annual_sales_pen}', '12345678901234567.89'))",
            ("SYN-APP-9805", ANALYST_A, Jsonb(payload)),
        )

    retrieved = PostgresApplicationRepository(CONNINFO).get_assigned("SYN-APP-9805", ANALYST_A)

    assert str(retrieved.annual_sales_pen) == "12345678901234567.89"


# --- schema -----------------------------------------------------------------------------------


def _valid_payload(application_id: str) -> dict:
    record = next(r for r, _ in demo_assignments() if r.application_id == "SYN-APP-0001")
    return {**record.model_dump(mode="json"), "application_id": application_id}


# PostgreSQL reports the first failing CHECK in name order: a non-object JSON value also fails
# the identifier check, whose name sorts first, so either constraint is acceptable there.
NOT_AN_OBJECT = {"applications_record_data_id_matches", "applications_record_data_is_object"}


@pytest.mark.parametrize(
    ("application_id", "analyst_id", "record_data", "constraints"),
    [
        ("SYN-APP-9801", ANALYST_A, [], NOT_AN_OBJECT),
        ("SYN-APP-9801", ANALYST_A, "text", NOT_AN_OBJECT),
        ("SYN-APP-٩٨٠١", ANALYST_A, "VALID", {"applications_application_id_format"}),
        ("SYN-APP-9801\n", ANALYST_A, "VALID", {"applications_application_id_format"}),
        ("syn-app-9801", ANALYST_A, "VALID", {"applications_application_id_format"}),
        ("SYN-APP-9801", "   ", "VALID", {"applications_assigned_analyst_id_not_blank"}),
        ("SYN-APP-9801", ANALYST_A, {"x": 1}, {"applications_record_data_id_matches"}),
        ("SYN-APP-9801", ANALYST_A, "OTHER_ID", {"applications_record_data_id_matches"}),
        ("SYN-APP-9801", ANALYST_A, "WITH_ASSIGNMENT",
         {"applications_record_data_without_assignment"}),
    ],
)  # fmt: skip
def test_schema_rejects_invalid_rows(clean, application_id, analyst_id, record_data, constraints):
    if record_data == "VALID":
        record_data = _valid_payload(application_id)
    elif record_data == "OTHER_ID":
        record_data = _valid_payload("SYN-APP-9802")
    elif record_data == "WITH_ASSIGNMENT":
        record_data = {**_valid_payload(application_id), "assigned_analyst_id": ANALYST_A}

    with pytest.raises(psycopg.errors.CheckViolation) as raised:  # noqa: SIM117
        with psycopg.connect(CONNINFO) as conn:
            conn.execute(
                "INSERT INTO applications (application_id, assigned_analyst_id, record_data) "
                "VALUES (%s, %s, %s)",
                (application_id, analyst_id, Jsonb(record_data)),
            )
    assert raised.value.diag.constraint_name in constraints
    assert fetch_row(application_id) is None


def test_schema_is_idempotent_and_keeps_applications_without_pgvector():
    with psycopg.connect(CONNINFO) as conn:
        apply_schema(conn)
        apply_schema(conn)
        columns = [
            row[0]
            for row in conn.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_schema = current_schema() AND table_name = 'applications' "
                "ORDER BY ordinal_position"
            )
        ]
        indexes = [
            row[0]
            for row in conn.execute(
                "SELECT indexname FROM pg_indexes WHERE tablename = 'applications'"
            )
        ]
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = current_schema()"
            )
        }
        extensions = {row[0] for row in conn.execute("SELECT extname FROM pg_extension")}

    assert columns == [
        "application_id",
        "assigned_analyst_id",
        "record_data",
        "created_at",
        "updated_at",
    ]
    assert indexes == ["applications_pkey"]
    # The schema also holds documents and chunks (see the test_postgres_regulatory_* modules).
    assert tables == {"applications", "documents", "chunks"}
    assert "vector" not in extensions


# --- synthetic load ---------------------------------------------------------------------------


def test_seed_is_idempotent_and_keeps_the_assignments():
    def demo_rows():
        with psycopg.connect(CONNINFO) as conn:
            return conn.execute(
                "SELECT application_id, assigned_analyst_id, record_data, updated_at "
                "FROM applications WHERE application_id = ANY(%s) ORDER BY application_id",
                (list(DEMO_IDS),),
            ).fetchall()

    with psycopg.connect(CONNINFO) as conn:
        seed(conn)
    before = demo_rows()
    with psycopg.connect(CONNINFO) as conn:
        second = seed(conn)

    assert second == {"inserted": 0, "updated": 0, "unchanged": 4}
    assert demo_rows() == before
    expected = {r.application_id: (a, r.model_dump(mode="json")) for r, a in demo_assignments()}
    assert {row[0]: (row[1], row[2]) for row in before} == expected


# --- parameterised queries and failures -------------------------------------------------------


def test_injection_attempts_are_treated_as_plain_values():
    repo = PostgresApplicationRepository(CONNINFO)

    assert repo.get_assigned("SYN-APP-0001' OR '1'='1", DEMO_ANALYST_ID) is None
    assert repo.get_assigned("SYN-APP-0001", "x' OR '1'='1") is None
    assert repo.get_assigned("SYN-APP-0001'; DROP TABLE applications; --", DEMO_ANALYST_ID) is None
    assert repo.get_assigned("SYN-APP-0001", DEMO_ANALYST_ID) is not None


@pytest.mark.parametrize(
    "changes",
    [{"password": "wrong-password-for-the-test"}, {"port": "1"}, {"dbname": "fac_missing_db"}],
)
def test_connection_failures_raise_and_are_never_reported_as_denied(changes):
    repo = PostgresApplicationRepository(conninfo_with(**changes))
    context = AnalystContext(analyst_id=DEMO_ANALYST_ID)

    with pytest.raises(RepositoryUnavailableError) as raised:
        repo.get_assigned("SYN-APP-0001", DEMO_ANALYST_ID)
    message = str(raised.value)
    for secret in [*changes.values(), *conninfo_to_dict(CONNINFO).values()]:
        if len(secret) > 1:
            assert secret not in message
    with pytest.raises(RepositoryUnavailableError):
        CreditTools(repo).get_application_record(
            {"application_id": "SYN-APP-0001"}, context=context
        )


# --- LangGraph --------------------------------------------------------------------------------


def test_graph_over_postgres_answers_exactly_like_the_in_memory_graph():
    analyst = AnalystContext(analyst_id=DEMO_ANALYST_ID)
    postgres_graph = build_agent_graph_for_repository(PostgresApplicationRepository(CONNINFO))
    memory_graph = build_agent_graph(CreditTools(build_demo_repository()))

    for request in agent_demo.REQUESTS:
        over_postgres = run_agent(postgres_graph, request, analyst=analyst)
        in_memory = run_agent(memory_graph, request, analyst=analyst)
        assert over_postgres["trace"] == in_memory["trace"], request
        assert over_postgres["response"] == in_memory["response"], request
    other = AnalystContext(analyst_id=OTHER_ANALYST_ID)
    response = run_agent(postgres_graph, "Analiza SYN-APP-0004.", analyst=other)["response"]
    assert response["status"] == "COMPLETED"


def test_no_fallback_to_memory_when_postgres_fails():
    graph = build_agent_graph_for_repository(PostgresApplicationRepository(conninfo_with(port="1")))
    analyst = AnalystContext(analyst_id=DEMO_ANALYST_ID)

    with pytest.raises(RepositoryUnavailableError):
        run_agent(graph, "Analiza el expediente SYN-APP-0001.", analyst=analyst)


def test_postgres_demo_runs_end_to_end(capsys):
    assert postgres_agent_demo.main() == 0
    out = capsys.readouterr().out
    assert "MODELO SIMULADO" in out
    assert "4 de 4 expedientes de demostración cargados" in out
    assert "execute_tool: calculate_small_business_capacity_metrics -> OK" in out
    assert "NOT_FOUND_OR_DENIED" in out
    assert "responden igual: True" in out


def test_a_server_that_is_not_the_isolated_test_cluster_is_refused(monkeypatch):
    # An empty environment: inside this module POSTGRES_* already point at the test database.
    verify_isolated_server(CONNINFO, environ={})  # the real target passes
    monkeypatch.setattr(pg_isolation, "SENTINEL_CLUSTER_NAME", "some_other_cluster")

    with pytest.raises(pg_isolation.IsolationError, match="wrong cluster_name"):
        verify_isolated_server(CONNINFO, environ={})
