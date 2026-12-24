"""The ledger of paid calls on a real, ISOLATED PostgreSQL 17 with pgvector: one paid operation at
a time, open charges, reconciliation, authorised repetition, runs that cannot be closed, dead
processes and lost connections. SYNTHETIC data.

Everything goes through the command line, with the real SDK over an in-memory transport: no Cohere
call, and no control is replaced. TEST runs over the DEV cases: no TEST query is read, and only the
gates of TEST that are not about charges (clean tree, previous DEV) are skipped.
"""

import json
import os
import subprocess
import sys
import threading
import uuid
from pathlib import Path

import httpx
import psycopg
import pytest

import pg_regulatory_support as support
from financial_ai_copilot.ingestion import store as ingestion_store
from financial_ai_copilot.retrieval import __main__ as cli
from financial_ai_copilot.retrieval import evaluation, ledger, providers, store
from pg_isolation import clear_working_settings, verify_isolated_server
from v2_retrieval_support import (
    CohereDouble,
    advisory_locks,
    config,
    reset_database,
    terminate_backend,
    wait_for_no_advisory_locks,
    wait_until,
)

CONNINFO = support.database_url()
if CONNINFO is None:
    pytest.skip(
        "TEST_DATABASE_URL not set: these tests need the isolated test database",
        allow_module_level=True,
    )

CONFIG = config()
PAID = ["--allow-paid-api", "--allow-synthetic-data-egress"]
RUNS = "v2_ingestion.retrieval_runs"
DEV_CALLS = 48  # 36 query embeddings and 12 rerankings
LEXICAL_CASES = 12  # strategy A runs first and calls nobody


class Double(CohereDouble):
    """``at[(kind, n)]``: what happens while the nth request of a kind is answered. An action
    returns the response to give instead of the ordinary one, or None."""

    def __init__(self, at: dict | None = None) -> None:
        super().__init__()
        self.at = at or {}

    def handle(self, request):
        kind = request.url.path.rsplit("/", 1)[-1]
        number = 1 + sum(path.endswith(kind) for path, _ in self.requests)
        response = super().handle(request)
        action = self.at.get((kind, number))
        return (action(response) if action else None) or response


def unbilled(response):
    body = json.loads(response.content)
    del body["meta"]
    return httpx.Response(200, json=body)


def factory_of(double: Double, factory=providers.cohere_client):
    """The real client factory, with a synthetic key and the transport of the double."""

    def cohere_client(*, authorized, **options):
        return factory(
            authorized=authorized,
            environ={providers.API_KEY_VARIABLE: "synthetic-test-key"},
            httpx_client=httpx.Client(transport=httpx.MockTransport(double.handle)),
            **options,
        )

    return cohere_client


def _connect() -> psycopg.Connection:
    return psycopg.connect(CONNINFO, autocommit=True)


def _execute(statement: str, *params) -> None:
    with _connect() as conn:
        conn.execute(statement, params or None)


def _all(statement: str, *params) -> list[tuple]:
    with _connect() as conn:
        return conn.execute(statement, params or None).fetchall()


def _runs(run_type: str = "EVALUATE") -> list[tuple]:
    """(run_id, status, config, outcome), the oldest first."""
    return _all(
        f"SELECT run_id::text, status, config, outcome FROM {RUNS} WHERE run_type = %s "
        "ORDER BY started_at, run_id",
        run_type,
    )


def _reconciliations() -> list[tuple]:
    return [run for run in _runs("EMBED") if run[2].get("operation") == "RECONCILE"]


def _refuse_updates(condition: str) -> None:
    _execute(
        "CREATE FUNCTION v2_ingestion.refuse() RETURNS trigger LANGUAGE plpgsql AS "
        "$$ BEGIN RAISE EXCEPTION 'synthetic refusal'; END $$"
    )
    _execute(
        f"CREATE TRIGGER refuse BEFORE UPDATE ON {RUNS} FOR EACH ROW WHEN ({condition}) "
        "EXECUTE FUNCTION v2_ingestion.refuse()"
    )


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
    _execute("DROP SCHEMA IF EXISTS v2_ingestion CASCADE")


@pytest.fixture
def paid(database, monkeypatch, tmp_path):
    """The canonical corpus embedded by ``embed`` through the double, and a way to run commands."""
    clear_working_settings(monkeypatch, CONNINFO)
    monkeypatch.delenv(providers.ENDPOINT_VARIABLE, raising=False)
    monkeypatch.delenv(cli.ANALYST_VARIABLE, raising=False)
    reset_database(CONNINFO, None)
    with _connect() as conn:
        store.build_index(conn, CONFIG)
    factory = providers.cohere_client

    class Paid:
        output = tmp_path

        def use(self, double: Double) -> Double:
            monkeypatch.setattr(providers, "cohere_client", factory_of(double, factory))
            return double

        def evaluate(self, *arguments: str, command: str = "evaluate-dev") -> int:
            return cli.main([command, *PAID, "--output", str(tmp_path), *arguments])

        def as_test(self) -> None:
            load = evaluation.load_cases
            monkeypatch.setattr(evaluation, "load_cases", lambda name: load("dev"))
            monkeypatch.setattr(cli, "_check_test_gates", lambda *_: None)

    paid = Paid()
    paid.use(Double())
    assert cli.main(["embed", *PAID]) == 0
    return paid


def _listing() -> str:
    """The digest that ``reconcile`` shows now."""
    with _connect() as conn:
        return ledger.listing_digest(store.open_charges(conn))


def _reconcile(*run_ids: str, listing: str = "") -> int:
    """``listing``: of an earlier look; by default, of the look that was just taken."""
    named = [part for run_id in run_ids for part in ("--run", run_id)]
    confirmed = ["--listing", listing or _listing(), "--reason", "synthetic: usage checked"]
    return cli.main(["reconcile", *named, *confirmed, "--confirm"])


def _again(run_id: str) -> list[str]:
    return ["--repeat-of", run_id, "--reason", "synthetic"]


def _environment() -> dict:
    """Of a child process of these tests: this database, and these modules to import."""
    paths = [str(Path(__file__).parent), str(Path(__file__).parents[1])]
    paths.append(os.environ.get("PYTHONPATH", ""))
    return {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, paths))}


def _dev_stopped_with_an_unknown_bill(paid) -> str:
    paid.use(Double({("embed", 2): unbilled}))
    assert paid.evaluate() == 3
    [(run_id, status, _, _)] = _runs()
    assert status == "FAILED"
    return run_id


# --------------------------------------------------------------------------- one at a time


def test_two_dev_evaluations_in_two_sessions_send_the_calls_of_one(paid, capsys):
    other, seen = Double(), []

    def meanwhile(response):
        seen.append(advisory_locks(CONNINFO))
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(providers, "cohere_client", factory_of(other))
            seen.append(paid.evaluate())  # its own connection: another session
            seen.append(cli.main(["embed", *PAID]))

    double = paid.use(Double({("embed", 1): meanwhile}))

    assert paid.evaluate() == 0

    assert seen == [1, 3, 3] and other.requests == []
    assert capsys.readouterr().err.count("another paid operation") == 2  # the lock, both times
    assert len(double.requests) == DEV_CALLS and len(_runs()) == 1
    wait_for_no_advisory_locks(CONNINFO)


# --------------------------------------------------------------------------- a dead process


_KILLED = """
import os, sys

import test_postgres_v2_ledger as tests

double = tests.Double({("embed", 3): lambda response: os._exit(9)})
tests.providers.cohere_client = tests.factory_of(double)
tests.cli.main(["evaluate-dev", *tests.PAID, "--output", sys.argv[1]])
"""


def test_a_dev_killed_midway_stays_open_until_reconciled_and_authorised(paid, tmp_path, capsys):
    done = subprocess.run(
        [sys.executable, "-B", "-c", _KILLED, str(tmp_path)],
        env=_environment(),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 9, done.stderr
    wait_for_no_advisory_locks(CONNINFO)  # until the server notices, the lock is still taken
    [(killed, status, _, outcome)] = _runs()
    assert status == "RUNNING" and len(outcome["cases"]) == LEXICAL_CASES + 2
    assert [c["status"] for c in outcome["open_calls"]] == ["IN_FLIGHT"]
    double = paid.use(Double())

    assert paid.evaluate() == 3
    assert paid.evaluate("--repeat-of", killed, "--reason", "killed") == 3
    assert cli.main(["reconcile"]) == 0
    assert f"{killed}: DEV RUNNING, 1 llamadas sin conciliar" in capsys.readouterr().out
    assert _reconcile(killed) == 0
    assert paid.evaluate() == 3 and double.requests == []  # reconciled is not authorised
    assert paid.evaluate("--repeat-of", killed, "--reason", "killed") == 0

    assert len(double.requests) == DEV_CALLS
    assert _runs()[0][1::2] == ("RUNNING", outcome)  # the killed run, as it was left


# --------------------------------------------------------------------------- reconciliation


def test_a_reconciliation_is_a_run_of_its_own_and_changes_no_other(paid):
    stopped = _dev_stopped_with_an_unknown_bill(paid)
    original = _runs()

    assert _reconcile(stopped) == 0

    [(_, status, settings, outcome)] = _reconciliations()
    assert status == "SUCCEEDED" and settings["reason"] == "synthetic: usage checked"
    assert [r["kind"] for r in outcome["reconciled_runs"]] == ["DEV"]
    assert len(outcome["calls"]) == 1 and outcome["calls"][0].startswith(stopped)
    assert _runs() == original
    assert _reconcile(stopped) == 3 and len(_reconciliations()) == 1


def test_a_reconciliation_is_refused_while_the_lock_is_taken(paid, capsys):
    stopped = _dev_stopped_with_an_unknown_bill(paid)
    with _connect() as other:
        other.execute("SELECT pg_advisory_lock(hashtextextended('fac-paid-calls/1', 0))")

        assert _reconcile(stopped) == 3

        assert "another paid operation" in capsys.readouterr().err
        # Released here, and not by closing the connection, which the server notices later.
        unlock = "SELECT pg_advisory_unlock(hashtextextended('fac-paid-calls/1', 0))"
        assert other.execute(unlock).fetchone()[0]

    assert _reconciliations() == []
    assert _reconcile(stopped) == 0


def test_the_run_that_is_sending_cannot_be_reconciled(paid, capsys):
    codes = []

    def meanwhile(response):
        codes.append(_reconcile(_runs()[0][0]))

    paid.use(Double({("embed", 1): meanwhile}))

    assert paid.evaluate() == 0

    assert codes == [3] and _reconciliations() == []
    assert "another paid operation" in capsys.readouterr().err


def test_a_reconciliation_that_cannot_be_saved_closes_nothing(paid):
    stopped = _dev_stopped_with_an_unknown_bill(paid)
    _refuse_updates("NEW.status = 'SUCCEEDED' AND NEW.config ? 'operation'")

    assert _reconcile(stopped) == 2

    assert [run[1] for run in _reconciliations()] == ["RUNNING"]  # it never succeeded
    double = paid.use(Double())
    assert paid.evaluate() == 3 and double.requests == []


def test_an_unknown_bill_holds_dev_embed_and_test(paid, capsys):
    _dev_stopped_with_an_unknown_bill(paid)
    double = paid.use(Double())
    paid.as_test()
    capsys.readouterr()

    assert paid.evaluate() == 3
    assert paid.evaluate(command="compare-test") == 3
    _execute("DELETE FROM v2_ingestion.retrieval_embeddings")  # now embed has texts to send
    assert cli.main(["embed", *PAID]) == 3

    assert double.requests == []
    assert capsys.readouterr().err.count("calls of unknown billing that are not reconciled") == 3


# --------------------------------------------------------------------------- repetition


def test_an_authorisation_to_repeat_serves_once(paid):
    double = paid.use(Double())
    assert paid.evaluate() == 0
    [(first, _, _, _)] = _runs()
    again = ["--repeat-of", first, "--reason", "synthetic"]

    assert paid.evaluate() == 3
    assert paid.evaluate(*again) == 0
    assert paid.evaluate(*again) == 3

    assert len(double.requests) == 2 * DEV_CALLS
    _, (_, status, settings, _) = _runs()
    assert status == "SUCCEEDED" and settings["attempt"]["repeat_of"] == first


def test_compare_test_stops_at_a_failure_and_is_repeated_only_on_authorisation(paid):
    paid.as_test()
    failing = paid.use(Double({("embed", 2): lambda response: httpx.Response(500, json={})}))

    assert paid.evaluate(command="compare-test") == 3

    assert len(failing.requests) == 2
    [(first, status, settings, outcome)] = _runs()
    assert status == "FAILED" and settings["set"] == "test" and "strategies" not in outcome
    double = paid.use(Double())
    again = ["--repeat-of", first, "--reason", "synthetic"]
    assert paid.evaluate(*again, command="compare-test") == 3  # its failed call is open
    assert _reconcile(first) == 0
    assert paid.evaluate(command="compare-test") == 3 and double.requests == []
    assert paid.evaluate(*again, command="compare-test") == 0


# --------------------------------------------------------------------------- what is on record


def test_each_call_is_committed_before_it_is_sent_and_after_it_is_answered(paid):
    seen = []

    def look(response):
        seen.append(_runs()[0][3])  # committed: another session reads it

    paid.use(Double({("embed", 1): look, ("embed", 2): look}))

    assert paid.evaluate() == 0

    first, second = seen
    assert [c["status"] for c in first["open_calls"]] == ["IN_FLIGHT"]
    assert len(first["cases"]) == LEXICAL_CASES
    answered = second["cases"][LEXICAL_CASES]["provider_calls"]
    assert [c["status"] for c in answered] == ["SUCCEEDED"]
    assert [c["status"] for c in second["open_calls"]] == ["IN_FLIGHT"]


def test_a_dev_that_cannot_be_closed_as_succeeded_says_what_it_sent(paid, capsys):
    _refuse_updates("NEW.status = 'SUCCEEDED' AND NEW.run_type = 'EVALUATE'")
    double = paid.use(Double())
    capsys.readouterr()

    assert paid.evaluate() == 2

    error = capsys.readouterr().err
    [(run_id, status, _, outcome)] = _runs()
    assert status == "RUNNING" and len(double.requests) == DEV_CALLS
    assert f"run {run_id} (DEV): 48 provider calls sent" in error
    assert "persisted status: RUNNING" in error and "synthetic-test-key" not in error
    assert outcome["unverified_report"] and not list(paid.output.glob("dev-*"))
    assert paid.evaluate() == 3 and len(double.requests) == DEV_CALLS  # nothing on its own


def test_without_its_connection_a_dev_sends_nothing_more_and_stays_open(paid, monkeypatch, capsys):
    opened, connect = [], cli._connect

    def remember():
        opened.append(connect())
        return opened[-1]

    def lose(response):
        terminate_backend(CONNINFO, opened[-1].info.backend_pid)

    monkeypatch.setattr(cli, "_connect", remember)
    double = paid.use(Double({("embed", 3): lose}))
    capsys.readouterr()

    assert paid.evaluate() == 2

    error = capsys.readouterr().err
    [(run_id, status, _, outcome)] = _runs()
    assert len(double.requests) == 3 and status == "RUNNING"
    assert [c["status"] for c in outcome["open_calls"]] == ["IN_FLIGHT"]  # its answer was lost
    assert f"run {run_id} (DEV): 3 provider calls sent" in error
    assert "persisted status: unknown" in error
    assert paid.evaluate() == 3 and len(double.requests) == 3
    assert _reconcile(run_id) == 0


# --------------------------------------------------------------------------- the listing


def test_a_listing_covers_what_was_looked_at_or_nothing(paid):
    """A call listed while it was in flight, and another one open by the time of the
    confirmation."""
    seen = []

    def look(response):
        seen.append(_listing())  # the call of the first case is in flight

    paid.use(Double({("embed", 1): look, ("embed", 2): unbilled}))
    assert paid.evaluate() == 3
    [(stopped, _, _, _)] = _runs()

    assert _reconcile(stopped, listing=seen[0]) == 3

    assert _reconciliations() == []
    now = _listing()
    assert now != seen[0] and _reconcile(stopped, listing=now) == 0
    [(_, _, settings, outcome)] = _reconciliations()
    assert settings["listing_sha256"] == now and len(outcome["calls"]) == 1
    assert _reconcile(stopped, listing=now) == 3 and len(_reconciliations()) == 1


# --------------------------------------------------------------------------- once, by any clock


_HOLDS_A_REPETITION = """
import sys
from pathlib import Path

import test_postgres_v2_ledger as tests

output, first, ready, go = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])


def wait(response):
    ready.touch()
    tests.wait_until(go.exists, "the test to let this process go on", 120)


double = tests.Double({("embed", 1): wait})
tests.providers.cohere_client = tests.factory_of(double)
code = tests.cli.main(["evaluate-dev", *tests.PAID, "--output", output, *tests._again(first)])
print("sent", len(double.requests))
sys.exit(code)
"""


def test_two_processes_consume_an_authorisation_once(paid, tmp_path, capsys):
    paid.use(Double())
    assert paid.evaluate() == 0
    [(first, _, _, _)] = _runs()
    ready, go = tmp_path / "ready", tmp_path / "go"
    arguments = [str(tmp_path), first, str(ready), str(go)]
    child = subprocess.Popen(
        [sys.executable, "-B", "-c", _HOLDS_A_REPETITION, *arguments],
        env=_environment(),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    double = paid.use(Double())
    try:
        wait_until(lambda: ready.exists() or child.poll() is not None, "the other process")
        assert ready.exists(), child.communicate(timeout=60)[1]
        capsys.readouterr()

        assert paid.evaluate(*_again(first)) == 3  # while the other one is sending

        assert "another paid operation" in capsys.readouterr().err
        go.touch()
        output, errors = child.communicate(timeout=120)
    finally:
        if child.poll() is None:
            child.kill()
            child.communicate(timeout=60)
    assert child.returncode == 0 and f"sent {DEV_CALLS}" in output, errors
    wait_for_no_advisory_locks(CONNINFO)

    assert paid.evaluate(*_again(first)) == 3  # and after it

    assert "already consumed" in capsys.readouterr().err
    assert double.requests == [] and len(_runs()) == 2


def test_the_primary_key_refuses_a_second_consumption_without_any_lock(paid):
    """Two sessions insert the run that consumes one authorisation: the second waits for the
    first to commit, and is refused."""
    single_use = ledger.repetition_run_id(str(uuid.uuid4()))
    refused: list[BaseException] = []
    with psycopg.connect(CONNINFO) as first, _connect() as second:
        second.execute("SET statement_timeout = '60s'")

        def consume():
            try:
                store.start_run(second, "EVALUATE", None, {"set": "dev"}, single_use)
            except BaseException as exc:
                refused.append(exc)

        store.start_run(first, "EVALUATE", None, {"set": "dev"}, single_use)  # not committed
        other = threading.Thread(target=consume)
        other.start()
        waiting = "SELECT 1 FROM pg_stat_activity WHERE pid = %s AND wait_event_type = 'Lock'"
        wait_until(
            lambda: _all(waiting, second.info.backend_pid) or not other.is_alive(),
            "the second insert to wait for the first",
        )
        assert other.is_alive() and not refused
        first.commit()
        other.join(timeout=90)
        assert not other.is_alive()

    assert [type(exc) for exc in refused] == [ledger.RepeatedEvaluationError]
    assert [run[0] for run in _runs()] == [single_use]


def test_an_authorisation_is_not_given_back_by_the_dates_of_the_runs(paid):
    """The clock of the server cannot be moved here: what it would have written is."""
    double = paid.use(Double())
    assert paid.evaluate() == 0
    [(first, _, _, _)] = _runs()
    assert paid.evaluate(*_again(first)) == 0
    consumer = ledger.repetition_run_id(first)
    date = f"UPDATE {RUNS} SET started_at = %s WHERE run_id = %s"
    for of_first, of_consumer in (("2100-01-01", "2000-01-01"), ("2000-01-01", "2100-01-01")):
        _execute(date, of_first, first)
        _execute(date, of_consumer, consumer)

        assert paid.evaluate(*_again(first)) == 3

    assert len(double.requests) == 2 * DEV_CALLS and len(_runs()) == 2
    _execute(date, "1990-01-01", consumer)
    assert paid.evaluate(*_again(consumer)) == 0


_DIES_BEFORE_SENDING = """
import os, sys

import test_postgres_v2_ledger as tests

double = tests.Double()
tests.providers.cohere_client = tests.factory_of(double)
tests.cli._run_cases = lambda *given: os._exit(9)  # the run is written, nothing is sent
tests.cli.main(["evaluate-dev", *tests.PAID, "--output", sys.argv[1], *tests._again(sys.argv[2])])
"""


def test_a_process_that_dies_after_consuming_does_not_give_it_back(paid, tmp_path):
    paid.use(Double())
    assert paid.evaluate() == 0
    [(first, _, _, _)] = _runs()

    done = subprocess.run(
        [sys.executable, "-B", "-c", _DIES_BEFORE_SENDING, str(tmp_path), first],
        env=_environment(),
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert done.returncode == 9, done.stderr
    wait_for_no_advisory_locks(CONNINFO)
    consumer = ledger.repetition_run_id(first)
    assert {run[0]: run[1] for run in _runs()}[consumer] == "RUNNING"
    double = paid.use(Double())
    assert paid.evaluate(*_again(first)) == 3 and double.requests == []
    assert paid.evaluate(*_again(consumer)) == 0 and len(double.requests) == DEV_CALLS


# --------------------------------------------------------------------------- the attempts


def test_the_report_of_a_repeated_test_tells_of_the_attempts_before_it(paid):
    paid.as_test()
    paid.use(Double({("embed", 2): lambda response: httpx.Response(500, json={})}))
    assert paid.evaluate(command="compare-test") == 3
    [(first, _, _, _)] = _runs()
    assert _reconcile(first) == 0
    paid.use(Double())
    assert paid.evaluate(*_again(first), command="compare-test") == 0
    second = ledger.repetition_run_id(first)
    for path in paid.output.iterdir():
        path.unlink()

    assert cli.main(["report", "--set", "test", "--output", str(paid.output)]) == 0

    [data] = paid.output.glob("*.json")
    history = json.loads(data.read_text("utf-8"))["attempt_history"]
    assert (history["run_id"], history["original_run_id"]) == (second, first)
    assert [(a["number"], a["status"], a["sent_calls"]) for a in history["attempts"]] == [
        (1, "FAILED", 2),
        (2, "SUCCEEDED", DEV_CALLS),
    ]
    assert history["attempts"][1]["reason"] == "synthetic"
    text = data.with_suffix(".md").read_text("utf-8")
    assert f"Repetición autorizada de `{first}`" in text
    stored = {run[0]: run[3] for run in _runs()}
    assert "attempt_history" not in stored[second]
