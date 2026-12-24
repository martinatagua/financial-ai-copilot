"""Billing evidence of ``embed``, the confirmed resend of unstored batches, the lock of one embed
per model and the client settings of the evaluations, on a real, ISOLATED PostgreSQL 17 with
pgvector. SYNTHETIC data.

No Cohere call: the real SDK talks to an in-memory transport, whose requests are what is counted.
Skipped on the plain postgres image, where there are no vectors.
"""

import json
import os
import signal
import subprocess
import sys
import uuid
from dataclasses import replace
from pathlib import Path

import httpx
import psycopg
import pytest

import pg_regulatory_support as support
from financial_ai_copilot.ingestion import store as ingestion_store
from financial_ai_copilot.retrieval import __main__ as cli
from financial_ai_copilot.retrieval import billing, evaluation, ledger, providers, store
from financial_ai_copilot.retrieval import vector_integrity as integrity
from financial_ai_copilot.retrieval.config import ConfigError
from financial_ai_copilot.retrieval.search import Retriever, Strategy
from pg_isolation import clear_working_settings, verify_isolated_server
from v2_retrieval_support import (
    CohereDouble,
    advisory_locks,
    cohere_embeddings,
    config,
    reset_database,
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
INDEX = CONFIG.chunking.index_id
# Three batches over the 50 units of the corpus: 20, 20 and 10.
SMALL = CONFIG.model_copy(
    update={"embedding": CONFIG.embedding.model_copy(update={"batch_size": 20})}
)
NOTHING = {
    "calls_with_reported_billing": 0,
    "calls_with_unknown_billing": 0,
    "provider_errors": 0,
    "billed_units": {},
}
RUNS = "v2_ingestion.retrieval_runs"
IN_FLIGHT = """'$.provider_calls[*] ? (@.status == "IN_FLIGHT")'"""


def _connect() -> psycopg.Connection:
    return psycopg.connect(CONNINFO, autocommit=True)


def _execute(statement: str) -> None:
    with _connect() as conn:
        conn.execute(statement)


def _all(statement: str, *params) -> list[tuple]:
    with _connect() as conn:
        return conn.execute(statement, params or None).fetchall()


def _vectors() -> int:
    return _all("SELECT count(*) FROM v2_ingestion.retrieval_embeddings")[0][0]


def _last_run(run_type: str = "EMBED") -> tuple:
    [row] = _all(
        f"SELECT status, config, outcome, run_id::text FROM {RUNS} "
        "WHERE run_type = %s ORDER BY started_at DESC LIMIT 1",
        run_type,
    )
    return row


def _figures(reported: int, unknown: int, errors: int = 0, tokens: int = 0) -> dict:
    return {
        "calls_with_reported_billing": reported,
        "calls_with_unknown_billing": unknown,
        "provider_errors": errors,
        "billed_units": {"embed": {"input_tokens": tokens}} if tokens else {},
    }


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
def unembedded(database):
    """The canonical corpus, built and without a single vector."""
    reset_database(CONNINFO, None)
    with _connect() as conn:
        store.build_index(conn, CONFIG)


@pytest.fixture
def command_line(monkeypatch):
    clear_working_settings(monkeypatch, CONNINFO)
    monkeypatch.delenv(providers.ENDPOINT_VARIABLE, raising=False)
    monkeypatch.delenv(cli.ANALYST_VARIABLE, raising=False)


# --------------------------------------------------------------------------- the transport


class Double(CohereDouble):
    """``at[n]``: what happens while the nth request of one kind is answered. An action returns
    the response to give instead of the ordinary one, or None."""

    def __init__(self):
        super().__init__()
        self.at: dict[tuple[str, int], object] = {}

    def handle(self, request):
        kind = request.url.path.rsplit("/", 1)[-1]
        number = 1 + sum(path.endswith(kind) for path, _ in self.requests)
        response = super().handle(request)
        action = self.at.get((kind, number))
        replaced = action(response) if action else None
        return response if replaced is None else replaced


def _meta(value):
    """The ordinary answer with another ``meta`` (``...``: none at all)."""

    def action(response):
        body = json.loads(response.content)
        del body["meta"]
        if value is not ...:
            body["meta"] = value
        return httpx.Response(200, content=json.dumps(body))

    return action


def _error(status: int, meta=None):
    body = {"message": "synthetic failure"} | ({"meta": meta} if meta else {})
    return lambda response: httpx.Response(status, json=body)


def _raise(exception: BaseException):
    def action(response):
        raise exception

    return action


def _embed(double: Double, **options) -> store.EmbedReport:
    options.setdefault("max_calls", None)  # these tests are about several batches
    with _connect() as conn:
        provider = cohere_embeddings(double.client(), SMALL)
        return store.embed_index(conn, SMALL, provider, **options)


def _identity():
    return integrity.identity_of("cohere", SMALL)


def _plan(*selection: str) -> store.ResendPlan:
    with _connect() as conn:
        return store.plan_resend(conn, SMALL, _identity(), selection)


def _confirmation(plan: store.ResendPlan, *selection: str) -> store.ResendConfirmation:
    return store.ResendConfirmation(plan.digest, plan.destination.target, "tester", selection)


def _resend(double: Double, confirmation: store.ResendConfirmation | None = None):
    return _embed(double, resend=confirmation or _confirmation(_plan()))


def _reconcile_open() -> None:
    """What the operator does after looking at the provider's usage: nothing new is embedded while
    a charge is open."""
    with _connect() as conn:
        if found := store.open_charges(conn):
            runs = tuple(run.run_id for run, _ in found)
            listing = ledger.listing_digest(found)
            store.reconcile(conn, runs, "synthetic: usage checked", "tester", listing)


def _calls(run_id: str) -> list[dict]:
    return _all(f"SELECT outcome -> 'provider_calls' FROM {RUNS} WHERE run_id = %s", run_id)[0][0]


def _runs() -> int:
    return _all(f"SELECT count(*) FROM {RUNS} WHERE run_type = 'EMBED'")[0][0]


def _sent_texts(double: Double) -> list[str]:
    return [text for _, body in double.requests for text in body["texts"]]


def _offline_client(monkeypatch, double: Double) -> None:
    """The real factory, with the key and the transport of the double: what the command line asks
    for is what the SDK client gets."""
    factory = providers.cohere_client

    def cohere_client(*, authorized, **options):
        return factory(
            authorized=authorized,
            environ={providers.API_KEY_VARIABLE: "synthetic-test-key"},
            httpx_client=httpx.Client(transport=httpx.MockTransport(double.handle)),
            **options,
        )

    monkeypatch.setattr(providers, "cohere_client", cohere_client)


PAID = ["--allow-paid-api", "--allow-synthetic-data-egress"]


# --------------------------------------------------------------------------- A, J


def test_each_batch_is_recorded_before_it_is_sent_and_after_it_is_answered(unembedded):
    double, seen = Double(), []

    def look(response):
        seen.append(_last_run())  # committed: another session reads it while the call is open

    double.at = {("embed", number): look for number in (1, 2, 3)}

    report = _embed(double)

    assert len(double.requests) == 3 and (report.created, report.calls) == (50, 3)
    for number, (status, _, outcome, _) in enumerate(seen, start=1):
        *before, current = outcome["provider_calls"]
        assert status == "RUNNING" and len(before) == number - 1
        assert all((c["status"], c["batch_state"]) == ("SUCCEEDED", "STORED") for c in before)
        assert (current["batch"], current["status"], current["sent"]) == (number, "IN_FLIGHT", True)
        assert (current["responded"], current["billed_units"], current["batch_state"]) == (
            None,
            {},
            "IN_FLIGHT",
        )
        assert outcome["billing"] == _figures(number - 1, 1, tokens=7 * (number - 1))

    status, settings, outcome, _ = _last_run()
    assert status == "SUCCEEDED"
    assert (settings["provider"], settings["model"]) == ("cohere", "embed-v5.0-pro")
    assert settings["sdk_client"] == {
        "max_retries": 0,
        "retry_policy": "none",
        "follow_redirects": False,
    }
    calls = outcome["provider_calls"]
    assert [c["batch"] for c in calls] == [1, 2, 3]  # one record per batch, never two
    assert [len(c["content_sha256"]) for c in calls] == [20, 20, 10]
    assert all(c["sent_at"] <= c["answered_at"] for c in calls)
    assert {c["response_id"] for c in calls} == {"embed-double"}
    assert outcome["billing"] == report.billing == _figures(3, 0, tokens=21)
    assert outcome["billed_units"] == report.billed_units == {"input_tokens": 21}
    stored = json.dumps(outcome, ensure_ascii=False)
    assert not any(text in stored for _, body in double.requests for text in body["texts"])


def test_a_simulated_embed_records_no_provider_call(unembedded):
    with _connect() as conn:
        report = store.embed_index(conn, SMALL, providers.SimulatedEmbeddings())

    status, settings, outcome, _ = _last_run()
    assert status == "SUCCEEDED" and report.created == 50 and settings["sdk_client"] is None
    assert outcome["billing"] == NOTHING and "provider_calls" not in outcome


# --------------------------------------------------------------------------- B, O


@pytest.mark.parametrize(
    "meta, unreadable",
    [
        (..., False),
        (None, False),
        ({"billed_units": None}, False),
        ({"billed_units": {}}, False),
        ({"billed_units": "abc"}, True),
        ({"billed_units": {"input_tokens": "x"}}, True),
        ({"billed_units": {"input_tokens": -1}}, True),
    ],
    ids=["absent", "meta-null", "units-null", "empty", "string", "text-value", "negative"],
)
def test_a_success_without_readable_units_stops_embed_and_its_vectors_are_kept(
    unembedded, meta, unreadable
):
    double = Double()
    double.at[("embed", 2)] = _meta(meta)

    with pytest.raises(billing.UnknownBillingError):
        _embed(double)

    status, _, outcome, _ = _last_run()
    second = outcome["provider_calls"][1]
    assert status == "FAILED" and outcome["error"] == "UnknownBillingError"
    assert len(double.requests) == 2 and _vectors() == 40  # the third batch is never sent
    assert (second["status"], second["responded"]) == ("SUCCEEDED", True)
    assert second["batch_state"] == "STORED"
    assert (second["billing_reported"], second["billed_units"]) == (False, {})
    assert second["units_unreadable"] is unreadable
    assert outcome["billing"] == _figures(1, 1, tokens=7)


# --------------------------------------------------------------------------- C to F


@pytest.mark.parametrize(
    "failure, responded, figures",
    [
        (_error(500), True, _figures(1, 1, 1, 7)),
        (_error(429), True, _figures(1, 1, 1, 7)),
        (_error(500, {"billed_units": {"input_tokens": 3}}), True, _figures(2, 0, 1, 10)),
        (_raise(httpx.ReadTimeout("synthetic")), False, _figures(1, 1, 1, 7)),
        (_raise(httpx.ConnectError("synthetic")), False, _figures(1, 1, 1, 7)),
    ],
    ids=["http-500", "http-429", "http-500-billed", "timeout", "connection"],
)
def test_a_failed_batch_is_recorded_and_is_not_sent_again_unasked(
    unembedded, failure, responded, figures
):
    double = Double()
    double.at[("embed", 2)] = failure

    with pytest.raises(providers.ProviderError):
        _embed(double)

    status, _, outcome, run_id = _last_run()
    first, second = outcome["provider_calls"]
    assert status == "FAILED" and len(double.requests) == 2  # no hidden attempt, no third batch
    assert (first["status"], first["batch_state"], _vectors()) == ("SUCCEEDED", "STORED", 20)
    assert (second["status"], second["sent"]) == ("FAILED", True)
    assert second["responded"] is responded and second["error"]
    assert (second["answered_at"] is not None) is responded and second["response_id"] is None
    known = second["billing_reported"]
    assert second["batch_state"] == f"BILLING_{'KNOWN' if known else 'UNKNOWN'}_NOT_STORED"
    assert outcome["billing"] == figures

    again = Double()
    with pytest.raises(store.UnreconciledCallsError, match=f"{run_id}:2"):
        _embed(again)
    assert again.requests == [] and _last_run()[0] == "FAILED"
    assert _last_run()[2]["unreconciled"][0]["ref"] == f"{run_id}:2"

    resent = _resend(again)
    assert (resent.created, resent.missing) == (20, 10)  # the reviewed batch and nothing else
    _reconcile_open()  # the first attempt of the resent batch is still of unknown billing
    assert _embed(again).created == 10 and len(again.requests) == 2 and _vectors() == 50
    assert _calls(run_id) == [first, second]  # the history is not rewritten


def test_an_interrupted_embed_keeps_the_units_already_reported(unembedded):
    double = Double()
    double.at[("embed", 2)] = _raise(KeyboardInterrupt())

    with pytest.raises(KeyboardInterrupt):
        _embed(double)

    status, _, outcome, _ = _last_run()
    assert status == "FAILED" and outcome["error"] == "KeyboardInterrupt"
    assert [c["status"] for c in outcome["provider_calls"]] == ["SUCCEEDED", "INTERRUPTED"]
    assert outcome["billing"] == _figures(1, 1, tokens=7)
    assert outcome["provider_calls"][1]["batch_state"] == "BILLING_UNKNOWN_NOT_STORED"
    with pytest.raises(store.UnreconciledCallsError, match="BILLING_UNKNOWN_NOT_STORED"):
        _embed(Double())


# --------------------------------------------------------------------------- G, P


_KILLED = """
import os, signal

import test_postgres_v2_embed_billing as tests

double = tests.Double()
double.at[("embed", 2)] = lambda response: os.kill(os.getpid(), signal.SIGKILL)
tests._embed(double)
"""


def test_a_killed_embed_leaves_the_batch_in_flight_and_does_not_send_it_again(unembedded):
    paths = [str(Path(__file__).parent), str(Path(__file__).parents[1])]
    paths.append(os.environ.get("PYTHONPATH", ""))

    done = subprocess.run(
        [sys.executable, "-B", "-c", _KILLED],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, paths))},
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert done.returncode == -signal.SIGKILL, done.stderr
    wait_for_no_advisory_locks(CONNINFO)  # or the next embed finds the lock of the dead one
    status, settings, outcome, run_id = _last_run()
    first, second = outcome["provider_calls"]
    assert status == "RUNNING"
    assert (settings["provider"], settings["model"]) == ("cohere", "embed-v5.0-pro")
    assert (first["status"], first["batch_state"], outcome["created"]) == (
        "SUCCEEDED",
        "STORED",
        20,
    )
    assert second["batch_state"] == "IN_FLIGHT"
    assert (second["status"], second["sent"], second["responded"]) == ("IN_FLIGHT", True, None)
    assert (second["billing_reported"], second["billed_units"]) == (False, {})
    assert second["sent_at"] and second["answered_at"] is None
    assert outcome["billing"] == _figures(1, 1, tokens=7) and _vectors() == 20

    again = Double()
    with pytest.raises(store.UnreconciledCallsError, match=f"{run_id}:2 .IN_FLIGHT."):
        _embed(again)
    assert again.requests == []


# --------------------------------------------------------------------------- H, I, N


def _refuse_updates(condition: str) -> None:
    _execute(
        "CREATE FUNCTION v2_ingestion.refuse() RETURNS trigger LANGUAGE plpgsql AS "
        "$$ BEGIN RAISE EXCEPTION 'synthetic refusal'; END $$"
    )
    _execute(
        f"CREATE TRIGGER refuse BEFORE UPDATE ON {RUNS} FOR EACH ROW WHEN ({condition}) "
        "EXECUTE FUNCTION v2_ingestion.refuse()"
    )


def test_nothing_is_sent_if_the_call_cannot_be_saved_as_in_flight(unembedded):
    _refuse_updates(f"NEW.outcome @? {IN_FLIGHT}")
    double = Double()

    with pytest.raises(psycopg.errors.RaiseException):
        _embed(double)

    status, _, outcome, _ = _last_run()
    [call] = outcome["provider_calls"]
    assert double.requests == [] and status == "FAILED"
    assert (call["status"], call["sent"], call["sent_at"]) == ("REFUSED", False, None)
    assert call["batch_state"] == "NOT_SENT"
    assert outcome["billing"] == NOTHING


@pytest.mark.parametrize(
    "condition, final",
    [
        (f"OLD.outcome @? {IN_FLIGHT}", "RUNNING"),
        (f"NEW.status = 'RUNNING' AND OLD.outcome @? {IN_FLIGHT}", "FAILED"),
    ],
    ids=["no-update-at-all", "only-the-progress"],
)
def test_a_result_that_cannot_be_saved_does_not_end_the_run_as_reconciled(
    unembedded, condition, final
):
    _refuse_updates(condition)
    double = Double()

    with pytest.raises(psycopg.errors.RaiseException):
        _embed(double)

    status, _, outcome, _ = _last_run()
    [call] = outcome["provider_calls"]
    assert len(double.requests) == 1 and status == final and _vectors() == 0
    assert call["sent"] and call["batch_state"] != "STORED"
    if final == "RUNNING":  # what was saved before the request is what stays
        assert (call["status"], call["billing_reported"]) == ("IN_FLIGHT", False)
        assert outcome["billing"] == _figures(0, 1)


class Sabotaged:
    """The real adapter, after something has happened to the run that is about to use it."""

    def __init__(self, inner, statement: str):
        self.inner, self.statement = inner, statement

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def embed(self, texts, *, input_type):
        _execute(self.statement)
        return self.inner.embed(texts, input_type=input_type)


@pytest.mark.parametrize(
    "statement",
    [
        f"DELETE FROM {RUNS} WHERE status = 'RUNNING'",
        f"UPDATE {RUNS} SET status = 'FAILED', finished_at = clock_timestamp() "
        "WHERE status = 'RUNNING'",
    ],
    ids=["row-gone", "run-closed"],
)
def test_an_update_of_no_row_stops_the_call_before_it_leaves(unembedded, statement):
    double = Double()
    with _connect() as conn:
        provider = Sabotaged(cohere_embeddings(double.client(), SMALL), statement)
        with pytest.raises(store.ProgressNotSavedError, match="0 rows updated"):
            store.embed_index(conn, SMALL, provider, max_calls=None)

    assert double.requests == [] and _vectors() == 0


def test_save_progress_requires_the_running_row_of_the_run(unembedded):
    with _connect() as conn:
        with pytest.raises(store.ProgressNotSavedError):
            store.save_progress(conn, str(uuid.uuid4()), {})
        run_id = store.start_run(conn, "EMBED", INDEX, {})
        store.save_progress(conn, run_id, {"calls": 0})
        store.finish_run(conn, run_id, "SUCCEEDED", {})
        with pytest.raises(store.ProgressNotSavedError):
            store.save_progress(conn, run_id, {"calls": 1})


# --------------------------------------------------------------------------- K, the command


def _default_plan() -> store.ResendPlan:
    """With the configuration the command line uses."""
    with _connect() as conn:
        return store.plan_resend(conn, CONFIG, integrity.identity_of("cohere", CONFIG))


def _reviewed(plan: store.ResendPlan) -> list[str]:
    return ["--plan", plan.digest, "--target", plan.destination.target]


@pytest.mark.parametrize(
    "failure",
    [_error(500), _error(429), _raise(httpx.ConnectError("synthetic"))],
    ids=["http-500", "http-429", "connection"],
)
def test_the_embed_command_makes_one_http_request_per_call(
    unembedded, command_line, monkeypatch, capsys, failure
):
    double = Double()
    double.at[("embed", 1)] = failure
    _offline_client(monkeypatch, double)

    assert cli.main(["embed", *PAID]) == 3

    status, settings, outcome, _ = _last_run()
    assert len(double.requests) == 1 and status == "FAILED"
    assert settings["sdk_client"]["max_retries"] == 0
    assert outcome["billing"] == _figures(0, 1, 1)

    assert cli.main(["embed", *PAID]) == 3
    assert "Embed no enviado" in capsys.readouterr().err and len(double.requests) == 1

    plan = _default_plan()
    assert cli.main(["resend-unreconciled", "--confirm", *_reviewed(plan), *PAID]) == 0
    assert len(double.requests) == 2 and _vectors() == 50


# --------------------------------------------------------------------------- M, N: evaluations


def _retrievers(monkeypatch, double: Double, command: str, retries: int | None = None) -> dict:
    """As the command builds them; ``retries`` replaces what the command fixes."""
    args = cli._parser().parse_args([command, *PAID])
    if retries is not None:
        args.max_retries = retries
    embeddings, reranker = cli._cohere(CONFIG, args)
    return {
        s: Retriever(CONNINFO, CONFIG, embeddings=embeddings, reranker=reranker) for s in Strategy
    }


def _experiment(retrievers: dict) -> dict:
    with _connect() as conn:
        return cli._preflight(conn, CONFIG, retrievers, evaluation.load_temporal_plan())[2]


@pytest.fixture
def paid(unembedded, command_line, monkeypatch):
    """An index of Cohere vectors written by the double, and a factory that only reaches it."""
    double = Double()
    with _connect() as conn:  # before the factory is replaced: it gives its own transport
        store.embed_index(conn, CONFIG, cohere_embeddings(double.client()))
    double.requests.clear()
    _offline_client(monkeypatch, double)
    return double


def test_the_retry_policy_is_part_of_the_fingerprint(paid, tmp_path, monkeypatch):
    dev = _experiment(_retrievers(monkeypatch, paid, "evaluate-dev"))
    test = _experiment(_retrievers(monkeypatch, paid, "compare-test"))  # no TEST query is run
    retried = _experiment(_retrievers(monkeypatch, paid, "compare-test", retries=2))

    assert dev["digest"] == test["digest"] != retried["digest"]
    for role in ("embeddings", "reranker"):
        assert dev["identity"]["models"][role]["client"] == {
            "max_retries": 0,
            "retry_policy": "none",
            "follow_redirects": False,
        }
        assert retried["identity"]["models"][role]["client"]["max_retries"] == 2

    retrievers = _retrievers(monkeypatch, paid, "evaluate-dev")
    assert cli._evaluate(CONFIG, "dev", retrievers, [], tmp_path) == 0

    with _connect() as conn:
        clean = {"working_tree": {"clean": True}}
        cli._check_test_gates(conn, test | clean)
        with pytest.raises(ConfigError, match="previous DEV"):
            cli._check_test_gates(conn, retried | clean)


def test_strategies_with_different_client_settings_share_no_fingerprint(paid, monkeypatch):
    mixed = _retrievers(monkeypatch, paid, "evaluate-dev")
    mixed[Strategy.RERANK] = _retrievers(monkeypatch, paid, "evaluate-dev", retries=2)[
        Strategy.RERANK
    ]

    with pytest.raises(ConfigError, match="one configuration"):
        _experiment(mixed)


def test_an_evaluation_whose_run_cannot_be_updated_sends_nothing(paid, tmp_path, monkeypatch):
    args = cli._parser().parse_args(["evaluate-dev", *PAID])
    embeddings, reranker = cli._cohere(CONFIG, args)
    retrievers = {
        Strategy.DENSE: Retriever(
            CONNINFO,
            CONFIG,
            embeddings=Sabotaged(embeddings, f"DELETE FROM {RUNS} WHERE status = 'RUNNING'"),
            reranker=reranker,
        )
    }

    with pytest.raises(store.RetrievalStoreError):
        cli._evaluate(CONFIG, "dev", retrievers, [], tmp_path)

    assert paid.requests == []


# --------------------------------------------------------------------------- M1: the resend plan


def _fail_second_batch() -> str:
    """A run that stored 20 vectors and left its second batch sent and not stored."""
    double = Double()
    double.at[("embed", 2)] = _error(500)
    with pytest.raises(providers.ProviderError):
        _embed(double)
    return _last_run()[3]


def test_the_inspection_reads_only_and_shows_the_whole_plan(unembedded):
    run_id = _fail_second_batch()
    before = _all(f"SELECT run_id, status, outcome::text FROM {RUNS} ORDER BY started_at")

    plan, again = _plan(), _plan()

    assert _all(f"SELECT run_id, status, outcome::text FROM {RUNS} ORDER BY started_at") == before
    assert plan.digest == again.digest and len(plan.digest) == 64
    assert plan.identity == _identity() and plan.not_selected == ()
    [batch] = plan.batches
    assert (batch["ref"], batch["run_id"], batch["batch"]) == (f"{run_id}:2", run_id, 2)
    assert (batch["call_status"], batch["batch_state"]) == ("FAILED", "BILLING_UNKNOWN_NOT_STORED")
    assert (batch["billing_reported"], batch["billed_units"]) == (False, {})
    assert batch["sent_at"].endswith("+00:00") and plan.texts == 20
    assert batch["content_sha256"] == batch["pending_sha256"] and batch["authorizations"] == []
    assert set(batch["texts"].values()) == {"BLOCKED_PENDING"}
    with _connect() as conn:
        assert plan.destination == store._destination(conn)


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"plan_sha256": "0" * 64}, "not the confirmed plan"),
        ({"target": "another:5432/base"}, "is not this database"),
    ],
    ids=["wrong-hash", "wrong-target"],
)
def test_a_wrong_confirmation_sends_nothing(unembedded, changes, message):
    _fail_second_batch()
    confirmation, double = replace(_confirmation(_plan()), **changes), Double()

    with pytest.raises(store.ResendRefusedError, match=message):
        _resend(double, confirmation)

    assert double.requests == [] and _vectors() == 20
    assert "resend_authorization" not in _last_run()[2]
    assert _runs() == (1 if "target" in changes else 2)  # nothing is written to another database


def _set_on_the_blocked_call(field: str, value: str):
    def change(run_id: str) -> None:
        _execute(
            f"UPDATE {RUNS} SET outcome = jsonb_set(outcome, '{{provider_calls,1,{field}}}', "
            f"'{value}') WHERE run_id = '{run_id}'"
        )

    return change


def _write_one_of_its_vectors(run_id: str) -> None:
    """A valid, sealed vector of one text of the blocked batch: it is no longer all pending."""
    sha, identity = _calls(run_id)[1]["content_sha256"][0], _identity()
    literal, digest = store._sealed_row(sha, identity, [1.0] * 1536)
    with _connect() as conn:
        conn.execute(
            "INSERT INTO v2_ingestion.retrieval_embeddings (content_sha256, model, input_type, "
            "provider, embedding_space, dimension, embedding, run_id, parameters_sha256, "
            "embedding_sha256) VALUES (%s, %s, %s, %s, %s, %s, %s::vector, %s, %s, %s)",
            (sha, identity.model, identity.input_type, identity.provider, identity.space,
             identity.dimension, literal, run_id, identity.parameters_sha256, digest),
        )  # fmt: skip


@pytest.mark.parametrize(
    "change",
    [
        _set_on_the_blocked_call("sent_at", '"2000-01-01T00:00:00+00:00"'),
        _set_on_the_blocked_call("billed_units", '{"input_tokens": 9}'),
        _set_on_the_blocked_call("batch_state", '"IN_FLIGHT"'),
        _write_one_of_its_vectors,
    ],
    ids=["sent-at", "billed-units", "state", "a-vector-appears"],
)
def test_a_change_between_inspection_and_confirmation_is_refused(unembedded, change):
    run_id = _fail_second_batch()
    confirmation, double = _confirmation(_plan()), Double()
    change(run_id)

    with pytest.raises(store.ResendRefusedError, match="not the confirmed plan"):
        _resend(double, confirmation)

    assert double.requests == []


def test_a_confirmed_resend_is_authorised_before_it_is_sent_and_keeps_both_attempts(unembedded):
    run_id = _fail_second_batch()
    original = _calls(run_id)
    plan, double, seen = _plan(), Double(), []
    double.at[("embed", 1)] = lambda response: seen.append(_last_run())

    report = _resend(double, _confirmation(plan))

    [(status, _, during, resend_id)] = seen
    assert status == "RUNNING"  # committed before the request left
    authorization = during["resend_authorization"]
    assert authorization["plan_sha256"] == plan.digest and authorization["os_user"] == "tester"
    assert authorization["database_user"] and authorization["authorized_at"].endswith("+00:00")
    assert authorization["batches"] == [f"{run_id}:2"] and authorization["texts"] == 20
    assert "may have been billed" in authorization["accepted_risk"]
    assert report.created == 20 and len(double.requests) == 1
    [attempt] = _calls(resend_id)
    assert attempt["resend_of"] == [f"{run_id}:2"] and attempt["batch_state"] == "STORED"
    assert attempt["content_sha256"] == original[1]["content_sha256"]
    assert _last_run()[1]["resend_plan_sha256"] == plan.digest
    with _connect() as conn:  # the vectors of a resend pass the integrity of H3 like any other
        written = integrity.inspect_index(conn, INDEX, _identity())
    assert not written.problems
    assert len(written.missing) == report.missing == 10
    # The first attempt stays as it was: unknown billing, not stored.
    assert _calls(run_id) == original and original[1]["billing_reported"] is False
    assert _last_run()[2]["billing"] == _figures(1, 0, tokens=7)
    assert _plan().batches == ()


def test_a_plan_cannot_be_used_twice(unembedded):
    _fail_second_batch()
    confirmation = _confirmation(_plan())
    _resend(Double(), confirmation)
    double = Double()

    with pytest.raises(store.ResendRefusedError, match="no unreconciled text"):
        _resend(double, confirmation)

    assert double.requests == []


def test_an_authorisation_is_used_up_even_if_nothing_was_sent(unembedded):
    run_id = _fail_second_batch()
    confirmation, double = _confirmation(_plan()), Double()
    _refuse_updates(f"NEW.outcome @? {IN_FLIGHT} AND NEW.config ? 'resend_plan_sha256'")

    with pytest.raises(psycopg.errors.RaiseException):
        _resend(double, confirmation)
    _execute(f"DROP TRIGGER refuse ON {RUNS}")

    with pytest.raises(store.ResendRefusedError, match="not the confirmed plan"):
        _resend(double, confirmation)
    with pytest.raises(store.UnreconciledCallsError):
        _embed(double)
    assert double.requests == []
    [batch] = _plan().batches
    assert batch["ref"] == f"{run_id}:2"  # still blocked, with the history of the authorisation
    assert [a["plan_sha256"] for a in batch["authorizations"]] == [confirmation.plan_sha256]


def test_of_two_confirmations_at_once_only_one_sends(unembedded):
    _fail_second_batch()
    confirmation, double, other = _confirmation(_plan()), Double(), Double()

    def confirm_again(response):
        with pytest.raises(store.EmbedInProgressError):
            _resend(other, confirmation)

    double.at[("embed", 1)] = confirm_again

    assert _resend(double, confirmation).created == 20
    assert len(double.requests) == 1 and other.requests == []


def test_a_resend_that_fails_leaves_the_new_attempt_to_be_reviewed(unembedded):
    run_id = _fail_second_batch()
    double = Double()
    double.at[("embed", 1)] = _error(500, {"billed_units": {"input_tokens": 5}})

    with pytest.raises(providers.ProviderError):
        _resend(double)

    retry_id = _last_run()[3]
    [batch] = _plan().batches
    assert batch["ref"] == f"{retry_id}:1" and batch["resend_of"] == [f"{run_id}:2"]
    assert (batch["batch_state"], batch["billed_units"]) == (
        "BILLING_KNOWN_NOT_STORED",
        {"input_tokens": 5},
    )


def test_a_resent_text_is_blocked_again_when_its_vector_is_gone(unembedded):
    run_id = _fail_second_batch()
    _resend(Double())
    resend_id = _last_run()[3]
    # discard-embeddings deletes only invalid and orphan vectors; this removes them all.
    _execute("DELETE FROM v2_ingestion.retrieval_embeddings")

    [batch] = _plan().batches
    double = Double()
    with pytest.raises(store.UnreconciledCallsError, match=f"{run_id}:2"):
        _embed(double)

    assert (batch["ref"], len(batch["pending_sha256"])) == (f"{run_id}:2", 20)
    assert double.requests == []
    assert _calls(run_id)[1]["batch_state"] == "BILLING_UNKNOWN_NOT_STORED"
    assert _calls(resend_id)[0]["resend_of"] == [f"{run_id}:2"]  # the history is all there
    assert _resend(Double()).created == 20 and _plan().batches == ()


def _another_unreconciled_batch(size: int = 10) -> str:
    """A second run that died after sending, for texts no other batch holds (as two embeds that
    ran at once could leave before there was a lock)."""
    taken = _plan().batches[0]["content_sha256"]
    shas = [
        sha
        for (sha,) in _all(
            "SELECT DISTINCT content_sha256 FROM v2_ingestion.retrieval_units u WHERE NOT EXISTS "
            "(SELECT 1 FROM v2_ingestion.retrieval_embeddings e WHERE e.content_sha256 = "
            "u.content_sha256) ORDER BY 1"
        )
        if sha not in taken
    ][:size]
    record = {
        "batch": 1,
        "content_sha256": shas,
        "batch_state": "IN_FLIGHT",
        "status": "IN_FLIGHT",
        "operation": "embed",
        "sent": True,
        "billing_reported": False,
        "billed_units": {},
        "sent_at": "2026-12-22T00:00:00+00:00",
    }
    _, settings, _, _ = _last_run()
    with _connect() as conn:
        run_id = store.start_run(conn, "EMBED", INDEX, settings)
        store.save_progress(conn, run_id, {"provider_calls": [record]})
    return f"{run_id}:1"


def test_only_the_selected_batches_are_sent(unembedded):
    first = f"{_fail_second_batch()}:2"
    second = _another_unreconciled_batch()
    everything, chosen, double = _plan(), _plan(second), Double()
    assert [b["ref"] for b in everything.batches] == [first, second]
    assert chosen.not_selected == (first,) and chosen.digest != everything.digest

    # The hash of one selection confirms no other.
    with pytest.raises(store.ResendRefusedError, match="not the confirmed plan"):
        _resend(double, _confirmation(chosen))
    with pytest.raises(store.ResendRefusedError, match="not among the unreconciled"):
        _plan(f"{uuid.uuid4()}:1")

    assert _resend(double, _confirmation(chosen, second)).created == 10

    assert len(_sent_texts(double)) == 10 and [b["ref"] for b in _plan().batches] == [first]
    with pytest.raises(store.UnreconciledCallsError, match=first):
        _embed(double)
    assert len(double.requests) == 1


def test_the_command_inspects_without_a_key_and_sends_only_what_was_confirmed(
    unembedded, command_line, monkeypatch, capsys
):
    double = Double()
    double.at[("embed", 1)] = _error(500)
    _offline_client(monkeypatch, double)
    assert cli.main(["embed", *PAID]) == 3
    monkeypatch.setattr(providers, "cohere_client", None)  # the inspection builds no client
    capsys.readouterr()

    assert cli.main(["resend-unreconciled"]) == 0

    shown = capsys.readouterr().out
    plan = _default_plan()
    [batch] = plan.batches
    assert plan.digest in shown and plan.destination.target in shown and batch["ref"] in shown
    assert plan.destination.system_identifier in shown and "dos veces" in shown
    assert all(sha in shown for sha in batch["content_sha256"])
    assert not any(text in shown for text in _sent_texts(double))
    assert cli.main(["resend-unreconciled", "--confirm"]) == 1  # the three go together
    monkeypatch.undo()
    clear_working_settings(monkeypatch, CONNINFO)
    _offline_client(monkeypatch, double)
    confirm = ["resend-unreconciled", "--confirm", *_reviewed(plan)]
    assert cli.main(confirm) == 4  # without the two authorisations
    assert len(double.requests) == 1
    assert cli.main([*confirm, *PAID]) == 0 and len(double.requests) == 2
    assert cli.main([*confirm, *PAID]) == 3
    assert "Reenvío rechazado" in capsys.readouterr().err and len(double.requests) == 2
    assert _last_run()[1]["sdk_client"]["max_retries"] == 0


def test_the_command_confirms_only_the_selected_batches(
    unembedded, command_line, monkeypatch, capsys, tmp_path
):
    first = f"{_fail_second_batch()}:2"
    second = _another_unreconciled_batch()
    path = tmp_path / "retrieval.json"
    path.write_text(SMALL.model_dump_json(), encoding="utf-8")
    double = Double()
    _offline_client(monkeypatch, double)
    command = ["resend-unreconciled", "--config", str(path), "--batch", second]

    assert cli.main(command) == 0

    shown = capsys.readouterr().out
    assert f"Fuera del plan, siguen bloqueados: {first}" in shown
    assert f"--batch {second}" in shown  # the command to confirm repeats the selection
    assert cli.main([*command, "--confirm", *_reviewed(_plan(second)), *PAID]) == 0
    assert len(_sent_texts(double)) == 10 and [b["ref"] for b in _plan().batches] == [first]


# --------------------------------------------------------------------- HIGH-1: partial resends

# Another chunking of the same corpus: 54 texts, 47 of them among the 50 of the default one.
OTHER = CONFIG.model_copy(
    update={
        "chunking": CONFIG.chunking.model_copy(
            update={"target_chars": 250, "max_chars": 350, "overlap_chars": 0}
        )
    }
)


def _run_embed(settings, double: Double, **options) -> store.EmbedReport:
    options.setdefault("max_calls", None)
    with _connect() as conn:
        provider = cohere_embeddings(double.client(), settings)
        return store.embed_index(conn, settings, provider, **options)


def _plan_for(settings, *selection: str) -> store.ResendPlan:
    with _connect() as conn:
        identity = integrity.identity_of("cohere", settings)
        return store.plan_resend(conn, settings, identity, selection)


def _units(index_id: str) -> set[str]:
    rows = _all(
        "SELECT DISTINCT content_sha256 FROM v2_ingestion.retrieval_units WHERE index_id = %s",
        index_id,
    )
    return {sha for (sha,) in rows}


def _fifty_texts_in_one_failed_batch(first_attempt) -> tuple[str, set[str], set[str]]:
    """(run, the 47 texts both configurations have, the 3 only the first one has)."""
    double = Double()
    double.at[("embed", 1)] = first_attempt
    if first_attempt is None:  # answered and billed, and the vectors cannot be written
        _refuse_vectors()
    with pytest.raises((providers.ProviderError, psycopg.errors.RaiseException)):
        _run_embed(CONFIG, double)
    if first_attempt is None:
        _execute("DROP TRIGGER refuse_vectors ON v2_ingestion.retrieval_embeddings")
    run_id = _last_run()[3]
    with _connect() as conn:
        store.build_index(conn, OTHER)
    mine, theirs = _units(CONFIG.chunking.index_id), _units(OTHER.chunking.index_id)
    assert (len(mine), len(mine & theirs), len(mine - theirs)) == (50, 47, 3)
    return run_id, mine & theirs, mine - theirs


def _by_state(batch: dict) -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}
    for sha, state in batch["texts"].items():
        found.setdefault(state, set()).add(sha)
    return found


@pytest.mark.parametrize(
    "first_attempt", [_error(500), None], ids=["billing-unknown", "billed-not-stored"]
)
def test_a_partial_resend_does_not_release_the_texts_it_did_not_send(unembedded, first_attempt):
    run_id, shared, only_first = _fifty_texts_in_one_failed_batch(first_attempt)
    original = _calls(run_id)
    known = "KNOWN" if first_attempt is None else "UNKNOWN"
    assert original[0]["batch_state"] == f"BILLING_{known}_NOT_STORED"

    # I: the other chunking is stopped by the texts it shares, before anything is sent.
    nobody = Double()
    with pytest.raises(store.UnreconciledCallsError, match=f"{run_id}:1"):
        _run_embed(OTHER, nobody)
    assert nobody.requests == []

    # C: what the other chunking does not hold is outside its plan, and is not called stored.
    before = _plan_for(OTHER)
    [batch] = before.batches
    assert _by_state(batch) == {"BLOCKED_PENDING": shared, "OUTSIDE_CURRENT_PLAN": only_first}
    assert set(batch["pending_sha256"]) == shared and before.texts == 47

    double = Double()
    assert _run_embed(OTHER, double, resend=_confirmation(before)).created == 47

    # B: only what was included and stored is resolved.
    resend_id = _last_run()[3]
    [attempt] = _calls(resend_id)
    assert len(_sent_texts(double)) == 47 and set(attempt["content_sha256"]) == shared
    assert (attempt["resend_of"], attempt["batch_state"]) == ([f"{run_id}:1"], "STORED")
    assert _last_run()[2]["resend_authorization"]["content_sha256"] == {
        f"{run_id}:1": batch["pending_sha256"]
    }
    after = _plan_for(OTHER)
    [batch] = after.batches
    assert _by_state(batch) == {"VECTOR_STORED": shared, "OUTSIDE_CURRENT_PLAN": only_first}
    assert after.texts == 0
    with pytest.raises(store.ResendRefusedError, match="no unreconciled text"):
        _run_embed(OTHER, nobody, resend=_confirmation(after))
    # The texts that are only of the other chunking were never blocked.
    rest = Double()
    _reconcile_open()  # a failed first attempt is still open, resent texts or not
    assert _run_embed(OTHER, rest).created == 7 and len(_sent_texts(rest)) == 7

    # D: the first configuration again. The three are not sent without a confirmed plan.
    again = Double()
    with pytest.raises(store.UnreconciledCallsError, match=f"{run_id}:1"):
        _run_embed(CONFIG, again)
    assert again.requests == [] and nobody.requests == []
    plan = _plan_for(CONFIG)
    [batch] = plan.batches
    assert _by_state(batch) == {"VECTOR_STORED": shared, "BLOCKED_PENDING": only_first}
    assert plan.texts == 3 and _calls(run_id) == original

    three = Double()
    assert _run_embed(CONFIG, three, resend=_confirmation(plan)).created == 3

    assert len(_sent_texts(three)) == 3 and _plan_for(CONFIG).batches == ()  # A: all resolved
    assert _calls(_last_run()[3])[0]["content_sha256"] == [
        s for s in original[0]["content_sha256"] if s in only_first
    ]


def test_the_command_does_not_call_stored_what_is_only_outside(
    unembedded, command_line, monkeypatch, capsys, tmp_path
):
    _, shared, only_first = _fifty_texts_in_one_failed_batch(_error(500))
    _run_embed(OTHER, Double(), resend=_confirmation(_plan_for(OTHER)))
    path = tmp_path / "other.json"
    path.write_text(OTHER.model_dump_json(), encoding="utf-8")
    capsys.readouterr()

    assert cli.main(["resend-unreconciled", "--config", str(path)]) == 0

    shown = capsys.readouterr().out
    assert all(f"{sha} OUTSIDE_CURRENT_PLAN" in shown for sha in only_first)
    assert all(f"{sha} VECTOR_STORED" in shown for sha in shared)
    assert "textos 50: VECTOR_STORED 47, BLOCKED_PENDING 0, OUTSIDE_CURRENT_PLAN 3" in shown
    assert "Nada que enviar" in shown and "--confirm" not in shown


def _skip_or_spoil_vectors(sha: str) -> None:
    """The insert of this one vector does nothing, without an error."""
    _execute(
        "CREATE OR REPLACE FUNCTION v2_ingestion.skip() RETURNS trigger LANGUAGE plpgsql AS "
        "$$ BEGIN RETURN NULL; END $$"
    )
    _execute(
        "CREATE TRIGGER skip_vector BEFORE INSERT ON v2_ingestion.retrieval_embeddings "
        f"FOR EACH ROW WHEN (NEW.content_sha256 = '{sha}') EXECUTE FUNCTION v2_ingestion.skip()"
    )


def test_a_resent_text_without_its_vector_stays_blocked_whatever_its_batch_says(unembedded):
    run_id = _fail_second_batch()
    lost = _calls(run_id)[1]["content_sha256"][3]
    _skip_or_spoil_vectors(lost)

    assert _resend(Double()).missing == 11  # 10 never sent, and the one that was not written

    assert _calls(_last_run()[3])[0]["batch_state"] == "STORED"
    _execute("DROP TRIGGER skip_vector ON v2_ingestion.retrieval_embeddings")
    [batch] = _plan().batches
    assert batch["ref"] == f"{run_id}:2" and batch["pending_sha256"] == [lost]
    double = Double()
    with pytest.raises(store.UnreconciledCallsError, match=f"{run_id}:2"):
        _embed(double)
    assert double.requests == []


@pytest.mark.parametrize(
    "tamper", ["embedding_sha256 = repeat('0', 64)", "parameters_sha256 = repeat('1', 64)"]
)
def test_a_vector_that_fails_the_integrity_check_resolves_nothing(unembedded, tamper):
    run_id = _fail_second_batch()
    _resend(Double())
    bad = _calls(run_id)[1]["content_sha256"][0]
    _execute(
        "ALTER TABLE v2_ingestion.retrieval_embeddings DROP CONSTRAINT retrieval_embeddings_sealed"
    )
    _execute(
        f"UPDATE v2_ingestion.retrieval_embeddings SET {tamper} WHERE content_sha256 = '{bad}'"
    )

    plan = _plan()

    [batch] = plan.batches
    assert batch["texts"][bad] == "VECTOR_UNVERIFIED" and plan.texts == 0
    assert list(batch["texts"].values()).count("VECTOR_STORED") == 19
    with pytest.raises(integrity.EmbeddingIntegrityError):  # and embed sends nothing either
        _embed(Double())


def _send_to_review(document: str, version: str) -> None:
    """As the ingestion does it: the warning that justifies the state, then the state."""
    with _connect() as conn, conn.transaction():
        conn.execute(
            "INSERT INTO v2_ingestion.document_warnings "
            "(document_id, document_version, warning_code, object_type, reason) "
            "VALUES (%s, %s, 'EXTRACTION_CHANGED', 'DOCUMENT', 'synthetic test')",
            (document, version),
        )
        conn.execute(
            "UPDATE v2_ingestion.documents SET ingestion_status = 'NEEDS_REVIEW' "
            "WHERE document_id = %s AND document_version = %s",
            (document, version),
        )


def _bring_back(document: str, version: str) -> None:
    """The database never lets a version return to INGESTED, nor a warning go: this disposable
    one lifts both rules, to stand for whatever brings the same text back."""
    tables = ("v2_ingestion.document_warnings", "v2_ingestion.documents")
    for table in tables:
        _execute(f"ALTER TABLE {table} DISABLE TRIGGER USER")  # the foreign keys stay
    where = f"WHERE document_id = '{document}' AND document_version = '{version}'"
    _execute(f"DELETE FROM {tables[0]} {where}")
    _execute(f"UPDATE {tables[1]} SET ingestion_status = 'INGESTED' {where}")
    for table in tables:
        _execute(f"ALTER TABLE {table} ENABLE TRIGGER USER")


def test_a_unit_that_leaves_ingested_and_returns_does_not_escape_the_block(unembedded):
    double = Double()
    double.at[("embed", 1)] = _error(500)
    with pytest.raises(providers.ProviderError):
        _run_embed(CONFIG, double)
    run_id = _last_run()[3]
    [(document, version, away)] = _all(
        "SELECT document_id, document_version, array_agg(DISTINCT content_sha256) "
        "FROM v2_ingestion.retrieval_units WHERE index_id = %s GROUP BY 1, 2 ORDER BY 1, 2 LIMIT 1",
        INDEX,
    )
    _send_to_review(document, version)

    plan = _plan_for(CONFIG)
    [batch] = plan.batches
    assert _by_state(batch)["OUTSIDE_CURRENT_PLAN"] == set(away)
    assert _run_embed(CONFIG, Double(), resend=_confirmation(plan)).created == 50 - len(away)
    _bring_back(document, version)

    again = Double()
    with pytest.raises(store.UnreconciledCallsError, match=f"{run_id}:1"):
        _run_embed(CONFIG, again)
    assert again.requests == []
    [batch] = _plan_for(CONFIG).batches
    assert set(batch["pending_sha256"]) == set(away)


def _record_attempt(shas: list[str], state: str, resend_of: list[str]) -> str:
    """A run that says it repeated a batch, written by hand: no vector goes with it."""
    record = {
        "batch": 1,
        "content_sha256": shas,
        "batch_state": state,
        "status": "SUCCEEDED" if state == "STORED" else "IN_FLIGHT",
        "operation": "embed",
        "sent": True,
        "billing_reported": False,
        "billed_units": {},
        "sent_at": "2026-12-22T00:00:00+00:00",
        "resend_of": resend_of,
    }
    _, settings, _, _ = _last_run()
    with _connect() as conn:
        run_id = store.start_run(conn, "EMBED", INDEX, settings)
        store.save_progress(conn, run_id, {"provider_calls": [record]})
    return f"{run_id}:1"


@pytest.mark.parametrize("state", ["STORED", "IN_FLIGHT"])
def test_a_later_attempt_releases_nothing_it_does_not_hold(unembedded, state):
    original = f"{_fail_second_batch()}:2"
    texts = _plan().batches[0]["content_sha256"]

    later = _record_attempt(texts[:8], state, [original])

    listed = {b["ref"]: b for b in _plan().batches}
    others = set(texts) - set(texts[:8])
    assert set(listed[original]["pending_sha256"]) >= others and len(others) == 12
    if state == "STORED":  # it says so, and there is no vector: the eight stay blocked too
        assert list(listed) == [original] and len(listed[original]["pending_sha256"]) == 20
    else:  # the eight are listed under the attempt that is still unreconciled
        assert set(listed[later]["pending_sha256"]) == set(texts[:8])
        assert _by_state(listed[original])["IN_LATER_ATTEMPT"] == set(texts[:8])
    with pytest.raises(store.UnreconciledCallsError, match=original):
        _embed(Double())


def test_a_failed_partial_resend_leaves_every_text_blocked_once(unembedded):
    run_id, shared, only_first = _fifty_texts_in_one_failed_batch(_error(500))
    double = Double()
    double.at[("embed", 1)] = _error(500)
    with pytest.raises(providers.ProviderError):
        _run_embed(OTHER, double, resend=_confirmation(_plan_for(OTHER)))
    retry = f"{_last_run()[3]}:1"

    plan = _plan_for(CONFIG)

    listed = {b["ref"]: b for b in plan.batches}
    assert set(listed[f"{run_id}:1"]["pending_sha256"]) == only_first
    assert _by_state(listed[f"{run_id}:1"])["IN_LATER_ATTEMPT"] == shared
    assert set(listed[retry]["pending_sha256"]) == shared and plan.texts == 50
    both = Double()
    assert _run_embed(CONFIG, both, resend=_confirmation(plan)).created == 50
    assert sorted(len(body["texts"]) for _, body in both.requests) == [3, 47]
    assert _plan_for(CONFIG).batches == ()


@pytest.mark.parametrize("field", ["host", "port", "database", "system_identifier", "database_oid"])
def test_a_plan_of_another_destination_confirms_nothing(unembedded, monkeypatch, field):
    """Same ``--target`` given: the hash alone must tell the databases apart."""
    _fail_second_batch()
    plan, here, double = _plan(), store._destination, Double()
    other = 1 if field in ("port", "database_oid") else "another"

    def elsewhere(conn):
        found = here(conn)
        return replace(found, **{field: other})

    monkeypatch.setattr(store, "_destination", elsewhere)
    with _connect() as conn:
        target = elsewhere(conn).target
    confirmation = replace(_confirmation(plan), target=target)

    with pytest.raises(store.ResendRefusedError, match="not the confirmed plan"):
        _resend(double, confirmation)

    assert double.requests == []


# --------------------------------------------------------------------------- M3: billed, not stored


def _refuse_vectors(timing: str = "BEFORE INSERT ON", deferred: str = "") -> None:
    _execute(
        "CREATE OR REPLACE FUNCTION v2_ingestion.refuse() RETURNS trigger LANGUAGE plpgsql AS "
        "$$ BEGIN RAISE EXCEPTION 'synthetic refusal'; END $$"
    )
    constraint = "CONSTRAINT " if deferred else ""
    _execute(
        f"CREATE {constraint}TRIGGER refuse_vectors {timing} v2_ingestion.retrieval_embeddings "
        f"{deferred} FOR EACH ROW EXECUTE FUNCTION v2_ingestion.refuse()"
    )


@pytest.mark.parametrize(
    "trigger",
    [{}, {"timing": "AFTER INSERT ON", "deferred": "DEFERRABLE INITIALLY DEFERRED"}],
    ids=["insert", "commit"],
)
@pytest.mark.parametrize("billed", [True, False], ids=["with-units", "without-units"])
def test_a_batch_whose_vectors_cannot_be_written_keeps_its_bill_and_is_not_paid_again(
    unembedded, billed, trigger
):
    _refuse_vectors(**trigger)
    double = Double()
    if not billed:
        double.at[("embed", 1)] = _meta(...)

    with pytest.raises(psycopg.errors.RaiseException):
        _embed(double)

    status, _, outcome, run_id = _last_run()
    [call] = outcome["provider_calls"]
    known = "KNOWN" if billed else "UNKNOWN"
    assert status == "FAILED" and len(double.requests) == 1 and _vectors() == 0
    assert (call["status"], call["batch_state"]) == ("SUCCEEDED", f"BILLING_{known}_NOT_STORED")
    assert call["billed_units"] == ({"input_tokens": 7} if billed else {})
    assert outcome["created"] == 0
    assert outcome["billing"] == _figures(int(billed), int(not billed), tokens=7 * billed)
    _execute("DROP TRIGGER refuse_vectors ON v2_ingestion.retrieval_embeddings")

    again = Double()
    with pytest.raises(store.UnreconciledCallsError, match=f"BILLING_{known}_NOT_STORED"):
        _embed(again)
    assert again.requests == []

    [batch] = _plan().batches
    assert batch["billing_reported"] is billed
    assert _resend(again).created == 20
    assert _calls(run_id) == [call]  # the first attempt and its bill
    assert _last_run()[2]["billing"] == _figures(1, 0, tokens=7)  # the second, apart


def test_vectors_are_not_kept_if_they_cannot_be_recorded_as_stored(unembedded):
    stored = """'$.provider_calls[*] ? (@.batch_state == "STORED")'"""
    _refuse_updates(f"NEW.status = 'RUNNING' AND NEW.outcome @? {stored}")

    with pytest.raises(psycopg.errors.RaiseException):
        _embed(Double())

    status, _, outcome, _ = _last_run()
    [call] = outcome["provider_calls"]
    assert status == "FAILED" and _vectors() == 0 and outcome["created"] == 0
    assert call["batch_state"] == "BILLING_KNOWN_NOT_STORED"


_KILLED_AFTER_THE_ANSWER = """
import os, signal

import test_postgres_v2_embed_billing as tests

tests.store._sealed_row = lambda *given: os.kill(os.getpid(), signal.SIGKILL)
tests._embed(tests.Double())
"""


def _child(script: str, *arguments: str, **options):
    paths = [str(Path(__file__).parent), str(Path(__file__).parents[1])]
    paths.append(os.environ.get("PYTHONPATH", ""))
    return subprocess.Popen(
        [sys.executable, "-B", "-c", script, *arguments],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, paths))},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        **options,
    )


def test_a_process_that_dies_before_writing_the_vectors_leaves_the_bill(unembedded):
    child = _child(_KILLED_AFTER_THE_ANSWER)
    _, errors = child.communicate(timeout=120)

    assert child.returncode == -signal.SIGKILL, errors
    wait_for_no_advisory_locks(CONNINFO)
    status, _, outcome, _ = _last_run()
    [call] = outcome["provider_calls"]
    assert status == "RUNNING" and _vectors() == 0
    assert call["batch_state"] == "BILLING_KNOWN_NOT_STORED"
    assert call["billed_units"] == {"input_tokens": 7}
    with pytest.raises(store.UnreconciledCallsError, match="BILLING_KNOWN_NOT_STORED"):
        _embed(Double())


_KILLED_AFTER_AUTHORISING = """
import os, signal

import test_postgres_v2_embed_billing as tests


class Dies(tests.Sabotaged):
    def embed(self, texts, *, input_type):
        os.kill(os.getpid(), signal.SIGKILL)  # authorised, and nothing sent yet


provider = Dies(tests.cohere_embeddings(tests.Double().client(), tests.SMALL), "")
with tests._connect() as conn:
    confirmation = tests._confirmation(tests._plan())
    tests.store.embed_index(conn, tests.SMALL, provider, resend=confirmation)
"""


def test_the_authorisation_is_committed_before_anything_is_sent(unembedded):
    run_id = _fail_second_batch()
    confirmation = _confirmation(_plan())

    child = _child(_KILLED_AFTER_AUTHORISING)
    _, errors = child.communicate(timeout=120)

    assert child.returncode == -signal.SIGKILL, errors
    wait_for_no_advisory_locks(CONNINFO)
    status, _, outcome, _ = _last_run()
    assert status == "RUNNING" and "provider_calls" not in outcome
    assert outcome["resend_authorization"]["plan_sha256"] == confirmation.plan_sha256
    again = Double()
    with pytest.raises(store.ResendRefusedError, match="not the confirmed plan"):
        _resend(again, confirmation)
    [batch] = _plan().batches
    assert batch["ref"] == f"{run_id}:2" and len(batch["authorizations"]) == 1
    assert again.requests == []


# --------------------------------------------------------------------------- M2: one at a time

_HOLDS_THE_LOCK = """
import sys
from pathlib import Path

import test_postgres_v2_embed_billing as tests

ready, go = Path(sys.argv[1]), Path(sys.argv[2])


def wait(response):
    ready.touch()
    tests.wait_until(go.exists, "the test to let this process go on", 120)


double = tests.Double()
double.at[("embed", 1)] = wait
print(tests._embed(double).created, len(double.requests))
"""


def _advisory_locks() -> int:
    return advisory_locks(CONNINFO)


@pytest.fixture
def holder(unembedded, tmp_path):
    """Another process in the middle of an embed of the same model."""
    ready, go = tmp_path / "ready", tmp_path / "go"
    child = _child(_HOLDS_THE_LOCK, str(ready), str(go))
    wait_until(lambda: ready.exists() or child.poll() is not None, "the holder of the lock")
    assert ready.exists(), child.communicate()[1]
    yield child, go
    if child.poll() is None:
        child.kill()
        child.communicate(timeout=60)
    wait_for_no_advisory_locks(CONNINFO)  # nothing of this process is left to the next test


def test_a_second_process_is_refused_at_once_and_calls_nobody(holder):
    child, go = holder
    double, runs = Double(), _runs()

    with pytest.raises(store.EmbedInProgressError, match="nothing was sent"):
        _embed(double)

    assert double.requests == [] and _runs() == runs and child.poll() is None
    go.touch()
    output, errors = child.communicate(timeout=120)
    assert child.returncode == 0 and output.split() == ["50", "3"], errors
    wait_for_no_advisory_locks(CONNINFO)
    assert _embed(double).reused == 50


def test_the_lock_is_of_one_provider_and_model(holder):
    with _connect() as conn:
        report = store.embed_index(conn, SMALL, providers.SimulatedEmbeddings())

    assert report.created == 50


def test_the_server_releases_the_lock_of_a_process_that_dies(holder):
    child, _ = holder
    assert _advisory_locks() == 2

    child.kill()
    child.communicate(timeout=60)

    wait_for_no_advisory_locks(CONNINFO)
    with pytest.raises(store.UnreconciledCallsError):  # not "in progress": the lock is free
        _embed(Double())


@pytest.mark.parametrize(
    "failure", [None, _error(500), _raise(KeyboardInterrupt())], ids=["ok", "error", "interrupt"]
)
def test_the_lock_is_released_while_the_connection_stays_open(unembedded, failure):
    double = Double()
    if failure:
        double.at[("embed", 1)] = failure

    with _connect() as conn:
        conn.execute("SELECT pg_advisory_lock(12345)")  # another lock of the same session
        provider = cohere_embeddings(double.client(), SMALL)
        try:
            store.embed_index(conn, SMALL, provider, max_calls=None)
        except (providers.ProviderError, KeyboardInterrupt):
            assert failure
        assert _advisory_locks() == 1  # only the other one


@pytest.mark.parametrize("moment", ["before-the-first-send", "during-a-call"])
def test_without_the_connection_of_the_lock_nothing_more_is_sent(unembedded, moment):
    double = Double()
    with _connect() as conn:
        # With a timeout, the server answers once the session is gone.
        lose = f"SELECT pg_terminate_backend({conn.info.backend_pid}, 10000)"
        provider = cohere_embeddings(double.client(), SMALL)
        if moment == "during-a-call":
            double.at[("embed", 1)] = lambda response: _execute(lose)
        else:
            provider = Sabotaged(provider, lose)

        with pytest.raises(psycopg.OperationalError):
            store.embed_index(conn, SMALL, provider, max_calls=None)

    assert len(double.requests) == (1 if moment == "during-a-call" else 0)
    wait_for_no_advisory_locks(CONNINFO)


def test_embed_needs_a_connection_that_commits_as_it_goes(unembedded):
    double = Double()
    refused = pytest.raises(store.RetrievalStoreError, match="autocommit")
    with psycopg.connect(CONNINFO) as conn, refused:
        store.embed_index(conn, SMALL, cohere_embeddings(double.client(), SMALL), max_calls=None)

    assert double.requests == []


# --------------------------------------------------------------------------- finish_run


def _row(run_id: str) -> tuple:
    return _all(f"SELECT status, finished_at, outcome::text FROM {RUNS} WHERE run_id = %s", run_id)[
        0
    ]


@pytest.mark.parametrize("first", ["FAILED", "SUCCEEDED"])
def test_a_closed_run_is_not_closed_again(unembedded, first):
    with _connect() as conn:
        run_id = store.start_run(conn, "EMBED", INDEX, {})
        store.finish_run(conn, run_id, first, {"first": True})
        closed = _row(run_id)

        for status in ("SUCCEEDED", "FAILED"):
            with pytest.raises(store.ProgressNotSavedError, match="0 rows updated"):
                store.finish_run(conn, run_id, status, {})

    assert closed[0] == first and _row(run_id) == closed


def test_a_run_that_does_not_exist_is_not_closed(unembedded):
    with _connect() as conn, pytest.raises(store.ProgressNotSavedError, match="0 rows"):
        store.finish_run(conn, str(uuid.uuid4()), "SUCCEEDED", {})


def test_a_run_that_cannot_be_closed_does_not_end_well_nor_hide_why_it_failed(unembedded):
    close = f"UPDATE {RUNS} SET status = 'FAILED', finished_at = now() WHERE run_id = %s"

    def run_that_is_closed_elsewhere(conn, failure: Exception | None = None) -> None:
        with store.recorded_run(conn, "EMBED", INDEX, {}) as (run_id, _):
            conn.execute(close, (run_id,))
            if failure:
                raise failure

    with _connect() as conn:
        with pytest.raises(store.ProgressNotSavedError):
            run_that_is_closed_elsewhere(conn)
        with pytest.raises(KeyError) as failed:
            run_that_is_closed_elsewhere(conn, KeyError("why it failed"))

    assert "was not closed" in failed.value.__notes__[0]
