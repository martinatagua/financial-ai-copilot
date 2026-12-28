"""The paid evaluations and ``embed`` stop at the first provider failure or undetermined bill,
and pay nothing while an earlier charge is open. No PostgreSQL and no Cohere call: the SDK talks
to an in-memory transport, and ``retrieval_runs`` is a SQLite table on which the statements of the
store run as they are written, so their conditions are evaluated by a database and not by the
test."""

import copy
import json
import re
import sqlite3
import uuid
from contextlib import nullcontext
from types import MappingProxyType, SimpleNamespace

import httpx
import psycopg
import pytest
from psycopg.types.json import Jsonb

from financial_ai_copilot.retrieval import __main__ as cli
from financial_ai_copilot.retrieval import (
    billing,
    corpus,
    evaluation,
    ledger,
    providers,
    store,
)
from financial_ai_copilot.retrieval.config import DIMENSION
from financial_ai_copilot.retrieval.search import Retriever, Strategy
from v2_retrieval_support import CohereDouble, config, released_rerank

CONFIG = config()
PAID = ["--allow-paid-api", "--allow-synthetic-data-egress"]
# The requests of a DEV run in order: A sends none, B and C one embedding per case, D an
# embedding and a reranking per case.
TOTAL = 12 + 12 + 24


class Runs:
    """A connection whose ``retrieval_runs`` is in SQLite. Only the casts, the schema name and the
    clock of PostgreSQL are rewritten. ``locks``: the advisory locks of every connection to this
    database. ``fail_save(outcome)``: whether that write of the progress fails."""

    autocommit, closed = True, False
    info = SimpleNamespace(transaction_status=psycopg.pq.TransactionStatus.IDLE)

    def __init__(self) -> None:
        self.db = sqlite3.connect(":memory:", isolation_level=None)
        self.db.execute(
            "CREATE TABLE retrieval_runs (run_id text PRIMARY KEY, run_type text, status text, "
            "started_at integer, finished_at text, index_id text, config text, "
            "outcome text DEFAULT '{}')"
        )
        self.locks: dict[str, object] = {}
        self.history: list[str] = []
        self.cannot_close = False
        self.fail_save = lambda outcome: False
        self.started = 0
        self.rows: list[tuple] = []  # what embed finds to vectorize
        self.vectors: list[tuple] = []
        self.session = object()
        self.result: list = []

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def transaction(self):
        return nullcontext()

    def cursor(self):
        return nullcontext(SimpleNamespace(executemany=lambda _, v: self.vectors.extend(v)))

    def execute(self, statement, parameters=None):
        self.rowcount, self.result = 0, []
        if "pg_try_advisory_lock" in statement:
            holder = self.locks.setdefault(parameters[0], self.session)
            self.result = [(holder is self.session,)]
        elif "pg_advisory_unlock" in statement:
            self.locks.pop(parameters[0], None)
        elif statement == "SELECT session_user":
            self.result = [("synthetic",)]
        elif "retrieval_runs" in statement:
            self._runs(statement, parameters or ())
        else:
            self.result = list(self.rows)
        return self

    def _runs(self, statement, parameters):
        values = [
            json.dumps(v.obj) if isinstance(v, Jsonb) else str(v) if v is not None else None
            for v in parameters
        ]
        if statement.startswith("UPDATE") and "SET status" in statement and self.cannot_close:
            raise psycopg.OperationalError("synthetic")
        saving = statement.startswith("UPDATE") and "SET outcome" in statement
        if saving and self.fail_save(parameters[0].obj):
            raise psycopg.OperationalError("synthetic")
        sql = statement.replace("v2_ingestion.", "").replace("%s::uuid", "?").replace("%s", "?")
        sql = sql.replace("clock_timestamp()", "'now'")
        if sql.startswith("INSERT"):
            self.started += 1
            sql = sql.replace("config) VALUES", "config, started_at) VALUES")
            sql = sql.replace("'RUNNING', ?, ?)", f"'RUNNING', ?, ?, {self.started})")
        try:
            cursor = self.db.execute(sql, values)
        except sqlite3.IntegrityError as exc:  # the primary key, as PostgreSQL says it
            raise psycopg.errors.UniqueViolation("synthetic") from exc
        if cursor.description:
            names = [column[0] for column in cursor.description]
            self.result = [
                tuple(
                    json.loads(v) if n in ("config", "outcome") else v
                    for n, v in zip(names, row, strict=True)
                )
                for row in cursor.fetchall()
            ]
            return
        self.rowcount = cursor.rowcount
        if self.rowcount and (sql.startswith("INSERT") or "SET status" in sql):
            self.history.append(self.status)

    def fetchone(self):
        return self.result[0] if self.result else None

    def fetchall(self):
        return self.result

    # What the tests read: the last run that was started.

    def _last(self, column):
        found = self.db.execute(
            f"SELECT {column} FROM retrieval_runs ORDER BY started_at DESC LIMIT 1"
        ).fetchone()
        return found and found[0]

    @property
    def run_id(self) -> str:
        return self._last("run_id")

    @property
    def status(self) -> str:
        return self._last("status")

    @property
    def outcome(self) -> dict:
        return json.loads(self._last("outcome") or "{}")

    @property
    def settings(self) -> dict:
        return json.loads(self._last("config"))

    def count(self) -> int:
        return self.db.execute("SELECT count(*) FROM retrieval_runs").fetchone()[0]

    def seed(self, run_type, status, config, outcome) -> str:
        """A run that an earlier process left behind."""
        self.started += 1
        run_id = str(uuid.uuid4())
        self.db.execute(
            "INSERT INTO retrieval_runs VALUES (?, ?, ?, ?, NULL, NULL, ?, ?)",
            (run_id, run_type, status, self.started, json.dumps(config), json.dumps(outcome)),
        )
        return run_id


class Double(CohereDouble):
    """``at[(kind, n)]``: what happens to the nth request of a kind."""

    def __init__(self, at: dict | None = None) -> None:
        super().__init__()
        self.at = at or {}

    def handle(self, request):
        kind = request.url.path.rsplit("/", 1)[-1]
        number = 1 + sum(path.endswith(kind) for path, _ in self.requests)
        response = super().handle(request)
        action = self.at.get((kind, number))
        return action(request, response) if action else response


def http(status: int):
    return lambda request, response: httpx.Response(status, json={"message": "synthetic"})


def raising(kind):
    def action(request, response):
        raise kind("synthetic", request=request)

    return action


def meta(value: str | None):
    """The ordinary answer with another ``meta``, written as JSON text. None: no ``meta``."""

    def action(request, response):
        body = json.loads(response.content)
        del body["meta"]
        text = json.dumps(body)
        if value is not None:
            text = f'{text[:-1]}, "meta": {value}}}'
        return httpx.Response(200, content=text, headers={"content-type": "application/json"})

    return action


class Searching(Retriever):
    """The real ``search``, with the database part replaced by the calls of the strategy."""

    def check_ready(self, context, strategy):
        pass

    def embed(self, query):
        released = self.embeddings.boundary.release_query(query)
        self.embeddings.embed(released, input_type="search_query")

    def rerank(self, query):
        released = released_rerank(self.reranker.boundary, query)
        self.reranker.rerank(query, released, top_n=len(released))

    def calls(self, query, strategy):
        if strategy.needs_embeddings:
            self.embed(query)
        if strategy is Strategy.RERANK:
            self.rerank(query)

    def _run(self, outcome, filters):
        self.calls(outcome.query, outcome.strategy)


@pytest.fixture
def run(monkeypatch, tmp_path):
    """``evaluate-dev`` as the command line wires it, the real client factory and its retries
    included. Only PostgreSQL and the network are replaced."""
    db = Runs()
    factory = providers.cohere_client
    checked = corpus.CorpusReport(problems=(), documents=8, snapshot_sha256="0" * 64)
    experiment = {"digest": "d" * 64, "identity": {"vectors": None}}
    monkeypatch.setattr("time.sleep", lambda _: None)  # a retry of the SDK would not wait
    monkeypatch.setattr(cli, "_connect", lambda: db)
    monkeypatch.setattr(cli, "conninfo_from_env", lambda: "")
    monkeypatch.setattr(cli, "Retriever", Searching)
    monkeypatch.setattr(
        cli, "_preflight", lambda *_: (evaluation.verify_benchmark(), checked, experiment)
    )
    monkeypatch.setattr(cli, "_vectors", lambda *_: None)
    monkeypatch.setattr(corpus, "verify_corpus", lambda *_: checked)
    monkeypatch.setattr(store, "require_schema", lambda *_: None)
    monkeypatch.setattr(store, "_destination", lambda _: store.Destination("h", 1, "d", "s", 1))
    monkeypatch.setattr(store, "_exists", lambda *_: True)

    def invoke(double, *arguments, retriever=Searching, command="evaluate-dev"):
        def cohere_client(*, authorized, **options):
            return factory(
                authorized=authorized,
                environ={providers.API_KEY_VARIABLE: "synthetic-test-key"},
                httpx_client=httpx.Client(transport=httpx.MockTransport(double.handle)),
                **options,
            )

        monkeypatch.setattr(providers, "cohere_client", cohere_client)
        monkeypatch.setattr(cli, "Retriever", retriever)
        return cli.main([command, *PAID, "--output", str(tmp_path), *arguments])

    return SimpleNamespace(db=db, invoke=invoke, output=tmp_path)


def _stopped(run, error: str) -> tuple[dict, dict]:
    """The run is FAILED with its evidence and no result. Returns the case that stopped it and
    its last call."""
    outcome = run.db.outcome
    assert run.db.history == ["RUNNING", "FAILED"]
    assert outcome["error"] == error and outcome["evidence_only"]
    assert "strategies" not in outcome and not list(run.output.iterdir())
    *before, last = outcome["cases"]
    assert {case["execution_status"] for case in before} <= {"OK"}
    assert last["execution_status"] == "ABORTED" and last["error"] == error
    return last, last["provider_calls"][-1]


# --------------------------------------------------------------------------- the successful run


def test_a_clean_dev_run_makes_36_query_embeddings_and_12_rerankings(run):
    double = Double()

    assert run.invoke(double) == 0

    paths = [path for path, _ in double.requests]
    assert (paths.count("/v2/embed"), paths.count("/v2/rerank")) == (36, 12)
    assert len(paths) == TOTAL == 48
    assert run.db.history == ["RUNNING", "SUCCEEDED"]
    assert run.db.outcome["billing"]["calls_with_reported_billing"] == 48
    assert run.db.outcome["billing"]["calls_with_unknown_billing"] == 0
    assert len(list(run.output.iterdir())) == 2


@pytest.mark.parametrize(
    "strategies, requests",
    [("lexical", 0), ("dense", 12), ("hybrid,hybrid", 12), ("rerank", 24)],
)
def test_each_strategy_alone_makes_its_own_calls(run, strategies, requests):
    double = Double()

    assert run.invoke(double, "--strategies", strategies) == 0

    assert len(double.requests) == requests and run.db.history[-1] == "SUCCEEDED"


# --------------------------------------------------------------------------- provider failures


@pytest.mark.parametrize("status", [401, 402, 403, 404, 429, 500, 502, 503, 504])
def test_an_http_error_of_an_embedding_stops_the_run(run, status):
    double = Double({("embed", 14): http(status)})  # the second case of C

    assert run.invoke(double) == 3

    assert len(double.requests) == 14  # one attempt, and nothing after it
    case, call = _stopped(run, "EmbeddingError")
    assert (case["strategy"], call["status"], call["http_status"]) == ("hybrid", "FAILED", status)
    assert case["provider_error"]["operation"] == "embed"
    assert run.db.outcome["billing"]["provider_errors"] == 1
    assert run.db.outcome["billing"]["calls_with_reported_billing"] == 13  # what came before
    assert len(run.db.outcome["cases"]) == 12 + 12 + 2


@pytest.mark.parametrize("kind", [httpx.ReadTimeout, httpx.ConnectError])
def test_a_timeout_or_a_lost_connection_stops_the_run_without_a_retry(run, kind):
    double = Double({("embed", 1): raising(kind)})

    assert run.invoke(double) == 3

    assert len(double.requests) == 1
    _, call = _stopped(run, "EmbeddingError")
    assert (call["status"], call["sent"], call["responded"]) == ("FAILED", True, False)
    assert call["http_status"] is None


@pytest.mark.parametrize(
    "failure", [http(429), http(500), raising(httpx.ReadTimeout)], ids=["429", "500", "timeout"]
)
def test_an_error_of_a_reranking_runs_no_later_case(run, failure):
    double = Double({("rerank", 2): failure})

    assert run.invoke(double) == 3

    assert len(double.requests) == 12 + 12 + 4
    case, call = _stopped(run, "RerankError")
    assert (call["operation"], call["status"]) == ("rerank", "FAILED")
    assert case["case_id"] == evaluation.load_cases("dev")[1].case_id
    assert len(run.db.outcome["cases"]) == 36 + 2


def test_an_unusable_answer_stops_the_run(run):
    def wrong_dimension(request, response):
        body = json.loads(response.content)
        body["embeddings"]["float"] = [[1.0]]
        return httpx.Response(200, json=body)

    double = Double({("embed", 2): wrong_dimension})

    assert run.invoke(double) == 3

    assert len(double.requests) == 2
    _stopped(run, "EmbeddingError")


def test_a_database_failure_in_a_case_stops_the_run(run):
    class Broken(Searching):
        def _run(self, outcome, filters):
            if outcome.strategy is Strategy.HYBRID:
                raise psycopg.OperationalError("synthetic")
            super()._run(outcome, filters)

    double = Double()

    assert run.invoke(double, retriever=Broken) == 2

    assert len(double.requests) == 12 and run.db.history == ["RUNNING", "FAILED"]
    assert run.db.outcome["cases"][-1]["execution_status"] == "ABORTED"


# --------------------------------------------------------------------------- undetermined bills

UNDETERMINED = {
    "absent": None,
    "meta-null": "null",
    "units-null": '{"billed_units": null}',
    "empty": '{"billed_units": {}}',
    "not-units": '{"billed_units": "abc"}',
    "text": '{"billed_units": {"input_tokens": "x", "search_units": "x"}}',
    "negative": '{"billed_units": {"input_tokens": -1, "search_units": -1}}',
    "nan": '{"billed_units": {"input_tokens": NaN, "search_units": NaN}}',
    "other-units": '{"billed_units": {"images": 1, "output_tokens": 3}}',
}


@pytest.mark.parametrize("value", UNDETERMINED.values(), ids=UNDETERMINED)
@pytest.mark.parametrize("kind, number, sent", [("embed", 1, 1), ("rerank", 1, 26)])
def test_a_success_without_a_determined_bill_stops_the_run(run, value, kind, number, sent):
    double = Double({(kind, number): meta(value)})

    assert run.invoke(double) == 3

    assert len(double.requests) == sent
    _, call = _stopped(run, "UnknownBillingError")
    assert (call["operation"], call["status"], call["billing_reported"]) == (
        kind,
        "SUCCEEDED",
        False,
    )
    assert run.db.outcome["billing"]["calls_with_unknown_billing"] == 1
    assert run.db.outcome["billing"]["provider_errors"] == 0


def test_search_units_do_not_say_what_an_embedding_consumed(run):
    double = Double({("embed", 1): meta('{"billed_units": {"search_units": 1}}')})

    assert run.invoke(double) == 3

    assert len(double.requests) == 1
    _stopped(run, "UnknownBillingError")


@pytest.mark.parametrize(
    "kind, units",
    [
        ("embed", '{"input_tokens": 0}'),
        ("rerank", '{"search_units": 0}'),
        ("rerank", '{"input_tokens": 0}'),
        ("rerank", '{"search_units": 1}'),
        ("rerank", '{"input_tokens": 11}'),
    ],
)
def test_a_reported_count_even_zero_is_a_known_bill(run, kind, units):
    double = Double({(kind, 1): meta(f'{{"billed_units": {units}}}')})

    assert run.invoke(double) == 0

    assert len(double.requests) == TOTAL and run.db.history[-1] == "SUCCEEDED"
    assert run.db.outcome["billing"]["calls_with_unknown_billing"] == 0


# --------------------------------------------------------------------------- FAILED stays FAILED


def test_a_failed_run_cannot_be_saved_or_closed_again(run):
    assert run.invoke(Double({("embed", 1): http(500)})) == 3
    kept = copy.deepcopy(run.db.outcome)

    for write in (
        lambda: store.finish_run(run.db, run.db.run_id, "SUCCEEDED", {}),
        lambda: store.save_progress(run.db, run.db.run_id, {}),
    ):
        with pytest.raises(store.ProgressNotSavedError):
            write()

    assert (run.db.status, run.db.outcome) == ("FAILED", kept)


def test_a_run_that_cannot_be_closed_keeps_its_evidence_and_its_cause(run, capsys):
    run.db.cannot_close = True

    assert run.invoke(Double({("rerank", 1): http(402)})) == 3  # not the database error: 2

    assert run.db.history == ["RUNNING"]  # no result: only SUCCEEDED is one
    assert run.db.outcome["cases"][-1]["execution_status"] == "ABORTED"
    assert run.db.outcome["billing"]["provider_errors"] == 1
    assert "HTTP 402" in capsys.readouterr().err


# --------------------------------------------------------------------------- call limits


@pytest.mark.parametrize(
    "strategy, calls, sent",
    [
        ("lexical", ["embed"], 0),
        ("dense", ["embed", "embed"], 1),
        ("dense", ["embed", "rerank"], 1),
        ("rerank", ["embed", "rerank", "rerank"], 2),
    ],
)
def test_a_call_beyond_those_of_the_strategy_is_not_sent(run, strategy, calls, sent):
    class Greedy(Searching):
        def __init__(self, conninfo, config, **adapters) -> None:
            super().__init__(conninfo, config, **adapters)
            if not self.embeddings:  # lexical is built without providers
                args = cli._parser().parse_args(["evaluate-dev", *PAID])
                self.embeddings, self.reranker = cli._cohere(config, args)

        def calls(self, query, strategy):
            for name in calls:
                getattr(self, name)(query)

    double = Double()

    assert run.invoke(double, "--strategies", strategy, retriever=Greedy) == 3

    assert len(double.requests) == sent
    _, call = _stopped(run, "CallLimitError")
    assert (call["status"], call["sent"]) == ("REFUSED", False)


def test_the_corpus_of_the_benchmark_fits_in_one_embedding_batch():
    documents, problems = corpus.expected_corpus(CONFIG, evaluation.verify_benchmark())

    units = sum(len(document["units"]) for document in documents.values())
    assert not problems and units == 50 <= CONFIG.embedding.batch_size


# --------------------------------------------------------------------------- embed

# One text per batch.
ONE_BY_ONE = CONFIG.model_copy(
    update={"embedding": CONFIG.embedding.model_copy(update={"batch_size": 1})}
)


class Embedding:
    """An external provider: it records its call. ``answers``: per call, the billed units it
    reports, or an exception to raise."""

    name = "cohere"
    index_model = "embed-v5.0-pro"
    query_model = "embed-v5.0-fast"
    boundary = None
    parameters = MappingProxyType({})

    def __init__(self, *answers) -> None:
        self.answers, self.calls = answers, 0

    @property
    def sdk_settings(self):  # it has a client: it is not in process
        return {}

    def embed(self, texts, *, input_type):
        answer = self.answers[self.calls]
        self.calls += 1
        with billing.provider_call("embed") as call:
            call.send()
            if isinstance(answer, Exception):
                raise answer
            call.answered(answer)
        vectors = [[1.0] + [0.0] * (DIMENSION - 1) for _ in texts]
        return providers.EmbeddingResponse(vectors, self.index_model, input_type, answer)


@pytest.fixture
def embedding(monkeypatch):
    """``embed`` over three pending texts and a database double."""
    db = Runs()
    db.rows = [(sha, f"synthetic text {sha}", None) for sha in ("a", "b", "c")]
    index = SimpleNamespace(problems=(), missing=(), require=lambda *a, **k: None)
    monkeypatch.setattr(store, "_exists", lambda *_: True)
    monkeypatch.setattr(store, "require_schema", lambda *_: None)
    monkeypatch.setattr(store, "_embed_lock", lambda *_: nullcontext())
    monkeypatch.setattr(store, "inspect_index", lambda *_: index)
    monkeypatch.setattr(store, "blocked_batches", lambda *_: [])
    monkeypatch.setattr(cli, "_connect", lambda: db)
    monkeypatch.setattr(cli, "load_config", lambda _: ONE_BY_ONE)

    ordinary = store.embed_index

    def invoke(provider, *, max_calls=None, command=("embed", *PAID)):
        monkeypatch.setattr(cli, "_providers", lambda *_: (provider, None))
        monkeypatch.setattr(
            store,
            "embed_index",
            lambda *a, **k: ordinary(*a, **{"max_calls": max_calls, **k}),
        )
        return cli.main(list(command))

    return SimpleNamespace(db=db, invoke=invoke)


@pytest.mark.parametrize("units", [{}, {"images": 1}], ids=["none", "other-units"])
def test_embed_keeps_the_paid_vectors_and_stops_at_an_undetermined_bill(embedding, units):
    provider = Embedding({"input_tokens": 7}, units, {"input_tokens": 7})

    assert embedding.invoke(provider) == 3

    assert provider.calls == 2  # the third batch is never sent
    assert embedding.db.history == ["RUNNING", "FAILED"]
    assert embedding.db.outcome["error"] == "UnknownBillingError"
    assert [row[0] for row in embedding.db.vectors] == ["a", "b"]
    second = embedding.db.outcome["provider_calls"][1]
    assert (second["batch_state"], second["billing_reported"]) == ("STORED", False)


def test_embed_stops_at_the_first_provider_error(embedding):
    provider = Embedding(providers.EmbeddingError("synthetic"), {"input_tokens": 7})

    assert embedding.invoke(provider) == 3

    assert provider.calls == 1 and embedding.db.vectors == []
    assert embedding.db.history == ["RUNNING", "FAILED"]


def test_embed_takes_a_reported_zero_as_known(embedding):
    provider = Embedding(*[{"input_tokens": 0}] * 3)

    assert embedding.invoke(provider) == 0

    assert provider.calls == 3 and embedding.db.history == ["RUNNING", "SUCCEEDED"]
    assert embedding.db.outcome["billing"]["calls_with_unknown_billing"] == 0


# --------------------------------------------------------------------------- open charges (M1)

PRO = {"provider": "cohere", "model": "embed-v5.0-pro"}


def _embed_call(batch=1, *, billed=False, state="STORED", sent=True) -> dict:
    return {
        "batch": batch,
        "batch_state": state,
        "operation": "embed",
        "status": "SUCCEEDED" if state == "STORED" else "IN_FLIGHT",
        "sent": sent,
        "billing_reported": billed,
        "billed_units": {"input_tokens": 7} if billed else {},
        "content_sha256": [],
        "sent_at": "2026-12-01T00:00:00+00:00",
    }


def _dev_case(*, billed: bool) -> dict:
    call = {
        "case_id": "V2-DEV-001",
        "strategy": "dense",
        "operation": "embed",
        "status": "SUCCEEDED",
        "sent": True,
        "billing_reported": billed,
        "billed_units": {"input_tokens": 7} if billed else {},
    }
    return {"case_id": "V2-DEV-001", "provider_calls": [call]}


def _seed_evaluation(db, name, status: str, *, billed: bool, where: str = "cases") -> str:
    case = _dev_case(billed=billed)
    if where == "cases":
        outcome = {"cases": [case]}
    elif where == "open_calls":  # abandoned in the middle of a case
        outcome = {"cases": [], "open_calls": case["provider_calls"]}
    else:  # the report of a finished run
        outcome = {"strategies": {"B": {"cases": [case]}}}
    return db.seed("EVALUATE", status, {"set": name}, outcome)


def _seed_dev(db, status: str, *, billed: bool, where: str = "cases") -> str:
    return _seed_evaluation(db, "dev", status, billed=billed, where=where)


def _listing() -> str:
    """The digest that ``reconcile`` shows now."""
    with cli._connect() as conn:
        return ledger.listing_digest(store.open_charges(conn))


def _reconcile(*runs: str, reason: str = "checked in the dashboard", listing: str = "") -> int:
    """``listing``: of an earlier look; by default, of the look that was just taken."""
    named = [part for run_id in runs for part in ("--run", run_id)]
    confirmed = ["--listing", listing or _listing(), "--reason", reason, "--confirm"]
    return cli.main(["reconcile", *named, *confirmed])


def test_stored_vectors_of_unknown_billing_stop_dev_before_any_call(run, capsys):
    stopped = run.db.seed("EMBED", "FAILED", PRO, {"provider_calls": [_embed_call()]})
    double = Double()

    assert run.invoke(double) == 3

    assert double.requests == [] and run.db.count() == 1  # no attempt was even opened
    error = capsys.readouterr().err
    assert stopped in error and "reconcile" in error


@pytest.mark.parametrize("status", ["SUCCEEDED", "FAILED", "RUNNING"])
def test_an_unknown_embed_call_of_any_state_stops_dev(run, status):
    call = _embed_call(state="IN_FLIGHT")
    run.db.seed("EMBED", status, PRO, {"provider_calls": [call]})
    double = Double()

    assert run.invoke(double) == 3 and double.requests == []


def test_repeating_embed_after_an_unknown_bill_stays_failed_and_sends_nothing(embedding, capsys):
    units = [{"input_tokens": 7}, {}, {"input_tokens": 7}]
    assert embedding.invoke(Embedding(*units)) == 3
    first = copy.deepcopy(embedding.db.outcome["provider_calls"])
    space = providers.check_compatible(Embedding.index_model, Embedding.query_model)
    embedding.db.rows = [(sha, "synthetic", space) for sha, _, _ in embedding.db.rows]

    again = Embedding()  # any call would fail: it has no answer
    for _ in range(2):
        assert embedding.invoke(again) == 3

    assert again.calls == 0 and embedding.db.status == "FAILED"
    assert embedding.db.outcome["error"] == "UnreconciledChargesError"
    kept = embedding.db.db.execute(
        "SELECT outcome FROM retrieval_runs ORDER BY started_at LIMIT 1"
    ).fetchone()[0]
    assert json.loads(kept)["provider_calls"] == first  # the answer and its doubt, as they were


def test_a_reconciliation_names_the_run_and_the_operator_and_invents_no_amount(
    run, monkeypatch, capsys
):
    monkeypatch.setattr(cli, "_operator", lambda: "operator")
    stopped = run.db.seed("EMBED", "FAILED", PRO, {"provider_calls": [_embed_call()]})

    assert cli.main(["reconcile"]) == 0  # inspects only
    assert stopped in capsys.readouterr().out and run.db.count() == 1
    assert _reconcile(stopped, reason="7 tokens seen, invoice 12") == 0

    settings, outcome = run.db.settings, run.db.outcome
    assert (settings["operation"], settings["os_user"]) == ("RECONCILE", "operator")
    assert settings["reason"] == "7 tokens seen, invoice 12" and run.db.status == "SUCCEEDED"
    assert outcome["calls"] == [f"{stopped}:1"]
    assert outcome["reconciled_runs"][0]["run_id"] == stopped
    assert outcome["reconciled_runs"][0]["calls"][0]["billed_units"] == {}
    assert "billing" not in outcome  # nothing is counted as billed, and nothing as zero
    original = run.db.db.execute(
        "SELECT status, outcome FROM retrieval_runs WHERE run_id = ?", (stopped,)
    ).fetchone()
    assert (
        original[0] == "FAILED"
        and not json.loads(original[1])["provider_calls"][0]["billing_reported"]
    )
    assert run.invoke(Double()) == 0  # the charge is closed: DEV may be paid


@pytest.mark.parametrize(
    "arguments",
    [
        ["--run", "{run}", "--listing", "x", "--reason", "x"],
        ["--run", "{run}", "--listing", "x", "--confirm"],
        ["--run", "{run}", "--listing", "x", "--reason", "  ", "--confirm"],
        ["--run", "{run}", "--reason", "x", "--confirm"],
        ["--confirm"],
        ["--reason", "x"],
        ["--listing", "x"],
    ],
)
def test_a_reconciliation_needs_run_reason_and_confirmation(run, arguments):
    stopped = run.db.seed("EMBED", "FAILED", PRO, {"provider_calls": [_embed_call()]})

    assert cli.main(["reconcile", *[a.format(run=stopped) for a in arguments]]) == 1

    assert run.db.count() == 1


def test_only_an_open_run_is_reconciled_and_only_the_calls_it_had(run):
    stopped = run.db.seed("EMBED", "FAILED", PRO, {"provider_calls": [_embed_call()]})

    assert _reconcile(str(uuid.uuid4())) == 3 and run.db.count() == 1
    assert _reconcile(stopped) == 0
    assert _reconcile(stopped) == 3 and run.db.count() == 2  # nothing left to cover

    later = json.dumps({"provider_calls": [_embed_call(), _embed_call(2)]})
    run.db.db.execute("UPDATE retrieval_runs SET outcome = ? WHERE run_id = ?", (later, stopped))
    double = Double()
    assert run.invoke(double) == 3 and double.requests == []  # the second call is not covered


def test_a_run_that_is_still_sending_is_not_reconciled(run):
    running = run.db.seed("EMBED", "RUNNING", PRO, {"provider_calls": [_embed_call()]})
    run.db.locks["fac-paid-calls/1"] = object()  # another session holds it

    assert _reconcile(running) == 3

    assert run.db.count() == 1


# --------------------------------------------------------------------------- repeating DEV (M2)


@pytest.mark.parametrize("status", ["FAILED", "RUNNING"])
@pytest.mark.parametrize("where", ["cases", "open_calls"])
def test_an_earlier_dev_with_open_calls_stops_the_next_even_if_authorised(run, status, where):
    earlier = _seed_dev(run.db, status, billed=False, where=where)
    double = Double()

    assert run.invoke(double) == 3
    assert run.invoke(double, "--repeat-of", earlier, "--reason", "again") == 3

    assert double.requests == [] and run.db.count() == 1


@pytest.mark.parametrize("status", ["FAILED", "RUNNING", "SUCCEEDED"])
def test_a_paid_dev_is_not_repeated_by_accident(run, status, capsys):
    where = "report" if status == "SUCCEEDED" else "cases"
    earlier = _seed_dev(run.db, status, billed=True, where=where)
    double = Double()

    assert run.invoke(double) == 3

    assert double.requests == [] and run.db.count() == 1
    error = capsys.readouterr().err
    assert earlier in error and "48" in error and "36 embed, 12 rerank" in error


def test_running_dev_twice_pays_once(run):
    double = Double()
    assert run.invoke(double) == 0

    assert run.invoke(double) == 3

    assert len(double.requests) == TOTAL and run.db.count() == 1


@pytest.mark.parametrize(
    "arguments",
    [
        ["--repeat-of", "{run}"],
        ["--repeat-of", "{run}", "--reason", "  "],
        ["--repeat-of", str(uuid.UUID(int=0)), "--reason", "x"],
        ["--reason", "x"],
    ],
)
def test_an_incomplete_authorisation_sends_nothing(run, arguments):
    earlier = _seed_dev(run.db, "FAILED", billed=True)
    double = Double()

    assert run.invoke(double, *[a.format(run=earlier) for a in arguments]) == 3

    assert double.requests == [] and run.db.count() == 1


def test_an_authorised_repetition_is_recorded_before_the_first_call(run, monkeypatch):
    monkeypatch.setattr(cli, "_operator", lambda: "operator")
    earlier = _seed_dev(run.db, "FAILED", billed=True)
    seen = []

    def note(request, response):
        seen.append(run.db.settings["attempt"])
        return response

    double = Double({("embed", 1): note})

    assert run.invoke(double, "--repeat-of", earlier, "--reason", "provider outage") == 0

    attempt = run.db.settings["attempt"]
    assert seen == [attempt] and len(double.requests) == TOTAL
    assert (attempt["number"], attempt["repeat_of"]) == (2, earlier)
    assert (attempt["reason"], attempt["os_user"]) == ("provider outage", "operator")
    assert attempt["planned_calls"] == {"embed": 36, "rerank": 12}
    assert attempt["previous_runs"] == [{"run_id": earlier, "status": "FAILED", "sent_calls": 1}]
    # The authorisation is of that run: it does not serve a third time.
    assert run.invoke(double, "--repeat-of", earlier, "--reason", "provider outage") == 3
    assert len(double.requests) == TOTAL


def test_a_dev_that_sent_nothing_needs_no_authorisation(run):
    run.db.seed("EVALUATE", "FAILED", {"set": "dev"}, {"cases": []})

    assert run.invoke(Double()) == 0


def test_free_strategies_are_not_held_by_open_charges(run):
    _seed_dev(run.db, "FAILED", billed=False)

    assert run.invoke(Double(), "--strategies", "lexical") == 0


def test_a_second_dev_at_the_same_time_sends_nothing(run, capsys):
    other = Double()
    codes = []

    def meanwhile(request, response):
        run.db.session, mine = object(), run.db.session  # the second process
        codes.append(run.invoke(other))
        run.db.session = mine
        return response

    double = Double({("embed", 1): meanwhile})

    assert run.invoke(double) == 0

    assert codes == [3] and other.requests == [] and run.db.count() == 1
    assert len(double.requests) == TOTAL and run.db.locks == {}
    assert "another paid operation" in capsys.readouterr().err


def test_the_dev_lock_is_taken_before_earlier_runs_are_read(run):
    statements = []
    execute = run.db.execute

    def record(statement, parameters=None):
        statements.append(statement)
        return execute(statement, parameters)

    run.db.execute = record

    assert run.invoke(Double()) == 0

    lock = next(i for i, s in enumerate(statements) if "pg_try_advisory_lock" in s)
    read = next(i for i, s in enumerate(statements) if "run_type IN" in s)
    opened = next(i for i, s in enumerate(statements) if s.startswith("INSERT"))
    assert lock < read < opened and "pg_advisory_unlock" in statements[-1]


# --------------------------------------------------------------------------- partial runs (M4)


def _markdown(run) -> str:
    [path] = run.output.glob("*.md")
    return path.read_text("utf-8")


def test_an_explicit_lexical_run_is_valid_and_says_it_is_partial(run):
    assert run.invoke(Double(), "--strategies", "lexical") == 0

    shown = _markdown(run)
    assert "**EJECUCIÓN PARCIAL**: 1 de 4 estrategias" in shown
    assert "Ejecutadas: A `lexical`." in shown
    assert "Solicitadas y pendientes: ninguna." in shown
    assert "No solicitadas: B `dense`, C `hybrid`, D `rerank`." in shown


def test_missing_authorisation_leaves_pending_strategies_and_exits_4(run):
    code = cli.main(["evaluate-dev", "--output", str(run.output)])  # neither flag

    assert code == 4
    shown = _markdown(run)
    assert "EJECUCIÓN PARCIAL" in shown
    assert "Solicitadas y pendientes: B `dense`, C `hybrid`, D `rerank`." in shown


def test_a_complete_run_is_not_called_partial(run):
    assert run.invoke(Double()) == 0

    shown = _markdown(run)
    assert "PARCIAL" not in shown
    assert "Ejecutadas: A `lexical`, B `dense`, C `hybrid`, D `rerank`." in shown


def test_report_does_not_let_a_later_partial_run_hide_the_complete_one(run, capsys):
    assert run.invoke(Double()) == 0
    complete = run.db.run_id
    assert run.invoke(Double(), "--strategies", "lexical") == 0
    partial = run.db.run_id
    for path in run.output.iterdir():
        path.unlink()
    capsys.readouterr()

    assert cli.main(["report", "--output", str(run.output)]) == 0

    assert [p.name for p in run.output.glob("*.md")] == [f"dev-{complete}.md"]
    printed = capsys.readouterr().out
    assert f"{partial} (REAL y PARCIAL)" in printed and "más recientes" in printed
    assert cli.main(["report", "--run-id", partial, "--output", str(run.output)]) == 0
    assert "EJECUCIÓN PARCIAL" in (run.output / f"dev-{partial}.md").read_text("utf-8")


def test_a_later_partial_attempt_does_not_hide_the_complete_one(run, capsys):
    """Both paid: the partial one has the higher attempt number and still is not chosen."""
    assert run.invoke(Double()) == 0
    complete = run.db.run_id
    again = ["--repeat-of", complete, "--reason", "synthetic"]
    assert run.invoke(Double(), "--strategies", "dense", *again) == 0
    for path in run.output.iterdir():
        path.unlink()
    capsys.readouterr()

    assert cli.main(["report", "--output", str(run.output)]) == 0

    assert [p.name for p in run.output.glob("*.md")] == [f"dev-{complete}.md"]
    assert f"{ledger.repetition_run_id(complete)} (REAL y PARCIAL)" in capsys.readouterr().out


# --------------------------------------------------------------------------- two errors (L1)


def _fails_on_abort(outcome: dict) -> bool:
    return any(c["execution_status"] == "ABORTED" for c in outcome.get("cases", []))


def test_a_close_failure_is_shown_with_the_provider_error(run, capsys):
    run.db.cannot_close = True

    assert run.invoke(Double({("embed", 1): http(402)})) == 3

    error = capsys.readouterr().err
    assert "HTTP 402" in error and "could not be closed (OperationalError)" in error
    assert error.index("HTTP 402") < error.index("could not be closed")
    assert "synthetic-test-key" not in error


def test_an_unsaved_case_and_an_unclosed_run_keep_the_original_error(run, capsys):
    run.db.cannot_close = True
    run.db.fail_save = _fails_on_abort

    assert run.invoke(Double({("embed", 1): http(500)})) == 3

    error = capsys.readouterr().err
    assert "HTTP 500" in error and "could not be saved (OperationalError)" in error
    assert "could not be closed (OperationalError)" in error


def test_without_a_connection_the_second_error_is_said_not_to_be_persisted(run, capsys):
    def lost(request, response):
        run.db.closed = True
        return httpx.Response(503, json={"message": "synthetic"})

    assert run.invoke(Double({("embed", 1): lost})) == 3

    error = capsys.readouterr().err
    assert "HTTP 503" in error and "there is no connection" in error
    assert "not persisted" in error and run.db.status == "RUNNING"


def test_a_call_that_cannot_be_recorded_as_failed_shows_both_causes(run, capsys):
    run.db.fail_save = lambda outcome: any(
        c["status"] == "FAILED" for c in outcome.get("open_calls", [])
    )

    assert run.invoke(Double({("embed", 1): http(401)})) == 2  # the storage failure stops it

    error = capsys.readouterr().err
    assert "could not be recorded" in error
    assert "Causa inicial: EmbeddingError: cohere embed failed" in error and "HTTP 401" in error


def test_a_database_error_in_the_chain_shows_only_its_class(run, capsys):
    def secret(outcome):
        if any(c["status"] == "IN_FLIGHT" for c in outcome.get("open_calls", [])):
            raise psycopg.OperationalError("password=hunter2")
        return False

    run.db.fail_save = secret

    assert run.invoke(Double()) == 2

    error = capsys.readouterr().err
    assert "OperationalError" in error and "hunter2" not in error


# --------------------------------------------------------------------------- one corpus batch (L4)


def test_a_corpus_of_more_than_one_batch_is_refused_before_sending(embedding, capsys):
    provider = Embedding()

    assert embedding.invoke(provider, max_calls=store.MAX_CORPUS_CALLS) == 3

    assert provider.calls == 0 and embedding.db.vectors == []
    assert embedding.db.outcome["request_plan"] == {
        "batch_size": 1,
        "pending_texts": 3,
        "planned_calls": 3,
        "max_calls": 1,
    }
    assert "provider_calls" not in embedding.db.outcome and embedding.db.status == "FAILED"
    assert "3 embed calls and at most 1" in capsys.readouterr().err


def test_a_corpus_of_one_batch_is_embedded_once(embedding, monkeypatch, capsys):
    monkeypatch.setattr(cli, "load_config", lambda _: CONFIG)
    provider = Embedding({"input_tokens": 7})

    assert embedding.invoke(provider, max_calls=store.MAX_CORPUS_CALLS) == 0

    assert provider.calls == 1 and len(embedding.db.vectors) == 3
    assert embedding.db.outcome["request_plan"]["planned_calls"] == 1
    assert embedding.db.outcome["calls"] == 1
    assert "1 previstas, 1 hechas" in capsys.readouterr().out


def test_the_limit_of_one_batch_is_the_default():
    assert store.embed_index.__kwdefaults__["max_calls"] == store.MAX_CORPUS_CALLS == 1


# --------------------------------------------------------------------------- the four mutations


@pytest.mark.parametrize("status", ["SUCCEEDED", "FAILED"])
@pytest.mark.parametrize(
    "write",
    [
        lambda db, run_id: store.finish_run(db, run_id, "SUCCEEDED", {"new": 1}),
        lambda db, run_id: store.save_progress(db, run_id, {"new": 1}),
    ],
    ids=["finish_run", "save_progress"],
)
def test_the_statement_itself_leaves_a_closed_run_as_it_is(write, status):
    db = Runs()  # SQLite runs the statement: the condition is the one that the store wrote
    run_id = db.seed("EMBED", status, {}, {"old": 1})

    with pytest.raises(store.ProgressNotSavedError):
        write(db, run_id)

    assert (db.status, db.outcome) == (status, {"old": 1})


def test_the_command_line_connects_in_autocommit(monkeypatch):
    asked = []
    monkeypatch.setattr(cli, "conninfo_from_env", lambda: "synthetic")
    monkeypatch.setattr(psycopg, "connect", lambda *a, **k: asked.append((a, k)))

    cli._connect()

    assert asked == [(("synthetic",), {"autocommit": True})]


def test_nothing_is_sent_if_the_call_cannot_be_saved_first(run):
    run.db.fail_save = lambda outcome: bool(outcome.get("open_calls"))
    double = Double()

    assert run.invoke(double) == 2

    assert double.requests == []


def test_nothing_more_is_sent_if_the_answer_cannot_be_saved(run):
    run.db.fail_save = lambda outcome: any(
        c["status"] == "SUCCEEDED" for c in outcome.get("open_calls", [])
    )
    double = Double()

    assert run.invoke(double) == 2

    assert len(double.requests) == 1 and run.db.status == "FAILED"


@pytest.mark.parametrize("moment, sent", [("IN_FLIGHT", 0), ("SUCCEEDED", 1)])
def test_embed_stops_if_a_call_cannot_be_saved(embedding, monkeypatch, moment, sent):
    embedding.db.fail_save = lambda outcome: any(
        c["status"] == moment for c in outcome.get("provider_calls", [])
    )
    provider = Embedding(*[{"input_tokens": 7}] * 3)
    requests = []

    def sending(call, send=billing.OpenCall.send):
        send(call)
        requests.append(1)  # past the record: the request would leave now

    monkeypatch.setattr(billing.OpenCall, "send", sending)

    assert embedding.invoke(provider) == 2

    assert len(requests) == sent and embedding.db.vectors == []


# --------------------------------------------------------------------------- TEST is gated (M-B)


@pytest.fixture
def compare(run, monkeypatch):
    """``compare-test`` as the command line wires it. Its gates of fingerprint and DEV are not
    what is tested here, and the DEV cases stand in for those of TEST: no TEST query is read."""
    load = evaluation.load_cases
    monkeypatch.setattr(evaluation, "load_cases", lambda name: load("dev"))
    monkeypatch.setattr(cli, "_check_test_gates", lambda *_: None)

    def invoke(double, *arguments, retriever=Searching):
        return run.invoke(double, *arguments, retriever=retriever, command="compare-test")

    return SimpleNamespace(db=run.db, invoke=invoke, output=run.output, dev=run.invoke)


def test_compare_test_records_each_call_before_it_is_sent(compare):
    seen = []

    def look(request, response):
        [call] = [c for c in compare.db.outcome["open_calls"] if c["status"] == "IN_FLIGHT"]
        seen.append((call["operation"], compare.db.status, compare.db.settings["set"]))
        return response

    double = Double({("embed", 1): look, ("rerank", 1): look})

    assert compare.invoke(double) == 0

    assert seen == [("embed", "RUNNING", "test"), ("rerank", "RUNNING", "test")]
    assert len(double.requests) == TOTAL and compare.db.status == "SUCCEEDED"
    attempt = compare.db.settings["attempt"]
    assert attempt["planned_calls"] == {"embed": 36, "rerank": 12} and attempt["number"] == 1
    assert compare.db.outcome["billing"]["calls_with_reported_billing"] == 48


@pytest.mark.parametrize(
    "at, sent",
    [
        ({("embed", 14): http(500)}, 14),
        ({("embed", 1): http(429)}, 1),
        ({("rerank", 2): raising(httpx.ReadTimeout)}, 28),
        ({("embed", 1): meta(None)}, 1),
        ({("rerank", 1): meta('{"billed_units": {}}')}, 26),
    ],
    ids=["embed-500", "embed-429", "rerank-timeout", "embed-unbilled", "rerank-unbilled"],
)
def test_compare_test_stops_at_the_first_failure_or_unknown_bill(compare, at, sent):
    double = Double(at)

    assert compare.invoke(double) == 3

    assert len(double.requests) == sent
    assert compare.db.status == "FAILED" and compare.db.outcome["evidence_only"]
    assert compare.db.outcome["cases"][-1]["execution_status"] == "ABORTED"
    assert "strategies" not in compare.db.outcome and not list(compare.output.iterdir())


@pytest.mark.parametrize("earlier", ["EMBED", "dev", "test"])
def test_an_open_charge_stops_compare_test_before_any_call(compare, earlier):
    if earlier == "EMBED":
        compare.db.seed("EMBED", "FAILED", PRO, {"provider_calls": [_embed_call()]})
    else:
        _seed_evaluation(compare.db, earlier, "FAILED", billed=False)
    double = Double()

    assert compare.invoke(double) == 3

    assert double.requests == [] and compare.db.count() == 1  # not even a TEST run is opened


def test_compare_test_is_repeated_only_with_an_authorisation_that_serves_once(compare, capsys):
    double = Double()
    assert compare.invoke(double) == 0
    first = compare.db.run_id

    assert compare.invoke(double) == 3
    assert "TEST already has 1 paid run(s)" in capsys.readouterr().err
    assert compare.invoke(double, "--repeat-of", first, "--reason", "outage") == 0
    assert compare.db.settings["attempt"]["repeat_of"] == first
    assert compare.invoke(double, "--repeat-of", first, "--reason", "outage") == 3

    assert len(double.requests) == 2 * TOTAL and compare.db.count() == 2


def test_an_authorisation_to_repeat_test_does_not_skip_an_open_charge(compare):
    earlier = _seed_evaluation(compare.db, "test", "FAILED", billed=True)
    compare.db.seed("EMBED", "FAILED", PRO, {"provider_calls": [_embed_call()]})
    double = Double()

    assert compare.invoke(double, "--repeat-of", earlier, "--reason", "x") == 3

    assert double.requests == []


def test_dev_and_test_are_authorised_apart(compare):
    _seed_evaluation(compare.db, "dev", "SUCCEEDED", billed=True, where="report")

    assert compare.invoke(Double()) == 0  # a paid DEV does not count as a paid TEST


@pytest.mark.parametrize("command", ["evaluate-dev", "compare-test"])
def test_compare_test_and_another_evaluation_exclude_each_other(compare, capsys, command):
    other, codes = Double(), []

    def meanwhile(request, response):
        compare.db.session, mine = object(), compare.db.session
        codes.append(compare.dev(other, command=command))
        compare.db.session = mine
        return response

    assert compare.invoke(Double({("embed", 1): meanwhile})) == 0

    assert codes == [3] and other.requests == [] and compare.db.count() == 1
    # By the lock: the charge of the call in flight would refuse it too, and only after it.
    assert "another paid operation" in capsys.readouterr().err


def test_the_most_calls_of_one_test_are_two_hundred(run):
    args = cli._parser().parse_args(["compare-test", *PAID])
    embeddings = SimpleNamespace(name="cohere")
    retrievers = {s: SimpleNamespace(embeddings=embeddings, reranker=embeddings) for s in Strategy}

    assert cli._paid_calls(retrievers, 50) == {"embed": 150, "rerank": 50}
    assert args.repeat_of is None


# --------------------------------------------------------------------------- reconciling TEST (M-C)


def test_reconcile_shows_and_closes_open_test_calls(run, capsys):
    stopped = _seed_evaluation(run.db, "test", "FAILED", billed=False)

    assert cli.main(["reconcile"]) == 0

    listed = capsys.readouterr().out
    assert f"{stopped}: TEST FAILED, 1 llamadas sin conciliar" in listed
    assert "No hay llamadas" not in listed and "search no está en este registro" in listed
    assert _reconcile(stopped) == 0
    [covered] = run.db.outcome["reconciled_runs"]
    assert (covered["kind"], covered["run_id"]) == ("TEST", stopped)
    assert run.db.outcome["calls"] == [f"{stopped}:V2-DEV-001:dense:embed"]
    assert _reconcile(stopped) == 3 and run.db.count() == 2


@pytest.mark.parametrize("earlier, kind", [("EMBED", "EMBED"), ("dev", "DEV"), ("test", "TEST")])
def test_reconcile_says_which_operation_each_run_was(run, capsys, earlier, kind):
    if earlier == "EMBED":
        stopped = run.db.seed("EMBED", "FAILED", PRO, {"provider_calls": [_embed_call()]})
    else:
        stopped = _seed_evaluation(run.db, earlier, "RUNNING", billed=False)

    assert cli.main(["reconcile"]) == 0

    assert f"{stopped}: {kind} " in capsys.readouterr().out


def test_with_nothing_open_reconcile_still_says_what_it_does_not_cover(run, capsys):
    assert cli.main(["reconcile"]) == 0

    shown = capsys.readouterr().out
    assert "de embed, evaluate-dev ni compare-test" in shown
    assert "search no está en este registro" in shown


@pytest.mark.parametrize("status", ["FAILED", "RUNNING"])
def test_only_a_reconciliation_that_succeeded_closes_a_call(run, status):
    stopped = run.db.seed("EMBED", "FAILED", PRO, {"provider_calls": [_embed_call()]})
    run.db.seed("EMBED", status, {"operation": "RECONCILE"}, {"calls": [f"{stopped}:1"]})
    double = Double()

    assert run.invoke(double) == 3 and double.requests == []


def test_the_listing_is_compared_with_what_is_open_under_the_lock(run):
    stopped = run.db.seed("EMBED", "RUNNING", PRO, {"provider_calls": [_embed_call()]})
    execute = run.db.execute

    def as_the_lock_is_taken(statement, parameters=None):
        if "pg_try_advisory_lock" in statement:  # the last call of an embed that just ended
            later = json.dumps({"provider_calls": [_embed_call(), _embed_call(2)]})
            run.db.db.execute(
                "UPDATE retrieval_runs SET outcome = ? WHERE run_id = ?", (later, stopped)
            )
        return execute(statement, parameters)

    seen = _listing()
    run.db.execute = as_the_lock_is_taken

    assert _reconcile(stopped, listing=seen) == 3

    assert run.db.count() == 1


# --------------------------------------------------------------------------- the gate (M-A)


def test_an_evaluation_cannot_be_started_past_the_gate(run, monkeypatch):
    """Whatever calls ``_evaluate``: it reads from the providers whether it pays."""
    run.db.seed("EMBED", "FAILED", PRO, {"provider_calls": [_embed_call()]})
    double = Double()
    assert run.invoke(double) == 3  # wires the client of the double
    args = cli._parser().parse_args(["evaluate-dev", *PAID])
    embeddings, reranker = cli._cohere(CONFIG, args)
    retrievers = {Strategy.DENSE: Searching("", CONFIG, embeddings=embeddings, reranker=reranker)}

    with pytest.raises(ledger.UnreconciledChargesError):
        cli._evaluate(CONFIG, "dev", retrievers, [], run.output)

    assert double.requests == [] and run.db.count() == 1


@pytest.mark.parametrize("strategies", ["dense", "hybrid", "rerank"])
def test_every_paid_strategy_needs_the_authorisation_to_repeat(run, strategies):
    assert run.invoke(Double(), "--strategies", strategies) == 0
    double = Double()

    assert run.invoke(double, "--strategies", strategies) == 3

    assert double.requests == [] and run.db.count() == 1


def test_an_authorisation_is_used_up_even_if_nothing_was_sent(run):
    class Broken(Searching):
        def _run(self, outcome, filters):
            raise psycopg.OperationalError("synthetic")

    earlier = _seed_dev(run.db, "FAILED", billed=True)
    again = ["--repeat-of", earlier, "--reason", "x"]
    double = Double()
    assert run.invoke(double, "--strategies", "dense", *again, retriever=Broken) == 2
    unsent = run.db.run_id

    assert run.invoke(double, *again) == 3
    assert double.requests == [] and run.db.count() == 2
    assert run.invoke(double, "--repeat-of", unsent, "--reason", "x") == 0
    assert run.db.settings["attempt"]["number"] == 3


# --------------------------------------------------------------------------- a failed close (M-E)


def _close_fails_on_success(db):
    """Every call is answered and saved, and the run cannot be marked SUCCEEDED."""
    execute = db.execute

    def refuse(statement, parameters=None):
        if "SET status = %s" in statement and parameters[0] == "SUCCEEDED":
            raise psycopg.OperationalError("password=hunter2")
        return execute(statement, parameters)

    db.execute = refuse


@pytest.mark.parametrize("command, kind", [("evaluate-dev", "DEV"), ("compare-test", "TEST")])
def test_a_run_that_cannot_be_closed_says_what_it_sent(compare, capsys, command, kind):
    _close_fails_on_success(compare.db)
    double = Double()

    assert compare.dev(double, command=command) == 2

    error = capsys.readouterr().err
    assert len(double.requests) == TOTAL and compare.db.status == "RUNNING"
    assert f"run {compare.db.run_id} ({kind}): 48 provider calls sent" in error
    assert "models: embed-v5.0-fast, rerank-v5.0-pro;" in error
    assert "last answered call on record: " in error and "SUCCEEDED at " in error
    assert "calls of unknown billing: 0; persisted status: RUNNING" in error
    assert "check the provider's usage" in error and "not a successful run" in error
    assert "hunter2" not in error and "synthetic-test-key" not in error
    assert not list(compare.output.iterdir())
    assert compare.dev(double, command=command) == 3 and len(double.requests) == TOTAL


def test_an_embed_that_cannot_be_closed_says_what_it_sent(embedding, capsys):
    _close_fails_on_success(embedding.db)

    assert embedding.invoke(Embedding(*[{"input_tokens": 7}] * 3)) == 2

    error = capsys.readouterr().err
    assert f"run {embedding.db.run_id} (EMBED): 3 provider calls sent" in error
    assert "models: embed-v5.0-pro;" in error and "persisted status: RUNNING" in error
    assert "hunter2" not in error


def test_the_diagnosis_without_a_connection_says_the_status_is_unknown(run, capsys):
    def lost(request, response):
        run.db.closed = True
        return httpx.Response(503, json={"message": "synthetic"})

    assert run.invoke(Double({("embed", 2): lost})) == 3

    error = capsys.readouterr().err
    assert "2 provider calls sent" in error and "calls of unknown billing: 1" in error
    assert "persisted status: unknown, it could not be read" in error


# --------------------------------------------------------------------------- the report (M-F)


def _later(run, report: dict, *, simulated: bool, labels: str = "ABCD") -> str:
    """A later finished DEV with this report, changed as asked."""
    report = report | {
        "run_id": str(uuid.uuid4()),
        "strategies": {
            label: value | {"simulated_provider": simulated and label != "A"}
            for label, value in report["strategies"].items()
            if label in labels
        },
    }
    run.db.started += 1
    run.db.db.execute(
        "INSERT INTO retrieval_runs VALUES (?, 'EVALUATE', 'SUCCEEDED', ?, 'now', NULL, ?, ?)",
        (report["run_id"], run.db.started, '{"set": "dev"}', json.dumps(report)),
    )
    return report["run_id"]


def _reported(run, capsys, *arguments) -> tuple[str, str]:
    for path in run.output.iterdir():
        path.unlink()
    capsys.readouterr()
    assert cli.main(["report", "--output", str(run.output), *arguments]) == 0
    [path] = run.output.glob("*.json")
    return path.stem.removeprefix("dev-"), capsys.readouterr().out


@pytest.mark.parametrize("real", ["ABCD", "B"], ids=["complete", "partial"])
def test_a_later_simulation_does_not_hide_a_real_evaluation(run, capsys, real):
    strategies = "dense" if real == "B" else "lexical,dense,hybrid,rerank"
    assert run.invoke(Double(), "--strategies", strategies) == 0
    chosen = run.db.run_id
    simulated = _later(run, run.db.outcome, simulated=True)

    shown, printed = _reported(run, capsys)

    assert shown == chosen and f"run_id {chosen}: ejecución REAL" in printed
    assert f"{simulated} (SIMULADA" in printed and "no miden calidad" not in printed


def test_without_attempt_numbers_a_simulation_still_does_not_hide_a_real_one(run, capsys):
    assert run.invoke(Double()) == 0
    report = run.db.outcome
    run.db.db.execute("DELETE FROM retrieval_runs")
    real = _later(run, report, simulated=False)
    simulated = _later(run, report, simulated=True)

    shown, printed = _reported(run, capsys)

    assert shown == real and f"{simulated} (SIMULADA y COMPLETA)" in printed


def test_with_only_simulations_the_report_says_so(run, capsys):
    assert run.invoke(Double()) == 0
    report = run.db.outcome
    run.db.db.execute("DELETE FROM retrieval_runs")
    complete = _later(run, report, simulated=True)
    partial = _later(run, report, simulated=True, labels="AB")

    shown, printed = _reported(run, capsys)

    assert shown == complete and "Solo hay resultados simulados de dev" in printed
    assert f"{partial} (SIMULADA y PARCIAL)" in printed
    assert "Ejecución SIMULADA: no mide calidad." in printed
    shown, printed = _reported(run, capsys, "--run-id", partial)
    assert shown == partial and "Es una simulación" in printed and "más recientes" not in printed


def test_an_unknown_run_id_is_not_replaced_by_another(run, capsys):
    assert run.invoke(Double()) == 0
    missing = str(uuid.uuid4())

    assert cli.main(["report", "--run-id", missing, "--output", str(run.output)]) == 3

    assert f"con run_id {missing}" in capsys.readouterr().err


# --------------------------------------------------------------------------- embed (F)


@pytest.mark.parametrize("charge", ["dev", "test", "other-model", "other-texts"])
def test_embed_sends_no_new_text_while_any_charge_is_open(embedding, charge):
    if charge in ("dev", "test"):
        _seed_evaluation(embedding.db, charge, "FAILED", billed=False)
    else:
        model = "embed-other" if charge == "other-model" else PRO["model"]
        call = _embed_call(state="IN_FLIGHT")
        embedding.db.seed("EMBED", "RUNNING", PRO | {"model": model}, {"provider_calls": [call]})
    provider = Embedding()

    assert embedding.invoke(provider) == 3

    assert provider.calls == 0 and embedding.db.outcome["error"] == "UnreconciledChargesError"


def test_embed_with_nothing_to_send_is_not_held_by_the_charges_of_others(embedding):
    space = providers.check_compatible(Embedding.index_model, Embedding.query_model)
    embedding.db.rows = [(sha, "synthetic", space) for sha, _, _ in embedding.db.rows]
    _seed_evaluation(embedding.db, "dev", "FAILED", billed=False)

    assert embedding.invoke(Embedding()) == 0


def test_embed_does_not_run_beside_another_paid_operation(embedding, capsys):
    embedding.db.locks["fac-paid-calls/1"] = object()
    provider = Embedding()

    assert embedding.invoke(provider) == 3

    assert provider.calls == 0 and embedding.db.count() == 0
    assert "another paid operation" in capsys.readouterr().err


def _resend(embedding, monkeypatch, provider):
    """The confirmed resend of the texts a and b, with its plan stubbed."""
    target = store.Destination("h", 1, "d", "s", 1)
    batch = {"ref": "earlier:1", "pending_sha256": ["a", "b"]}
    authorised = []

    def authorise(*_):
        authorised.append(True)
        return SimpleNamespace(batches=[batch])

    monkeypatch.setattr(store, "_destination", lambda _: target)
    monkeypatch.setattr(store, "_authorize_resend", authorise)
    monkeypatch.setattr(store, "replace", lambda index, **_: index)  # the index is a stand-in
    confirmation = store.ResendConfirmation("plan", target.target, "tester", ())
    try:
        store.embed_index(embedding.db, CONFIG, provider, resend=confirmation)
    finally:
        provider.authorised = bool(authorised)


@pytest.mark.parametrize("charge", ["dev", "test", "other-model", "stored"])
def test_a_resend_is_stopped_by_a_charge_that_its_plan_does_not_speak_of(
    embedding, monkeypatch, charge
):
    if charge in ("dev", "test"):
        _seed_evaluation(embedding.db, charge, "FAILED", billed=False)
    else:
        model = "embed-other" if charge == "other-model" else PRO["model"]
        state = "STORED" if charge == "stored" else "IN_FLIGHT"
        calls = {"provider_calls": [_embed_call(state=state)]}
        embedding.db.seed("EMBED", "FAILED", PRO | {"model": model}, calls)
    provider = Embedding()

    with pytest.raises(ledger.UnreconciledChargesError):
        _resend(embedding, monkeypatch, provider)

    assert provider.calls == 0 and not provider.authorised


def test_a_resend_is_not_stopped_by_the_batches_that_it_confirms(embedding, monkeypatch):
    call = _embed_call(state="BILLING_UNKNOWN_NOT_STORED")
    embedding.db.seed("EMBED", "FAILED", PRO, {"provider_calls": [call]})
    provider = Embedding({"input_tokens": 7})

    _resend(embedding, monkeypatch, provider)

    assert provider.calls == 1 and provider.authorised


# --------------------------------------------------------------------------- the listing (L1)


def _open_case(number: int, *, billed: bool = False, status: str = "IN_FLIGHT") -> dict:
    return {
        "case_id": f"V2-DEV-{number:03}",
        "strategy": "dense",
        "operation": "embed",
        "status": status,
        "sent": True,
        "sent_at": f"2026-12-01T00:00:{number:02}+00:00",
        "billing_reported": billed,
        "billed_units": {"input_tokens": 7} if billed else {},
    }


def _rewrite(db, run_id: str, status: str, outcome: dict) -> None:
    db.db.execute(
        "UPDATE retrieval_runs SET status = ?, outcome = ? WHERE run_id = ?",
        (status, json.dumps(outcome), run_id),
    )


def test_what_was_listed_is_not_replaced_by_another_call(run, capsys):
    """The case of the audit: the call of case 001 was listed and that of 005 was covered."""
    sending = run.db.seed("EVALUATE", "RUNNING", {"set": "dev"}, {"open_calls": [_open_case(1)]})
    assert cli.main(["reconcile"]) == 0
    seen = re.search(r"Listado ([0-9a-f]{64}):", capsys.readouterr().out)[1]
    later = {"cases": [{"provider_calls": [_open_case(1, billed=True, status="SUCCEEDED")]}]}
    # The process died and left the run RUNNING, as it was when listed: only its calls differ.
    _rewrite(run.db, sending, "RUNNING", later | {"open_calls": [_open_case(5)]})

    assert _reconcile(sending, listing=seen) == 3

    assert run.db.count() == 1 and "not exactly those of that listing" in capsys.readouterr().err
    assert _reconcile(sending) == 0
    assert run.db.outcome["calls"] == [f"{sending}:V2-DEV-005:dense:embed"]


@pytest.mark.parametrize("change", ["another-run", "call-status", "run-status", "one-billed"])
def test_any_change_of_the_open_calls_refuses_the_listing(run, change):
    first, second = _open_case(1), _open_case(2)
    stopped = run.db.seed("EVALUATE", "RUNNING", {"set": "dev"}, {"open_calls": [first, second]})
    seen = _listing()
    if change == "another-run":
        run.db.seed("EMBED", "FAILED", PRO, {"provider_calls": [_embed_call()]})
    elif change == "call-status":
        calls = [first, second | {"status": "INTERRUPTED"}]
        _rewrite(run.db, stopped, "RUNNING", {"open_calls": calls})
    elif change == "run-status":
        _rewrite(run.db, stopped, "FAILED", {"open_calls": [first, second]})
    else:
        calls = [first, second | {"billing_reported": True}]
        _rewrite(run.db, stopped, "RUNNING", {"open_calls": calls})
    before = run.db.count()

    assert _reconcile(stopped, listing=seen) == 3

    assert run.db.count() == before


def test_the_listing_names_every_call_and_is_recorded_with_the_reconciliation(run, capsys):
    calls = [_open_case(1), _open_case(2)]
    dev = run.db.seed("EVALUATE", "FAILED", {"set": "dev"}, {"open_calls": calls})
    embed = run.db.seed("EMBED", "FAILED", PRO, {"provider_calls": [_embed_call()]})

    assert cli.main(["reconcile"]) == 0

    shown = capsys.readouterr().out
    seen = re.search(r"Listado ([0-9a-f]{64}): 3 llamadas de 2 ejecuciones", shown)[1]
    assert dev in shown and embed in shown and f"--listing {seen}" in shown
    assert "V2-DEV-001:dense:embed" in shown and "V2-DEV-002:dense:embed" in shown
    assert "no consulta el panel de Cohere" in shown
    # One of the two runs, named twice: its calls are covered once each.
    assert _reconcile(dev, dev, listing=seen) == 0
    assert run.db.settings["listing_sha256"] == seen
    assert len(run.db.outcome["calls"]) == len(set(run.db.outcome["calls"])) == 2
    assert _reconcile(embed, listing=seen) == 3  # that listing is no longer what is open
    assert _reconcile(embed) == 0 and run.db.count() == 4


def test_the_digest_of_a_listing_does_not_depend_on_its_order(run):
    calls = [_open_case(1), _open_case(2)]
    run.db.seed("EVALUATE", "FAILED", {"set": "dev"}, {"open_calls": calls})
    run.db.seed("EMBED", "FAILED", PRO, {"provider_calls": [_embed_call()]})
    found = store.open_charges(run.db)

    reordered = [(r, list(reversed(c))) for r, c in reversed(found)]

    assert ledger.listing_digest(found) == ledger.listing_digest(reordered)


# --------------------------------------------------------------------------- once, by any clock


def _attempts_on_record(db) -> list[tuple[str, str | None]]:
    """(run_id, repeat_of) of every evaluation with an authorisation on record."""
    rows = db.db.execute(
        "SELECT run_id, config FROM retrieval_runs WHERE run_type = 'EVALUATE'"
    ).fetchall()
    return [(run_id, json.loads(c)["attempt"]["repeat_of"]) for run_id, c in rows]


def _again(run_id: str) -> list[str]:
    return ["--repeat-of", run_id, "--reason", "synthetic"]


def test_an_authorisation_is_not_given_back_by_a_clock_that_moves(run, capsys):
    double = Double()
    assert run.invoke(double) == 0
    first = run.db.run_id
    run.db.started = -1000  # the clock goes back: what comes next seems older
    assert run.invoke(double, *_again(first)) == 0
    [second] = [run_id for run_id, repeat_of in _attempts_on_record(run.db) if repeat_of == first]

    for _ in range(3):
        assert run.invoke(double, *_again(first)) == 3
    assert f"already consumed by run {second}" in capsys.readouterr().err
    run.db.db.execute(
        "UPDATE retrieval_runs SET started_at = 1000000 WHERE run_id = ?", (first,)
    )  # and forward
    assert run.invoke(double, *_again(first)) == 3
    assert run.invoke(double) == 3 and f"--repeat-of {second}" in capsys.readouterr().err
    assert len(double.requests) == 2 * TOTAL and run.db.count() == 2

    assert run.invoke(double, *_again(second)) == 0  # the last attempt, by number
    assert len(double.requests) == 3 * TOTAL


def test_the_database_itself_lets_an_authorisation_be_consumed_once(run, monkeypatch, capsys):
    """Two sessions that both read before either wrote, as if no lock had held them."""
    assert run.invoke(Double()) == 0
    first = run.db.run_id
    before = ledger.history(run.db)
    double = Double()
    assert run.invoke(double, *_again(first)) == 0
    assert run.db.run_id == ledger.repetition_run_id(first)
    monkeypatch.setattr(ledger, "history", lambda _: before)

    assert run.invoke(double, *_again(first)) == 3

    assert len(double.requests) == TOTAL and run.db.count() == 2
    assert "already consumed" in capsys.readouterr().err


@pytest.mark.parametrize("closed", [True, False], ids=["closed-as-failed", "left-running"])
def test_a_failure_after_consuming_and_before_sending_does_not_give_it_back(
    run, monkeypatch, closed
):
    assert run.invoke(Double()) == 0
    first = run.db.run_id
    run_cases = cli._run_cases

    def dies(*_):
        run.db.cannot_close = not closed
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_run_cases", dies)
    double = Double()
    with pytest.raises(KeyboardInterrupt):
        run.invoke(double, *_again(first))
    consumer = run.db.run_id
    assert run.db.status == ("FAILED" if closed else "RUNNING") and double.requests == []
    monkeypatch.setattr(cli, "_run_cases", run_cases)
    run.db.cannot_close = False

    assert run.invoke(double, *_again(first)) == 3 and double.requests == []
    assert run.invoke(double, *_again(consumer)) == 0 and len(double.requests) == TOTAL


# --------------------------------------------------------------------------- what can be named (L6)


@pytest.mark.parametrize("command", ["evaluate-dev", "compare-test"])
def test_with_no_history_there_is_nothing_to_repeat(compare, capsys, command):
    double = Double()

    assert compare.dev(double, *_again(str(uuid.uuid4())), command=command) == 3

    assert double.requests == [] and compare.db.count() == 0
    assert "there is no paid" in capsys.readouterr().err


@pytest.mark.parametrize("history", ["none", "paid"])
@pytest.mark.parametrize(
    "named", ["unknown", "embed", "reconciliation", "other-set", "no-billable-call"]
)
def test_only_the_last_paid_run_of_the_set_can_be_repeated(run, named, history):
    calls = {"provider_calls": [_embed_call(billed=True)]}
    target = {
        "unknown": lambda: str(uuid.uuid4()),
        "embed": lambda: run.db.seed("EMBED", "SUCCEEDED", PRO, calls),
        "reconciliation": lambda: run.db.seed(
            "EMBED", "SUCCEEDED", {"operation": "RECONCILE"}, {"calls": []}
        ),
        "other-set": lambda: _seed_evaluation(run.db, "test", "SUCCEEDED", billed=True),
        "no-billable-call": lambda: run.db.seed(
            "EVALUATE", "FAILED", {"set": "dev"}, {"cases": []}
        ),
    }[named]()
    if history == "paid":
        _seed_dev(run.db, "FAILED", billed=True)
    before = run.db.count()
    double = Double()

    assert run.invoke(double, *_again(target)) == 3

    assert double.requests == [] and run.db.count() == before


def test_a_paid_dev_run_cannot_be_named_to_repeat_test(compare):
    dev = _seed_dev(compare.db, "SUCCEEDED", billed=True, where="report")
    double = Double()

    assert compare.invoke(double, *_again(dev)) == 3

    assert double.requests == [] and compare.db.count() == 1


@pytest.mark.parametrize("arguments", [_again(str(uuid.uuid4())), ["--reason", "x"]])
def test_an_authorisation_for_an_evaluation_that_pays_nothing_is_refused(run, arguments, capsys):
    double = Double()

    assert run.invoke(double, "--strategies", "lexical", *arguments) == 3

    assert double.requests == [] and run.db.count() == 0
    assert "makes none" in capsys.readouterr().err


def test_a_run_id_that_is_not_one_is_a_usage_error(run):
    double = Double()

    with pytest.raises(SystemExit) as usage:
        run.invoke(double, *_again("the-last-one"))

    assert usage.value.code == 2 and double.requests == [] and run.db.count() == 0


# --------------------------------------------------------------------------- the attempts (M2)


def _written(compare_or_run) -> tuple[dict, str]:
    """The report files that the last command wrote, then removed."""
    [data] = compare_or_run.output.glob("*.json")
    text = data.with_suffix(".md").read_text("utf-8")
    report = json.loads(data.read_text("utf-8"))
    for path in compare_or_run.output.iterdir():
        path.unlink()
    return report, text


def test_the_report_of_a_repeated_test_tells_of_the_attempts_before_it(compare, capsys):
    assert compare.invoke(Double({("embed", 14): http(500)})) == 3
    first = compare.db.run_id
    assert _reconcile(first) == 0
    capsys.readouterr()

    why = "provider outage | ticket\n7"
    assert compare.invoke(Double(), "--repeat-of", first, "--reason", why) == 0

    second = ledger.repetition_run_id(first)
    report, text = _written(compare)
    history = report["attempt_history"]
    assert (history["run_id"], history["original_run_id"]) == (second, first)
    assert [
        (a["number"], a["run_id"], a["status"], a["repeat_of"], a["sent_calls"])
        for a in history["attempts"]
    ] == [(1, first, "FAILED", None, 14), (2, second, "SUCCEEDED", first, TOTAL)]
    assert history["attempts"][1]["reason"] == why
    assert [a["unknown_billing"] for a in history["attempts"]] == [1, 0]
    assert f"Esta ejecución es el intento 2. Ejecución original: `{first}`." in text
    assert (
        f"Repetición autorizada de `{first}`. Justificación: provider outage \\| ticket 7." in text
    )
    assert "Hay otras ejecuciones de pago de TEST" in text
    assert f"| 1 | {first} | FAILED | — | — | 14 | 1 |" in text
    assert text in capsys.readouterr().out
    # The stored result is what it was: the history is added to the files, not to the run.
    [stored] = compare.db.db.execute(
        "SELECT outcome FROM retrieval_runs WHERE run_id = ?", (second,)
    ).fetchone()
    assert report == json.loads(stored) | {"attempt_history": history}

    assert cli.main(["report", "--set", "test", "--output", str(compare.output)]) == 0
    again, _ = _written(compare)
    assert again == report


def test_report_tells_of_a_later_attempt_that_failed(run, capsys):
    assert run.invoke(Double()) == 0
    first = run.db.run_id
    _written(run)
    assert run.invoke(Double({("embed", 2): http(500)}), *_again(first)) == 3

    assert cli.main(["report", "--output", str(run.output)]) == 0

    report, text = _written(run)
    assert report["run_id"] == first and "No es una repetición autorizada." in text
    assert "Hay otras ejecuciones de pago de DEV" in text
    assert f"| 2 | {ledger.repetition_run_id(first)} | FAILED | {first} |" in text


def test_a_set_with_only_failed_attempts_still_shows_them(compare, capsys):
    assert compare.invoke(Double({("embed", 1): http(500)})) == 3
    first = compare.db.run_id
    capsys.readouterr()

    assert cli.main(["report", "--set", "test", "--output", str(compare.output)]) == 3

    said = capsys.readouterr().err
    assert "Intentos de pago de TEST registrados en esta base: 1" in said and first in said


def test_the_original_of_a_chain_and_the_report_do_not_depend_on_the_clock(run):
    assert run.invoke(Double()) == 0
    first = run.db.run_id
    run.db.started = -1000
    assert run.invoke(Double(), *_again(first)) == 0
    second = ledger.repetition_run_id(first)
    run.db.started = -2000
    assert run.invoke(Double(), *_again(second)) == 0
    third = ledger.repetition_run_id(second)
    for path in run.output.iterdir():
        path.unlink()

    assert cli.main(["report", "--output", str(run.output)]) == 0

    report, _ = _written(run)
    history = report["attempt_history"]
    assert report["run_id"] == third and history["original_run_id"] == first
    assert [a["run_id"] for a in history["attempts"]] == [first, second, third]


def test_an_evaluation_in_a_database_without_paid_attempts_adds_no_section(run):
    assert run.invoke(Double(), "--strategies", "lexical") == 0

    report, text = _written(run)

    assert "attempt_history" not in report and "Intentos de pago" not in text
