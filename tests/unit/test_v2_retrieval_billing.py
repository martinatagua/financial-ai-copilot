"""Billing of provider calls: one record per call, one rule for every figure. No database, and no
Cohere call: the SDK talks to an in-memory transport."""

import copy
import json
from dataclasses import replace

import httpx
import pytest

from financial_ai_copilot.retrieval import __main__ as cli
from financial_ai_copilot.retrieval import billing, evaluation, providers, store
from financial_ai_copilot.retrieval import vector_integrity as integrity
from financial_ai_copilot.retrieval.boundary import EgressDeniedError
from financial_ai_copilot.retrieval.config import ConfigError
from financial_ai_copilot.retrieval.search import SearchOutcome, SearchStatus, Strategy
from v2_retrieval_support import CohereDouble, boundary, config, released_rerank

CONFIG = config()
QUERY = "ventas netas del periodo"
NOTHING = {
    "calls_with_reported_billing": 0,
    "calls_with_unknown_billing": 0,
    "provider_errors": 0,
    "billed_units": {},
}


class Double(CohereDouble):
    """``meta=False``: a success without billed units. ``answer``: what is answered instead."""

    def __init__(self, *, meta: bool = True, answer=None):
        super().__init__()
        self.meta, self.answer = meta, answer

    def handle(self, request):
        response = super().handle(request)
        if self.answer:
            return self.answer(request)
        if self.meta:
            return response
        body = json.loads(response.content)
        del body["meta"]
        return httpx.Response(200, json=body)


class Adapters:
    """The real Cohere adapters and boundary over the double."""

    config = CONFIG

    def __init__(self, double: Double):
        self.gate = boundary()
        client = double.client()
        self.embeddings = providers.CohereEmbeddings(client, CONFIG, self.gate)
        self.reranker = providers.CohereReranker(client, CONFIG, self.gate)

    def embed(self):
        return self.embeddings.embed(self.gate.release_query(QUERY), input_type="search_query")

    def rerank(self, query: str = QUERY):
        released = released_rerank(self.gate, query)
        return self.reranker.rerank(query, released, top_n=len(released))

    # As a retriever, for the evaluation: one embedding and one reranking per case.
    def settings(self, strategy):
        return {}

    def search(self, query, *, context, strategy, record, temporal):
        self.embeddings.embed(self.gate.release_query(query), input_type="search_query")
        self.rerank(query)
        trace = {"latency_ms": {"total": 1}, "billed_units": {}}
        return SearchOutcome(SearchStatus.OK, strategy, query, trace=trace)


def observed(action) -> list[dict]:
    """Every state that an observer saw, in order."""
    seen: list[dict] = []
    with billing.observing(lambda call: seen.append(call.record())):
        action()
    return seen


def failing(action, error) -> list[dict]:
    seen: list[dict] = []
    with billing.observing(lambda call: seen.append(call.record())), pytest.raises(error):
        action()
    return seen


def _500(meta=None):
    body = {"message": "synthetic failure"} | ({"meta": meta} if meta else {})
    return lambda _: httpx.Response(500, json=body)


def _raise(kind):
    def answer(request):
        raise kind("synthetic", request=request)

    return answer


# --------------------------------------------------------------------------- A to E


@pytest.mark.parametrize(
    "operation, units",
    [("embed", {"input_tokens": 7}), ("rerank", {"input_tokens": 11, "search_units": 1})],
)
def test_a_success_with_units_is_a_call_of_reported_billing(operation, units):
    adapters = Adapters(Double())

    sent, done = observed(getattr(adapters, operation))

    assert (sent["status"], sent["sent"], sent["responded"]) == ("IN_FLIGHT", True, None)
    assert (done["status"], done["responded"], done["error"]) == ("SUCCEEDED", True, None)
    assert billing.totals([done]) == NOTHING | {
        "calls_with_reported_billing": 1,
        "billed_units": {operation: units},
    }


@pytest.mark.parametrize("operation", ["embed", "rerank"])
def test_b_a_success_without_units_is_a_call_of_unknown_billing(operation):
    adapters = Adapters(Double(meta=False))

    done = observed(getattr(adapters, operation))[-1]

    assert (done["status"], done["billing_reported"], done["billed_units"]) == (
        "SUCCEEDED",
        False,
        {},
    )
    assert billing.totals([done]) == NOTHING | {"calls_with_unknown_billing": 1}


@pytest.mark.parametrize(
    "answer, responded, status, error",
    [
        (_500(), True, 500, "InternalServerError"),
        (_raise(httpx.ReadTimeout), False, None, "ReadTimeout"),
        (_raise(httpx.ConnectError), False, None, "ConnectError"),
    ],
    ids=["http-500", "timeout", "connect"],
)
@pytest.mark.parametrize(
    "operation, kind",
    [("embed", providers.EmbeddingError), ("rerank", providers.RerankError)],
)
def test_c_a_provider_error_without_units_is_a_sent_call_of_unknown_billing(
    operation, kind, answer, responded, status, error
):
    double = Double(answer=answer)
    adapters = Adapters(double)

    done = failing(getattr(adapters, operation), kind)[-1]

    assert len(double.requests) == 1
    assert (done["status"], done["sent"], done["error"]) == ("FAILED", True, error)
    assert (done["responded"], done["http_status"]) == (responded, status)
    assert billing.totals([done]) == NOTHING | {
        "calls_with_unknown_billing": 1,
        "provider_errors": 1,
    }


def test_d_an_http_error_with_units_keeps_them_and_is_still_an_error():
    adapters = Adapters(Double(answer=_500({"billed_units": {"input_tokens": 3}})))
    seen: list[dict] = []

    observer = billing.observing(lambda call: seen.append(call.record()))
    with observer, pytest.raises(providers.EmbeddingError) as raised:
        adapters.embed()

    assert raised.value.billed_units == {"input_tokens": 3}  # the search trace has them too
    assert billing.totals([seen[-1]]) == {
        "calls_with_reported_billing": 1,
        "calls_with_unknown_billing": 0,
        "provider_errors": 1,
        "billed_units": {"embed": {"input_tokens": 3}},
    }


def test_d_an_unusable_answer_keeps_the_units_it_reported():
    double = Double()
    double.rerank_results = [{"index": 999, "relevance_score": 1}]

    done = failing(Adapters(double).rerank, providers.RerankError)[-1]

    assert (done["status"], done["responded"], done["error"]) == ("FAILED", True, "RerankError")
    assert billing.totals([done])["provider_errors"] == 1
    assert done["billed_units"] == {"input_tokens": 11, "search_units": 1}


@pytest.mark.parametrize(
    "call",
    [
        lambda a: a.embeddings.embed(["not released"], input_type="search_query"),
        lambda a: a.embeddings.embed(a.gate.release_query(QUERY), input_type="clustering"),
        lambda a: a.reranker.rerank(QUERY, ["not released"], top_n=1),
    ],
    ids=["embed-unreleased", "input-type", "rerank-unreleased"],
)
def test_e_a_local_refusal_is_not_a_provider_call(call):
    double = Double()
    adapters = Adapters(double)

    [refused] = failing(lambda: call(adapters), EgressDeniedError)

    assert double.requests == []
    assert (refused["status"], refused["sent"]) == ("REFUSED", False)
    assert billing.totals([refused]) == NOTHING


def test_e_nothing_is_sent_if_the_call_cannot_be_recorded():
    double = Double()
    adapters = Adapters(double)

    def lost(call):
        if call.status == billing.IN_FLIGHT:
            raise RuntimeError("synthetic")

    with billing.observing(lost), pytest.raises(RuntimeError, match="synthetic"):
        adapters.embed()

    assert double.requests == []


# --------------------------------------------------------------------------- in flight


def test_the_mark_is_recorded_before_the_request_leaves():
    seen: list[str] = []
    at_the_request: list[list[str]] = []
    double = Double()
    double.answer = lambda request: (
        at_the_request.append(list(seen)) or _500()(request)  # what was known by then
    )

    observer = billing.observing(lambda call: seen.append(call.status))
    with observer, pytest.raises(providers.EmbeddingError):
        Adapters(double).embed()

    assert at_the_request == [["IN_FLIGHT"]] and seen == ["IN_FLIGHT", "FAILED"]


def test_an_interrupted_call_is_neither_a_success_nor_free():
    def interrupt(_):
        raise KeyboardInterrupt

    done = failing(Adapters(Double(answer=interrupt)).embed, KeyboardInterrupt)[-1]

    assert (done["status"], done["sent"], done["responded"]) == ("INTERRUPTED", True, None)
    assert billing.totals([done]) == NOTHING | {"calls_with_unknown_billing": 1}


def test_a_simulated_provider_makes_no_call():
    seen = observed(
        lambda: providers.SimulatedEmbeddings().embed([QUERY], input_type="search_query")
    )

    assert seen == [] and billing.totals(seen) == NOTHING


# --------------------------------------------------------------------------- the evaluation


def _evaluate(retriever, cases=None, *, fail_closed=True):
    """An evaluation with its evidence, as the command line wires them."""
    outcome: dict = {}
    saved: list[dict] = []
    evidence = evaluation.Evidence(outcome, lambda o: saved.append(copy.deepcopy(o["billing"])))
    result = evaluation.evaluate_strategy(
        retriever,
        Strategy.RERANK,
        "dev",
        cases or evaluation.load_cases("dev"),
        corpus_verified=True,
        on_case=evidence.case,
        on_calls=evidence.calls,
        fail_closed=fail_closed,
    )
    return result, outcome, saved


def test_24_successes_without_units_are_24_calls_of_unknown_billing_not_zero():
    """The case of the audit."""
    double = Double(meta=False)

    result, outcome, saved = _evaluate(Adapters(double), fail_closed=False)  # the run of TEST

    expected = NOTHING | {"calls_with_unknown_billing": 24}
    assert len(double.requests) == 24 and result["run"]["execution_error_count"] == 0
    assert {name: result[name] for name in NOTHING} == expected
    assert evaluation.run_billing({"rerank": result}) == expected
    assert outcome["billing"] == saved[-1] == expected


def test_h_the_report_holds_the_figures_that_grew_call_by_call():
    result, outcome, saved = _evaluate(Adapters(Double()))

    final = evaluation.run_billing({"rerank": result})
    assert final == {
        "calls_with_reported_billing": 24,
        "calls_with_unknown_billing": 0,
        "provider_errors": 0,
        "billed_units": {
            "embed": {"input_tokens": 84},
            "rerank": {"input_tokens": 132, "search_units": 12},
        },
    }
    assert outcome["billing"] == saved[-1] == final
    sent = [s["calls_with_reported_billing"] + s["calls_with_unknown_billing"] for s in saved]
    assert sent == sorted(sent) and sent[0] == 0 and sent[-1] == 24  # never reset
    calls = [c for case in result["cases"] for c in case["provider_calls"]]
    assert {(c["strategy"], c["operation"]) for c in calls} == {
        ("rerank", "embed"),
        ("rerank", "rerank"),
    }
    assert len({c["case_id"] for c in calls}) == 12
    assert QUERY not in json.dumps(calls)
    for case in evaluation.load_cases("dev"):
        assert case.user_query not in json.dumps(calls, ensure_ascii=False)


def test_f_a_partial_run_counts_the_cases_it_processed():
    cases = evaluation.load_cases("dev")

    class Stops(Adapters):
        def search(self, query, **options):
            if query == cases[3].user_query:
                self.embeddings.embed(self.gate.release_query(query), input_type="search_query")
                raise RuntimeError("synthetic stop after the query was sent")
            return super().search(query, **options)

    outcome: dict = {}
    evidence = evaluation.Evidence(outcome, lambda _: None)
    with pytest.raises(RuntimeError):
        evaluation.evaluate_strategy(
            Stops(Double()),
            Strategy.RERANK,
            "dev",
            cases,
            corpus_verified=True,
            on_case=evidence.case,
            on_calls=evidence.calls,
        )

    assert [len(c["provider_calls"]) for c in outcome["cases"]] == [2, 2, 2, 1]
    assert outcome["billing"]["calls_with_reported_billing"] == 7
    assert outcome["billing"]["billed_units"]["embed"] == {"input_tokens": 4 * 7}
    assert outcome["open_calls"] == []


# --------------------------------------------------------------------------- retries


def test_without_retries_one_call_is_one_request():
    double = Double(answer=_500())
    client = double.client()  # max_retries=0
    adapters = Adapters(Double())
    adapters.embeddings = providers.CohereEmbeddings(client, CONFIG, adapters.gate)

    with pytest.raises(providers.EmbeddingError):
        adapters.embed()

    assert len(double.requests) == 1


@pytest.mark.parametrize(
    "command, options",
    [
        ("evaluate-dev", {"max_retries": 0}),
        ("embed", {"max_retries": 0}),
        ("resend-unreconciled", {"max_retries": 0}),
        ("compare-test", {"max_retries": 0}),
        ("search", {}),
    ],
)
def test_embed_and_the_evaluations_fix_the_sdk_retries(monkeypatch, command, options):
    client = CohereDouble().client()
    given: list[dict] = []

    def cohere_client(*, authorized, **rest):
        given.append(rest)
        return client

    monkeypatch.setattr(providers, "cohere_client", cohere_client)
    query = ["q"] if command == "search" else []
    args = cli._parser().parse_args(
        [command, *query, "--allow-paid-api", "--allow-synthetic-data-egress"]
    )

    cli._cohere(CONFIG, args)

    assert given == [options]


# --------------------------------------------------------------------------- units as reported


def _with_meta(text: str | None):
    """The ordinary answer with this JSON as its ``meta`` (None: without one)."""

    def answer(double, request):
        response = CohereDouble.handle(double, request)
        body = json.loads(response.content)
        del body["meta"]
        content = json.dumps(body)
        if text is not None:
            content = content[:-1] + f', "meta": {text}}}'
        return httpx.Response(200, content=content, headers={"content-type": "application/json"})

    return answer


class Answering(CohereDouble):
    def __init__(self, answer):
        super().__init__()
        self.answer = answer

    def handle(self, request):
        return self.answer(self, request)


@pytest.mark.parametrize(
    "meta, unreadable",
    [
        (None, False),
        ("null", False),
        ('{"billed_units": null}', False),
        ('{"billed_units": {}}', False),
        ('{"billed_units": "abc"}', True),
        ('{"billed_units": 5}', True),
        ('{"billed_units": [1]}', True),
        ('{"billed_units": {"input_tokens": "x"}}', True),
        ('{"billed_units": {"input_tokens": -1}}', True),
        ('{"billed_units": {"input_tokens": NaN}}', True),
        ('{"billed_units": {"input_tokens": Infinity}}', True),
        ('{"billed_units": {"input_tokens": 5, "output_tokens": "x"}}', True),
        ('"abc"', True),
        ("[1]", True),
    ],
)
@pytest.mark.parametrize("operation", ["embed", "rerank"])
def test_o_an_answer_keeps_its_success_whatever_its_bill_looks_like(operation, meta, unreadable):
    adapters = Adapters(Answering(_with_meta(meta)))

    states = observed(getattr(adapters, operation))

    call = states[-1]
    assert (call["status"], call["sent"], call["responded"]) == ("SUCCEEDED", True, True)
    assert (call["billing_reported"], call["billed_units"]) == (False, {})
    assert call["units_unreadable"] is unreadable and call["answered_at"]
    assert billing.totals([call]) == NOTHING | {"calls_with_unknown_billing": 1}


@pytest.mark.parametrize("operation", ["embed", "rerank"])
def test_o_a_zero_that_the_provider_reports_is_a_reported_bill(operation):
    adapters = Adapters(Answering(_with_meta('{"billed_units": {"input_tokens": 0}}')))

    call = observed(getattr(adapters, operation))[-1]

    assert (call["billing_reported"], call["billed_units"]) == (True, {"input_tokens": 0})


def test_o_an_http_error_with_an_unreadable_bill_is_an_answer_of_unknown_billing():
    def answer(double, request):
        CohereDouble.handle(double, request)
        return httpx.Response(500, json={"message": "x", "meta": {"billed_units": "abc"}})

    adapters = Adapters(Answering(answer))
    states: list[dict] = []
    keep = billing.observing(lambda call: states.append(call.record()))
    with keep, pytest.raises(providers.ProviderError) as failed:
        adapters.embed()

    call = states[-1]
    assert (call["status"], call["responded"], call["http_status"]) == ("FAILED", True, 500)
    assert (call["billing_reported"], call["units_unreadable"]) == (False, True)
    assert failed.value.billed_units is None


# --------------------------------------------------------------------------- times and identifiers


def test_l1_a_call_keeps_its_times_and_the_identifier_the_provider_gave():
    call = observed(Adapters(Double()).embed)[-1]

    assert call["response_id"] == "embed-double"
    assert call["sent_at"].endswith("+00:00") and call["sent_at"] <= call["answered_at"]


def test_l1_nothing_is_made_up_when_the_provider_gives_no_identifier():
    def answer(request):
        raise httpx.ReadTimeout("synthetic")

    states: list[dict] = []
    keep = billing.observing(lambda call: states.append(call.record()))
    with keep, pytest.raises(providers.ProviderError):
        Adapters(Double(answer=answer)).embed()

    call = states[-1]
    assert call["sent_at"] and (call["answered_at"], call["response_id"]) == (None, None)


# --------------------------------------------------------------------------- exact requests


def _command_adapters(monkeypatch, double, command: str):
    """The adapters as the command builds them, over the double: the real client factory."""
    factory = providers.cohere_client

    def cohere_client(*, authorized, **options):
        return factory(
            authorized=authorized,
            environ={providers.API_KEY_VARIABLE: "synthetic-test-key"},
            httpx_client=httpx.Client(transport=httpx.MockTransport(double.handle)),
            **options,
        )

    monkeypatch.setattr(providers, "cohere_client", cohere_client)
    query = ["q"] if command == "search" else []
    args = cli._parser().parse_args(
        [command, *query, "--allow-paid-api", "--allow-synthetic-data-egress"]
    )
    return cli._cohere(CONFIG, args)


@pytest.mark.parametrize("failure", [500, 429, "connection"])
@pytest.mark.parametrize(
    "command, attempts",
    [
        ("embed", 1),
        ("resend-unreconciled", 1),
        ("compare-test", 1),
        ("evaluate-dev", 1),
        ("search", 3),
    ],
)
def test_k_l_the_requests_that_one_call_of_each_command_makes(
    monkeypatch, command, attempts, failure
):
    """``search`` keeps its retries, which also shows that the double would see them."""
    monkeypatch.setattr("time.sleep", lambda seconds: None)  # the backoff of the SDK

    def answer(double, request):
        CohereDouble.handle(double, request)
        if failure == "connection":
            raise httpx.ConnectError("synthetic")
        return httpx.Response(failure, json={"message": "synthetic failure"})

    for operation in ("embed", "rerank"):
        double = Answering(answer)
        embeddings, reranker = _command_adapters(monkeypatch, double, command)
        gate = embeddings.boundary

        with pytest.raises(providers.ProviderError):
            if operation == "embed":
                embeddings.embed(gate.release_query(QUERY), input_type="search_query")
            else:
                released = released_rerank(reranker.boundary, QUERY)
                reranker.rerank(QUERY, released, top_n=len(released))

        assert [path for path, _ in double.requests] == [f"/v2/{operation}"] * attempts
        assert embeddings.sdk_settings["max_retries"] == (2 if command == "search" else 0)
        monkeypatch.undo()
        monkeypatch.setattr("time.sleep", lambda seconds: None)


def test_m_one_experiment_has_one_client_configuration_per_role():
    models = {"embeddings": None}

    class Provider:
        def __init__(self, retries):
            self.sdk_settings = {"max_retries": retries}

    cli._model(models, "embeddings", Provider(0), {"provider": "cohere"})
    cli._model(models, "embeddings", Provider(0), {"provider": "cohere"})

    assert models["embeddings"] == {"provider": "cohere", "client": {"max_retries": 0}}
    with pytest.raises(ConfigError, match="one configuration"):
        cli._model(models, "embeddings", Provider(2), {"provider": "cohere"})


# --------------------------------------------------------------------------- closing a run


class Updating:
    """A connection whose every statement updates ``rows`` rows."""

    def __init__(self, rows: int):
        self.rows, self.statements = rows, []

    def execute(self, statement, parameters=None):
        self.statements.append(statement)
        self.rowcount = self.rows
        return self


def test_finish_run_closes_exactly_the_running_row():
    conn = Updating(1)

    store.finish_run(conn, "run", "SUCCEEDED", {})

    assert conn.statements[0].endswith("WHERE run_id = %s AND status = 'RUNNING'")


@pytest.mark.parametrize("rows", [0, 2])
def test_finish_run_of_anything_but_one_row_is_an_error(rows):
    with pytest.raises(store.ProgressNotSavedError, match=f"{rows} rows updated"):
        store.finish_run(Updating(rows), "run", "SUCCEEDED", {})


# --------------------------------------------------------------------------- the plan hash


def _resend_plan(**changes) -> store.ResendPlan:
    batch = {
        "ref": "run:1",
        "texts": {"a" * 64: "BLOCKED_PENDING", "b" * 64: "OUTSIDE_CURRENT_PLAN"},
        "pending_sha256": ["a" * 64],
    }
    given = {
        "destination": store.Destination("host", 5432, "base", "cluster", 1),
        "index_id": "index",
        "identity": integrity.identity_of("cohere", CONFIG),
        "batches": (batch,),
        "not_selected": (),
    }
    return store.ResendPlan(**(given | changes))


@pytest.mark.parametrize(
    "field, value",
    [
        ("host", "other"),
        ("port", 5433),
        ("database", "other"),
        ("system_identifier", "other"),
        ("database_oid", 2),
    ],
)
def test_the_plan_hash_is_bound_to_each_part_of_the_destination(field, value):
    plan = _resend_plan()

    elsewhere = _resend_plan(destination=replace(plan.destination, **{field: value}))

    assert plan.digest == _resend_plan().digest != elsewhere.digest


def test_the_plan_hash_is_bound_to_the_index_the_identity_and_each_text():
    plan = _resend_plan()
    identity = replace(plan.identity, parameters={"truncate": "END"})
    batch = dict(plan.batches[0])
    stored = batch | {"texts": {"a" * 64: "VECTOR_STORED", "b" * 64: "OUTSIDE_CURRENT_PLAN"}}
    selected = batch | {"pending_sha256": ["a" * 64, "b" * 64]}

    for changes in (
        {"index_id": "other"},
        {"identity": identity},
        {"batches": (stored,)},
        {"batches": (selected,)},
        {"batches": (batch, batch)},
    ):
        assert _resend_plan(**changes).digest != plan.digest, changes
