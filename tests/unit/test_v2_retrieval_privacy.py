"""The text of a query is free text and may name a real person: it must not be kept or echoed.

Without a database. What is stored by a search is checked in the integration tests.
"""

import json
import logging
import traceback

import httpx
import pytest

from financial_ai_copilot.retrieval import __main__ as cli
from financial_ai_copilot.retrieval import providers
from financial_ai_copilot.retrieval.boundary import EgressDeniedError, EgressNotAuthorizedError
from financial_ai_copilot.retrieval.search import SearchOutcome, SearchStatus, Strategy
from v2_retrieval_support import (
    CohereDouble,
    boundary,
    cohere_embeddings,
    cohere_reranker,
    released_rerank,
)

CANARY = "CANARY-PRIVATE-CUSTOMER-QUERY-938271"


def _leaked(text: str) -> bool:
    """Any recognisable part of the value. Tracebacks quote source lines, so the name of the
    variable is not a leak."""
    return "private-customer" in text.lower() or "938271" in text


def _logs(caplog) -> str:
    return caplog.text + repr([record.__dict__ for record in caplog.records])


def _everything_said(error: BaseException) -> str:
    return f"{error!s} {error!r} {''.join(traceback.format_exception(error))}"


class EchoingDouble(CohereDouble):
    """A provider whose failure answers with what it was sent."""

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append((request.url.path, json.loads(request.content)))
        return httpx.Response(500, json={"message": request.content.decode()})


def test_a_provider_that_echoes_the_query_does_not_put_it_in_errors_or_logs(caplog, capsys):
    caplog.set_level(logging.DEBUG)
    double = EchoingDouble()
    embeddings = cohere_embeddings(double.client())
    reranker = cohere_reranker(double.client())

    with pytest.raises(providers.EmbeddingError) as embedding:
        embeddings.embed(embeddings.boundary.release_query(CANARY), input_type="search_query")
    with pytest.raises(providers.RerankError) as reranking:
        reranker.rerank(CANARY, released_rerank(reranker.boundary, CANARY), top_n=2)

    assert double.requests[0][1]["texts"] == [CANARY]  # it did receive it
    output = capsys.readouterr()
    told = _everything_said(embedding.value) + _everything_said(reranking.value)
    assert not _leaked(told + _logs(caplog) + output.out + output.err)


def test_refusals_of_the_boundary_do_not_repeat_the_query(caplog):
    caplog.set_level(logging.DEBUG)
    denied = cohere_embeddings(CohereDouble().client(), authorized=False)
    reranker = cohere_reranker(CohereDouble().client())

    with pytest.raises(EgressNotAuthorizedError) as unauthorised:
        denied.boundary.release_query(CANARY)
    with pytest.raises(EgressNotAuthorizedError) as sent:
        denied.embed([CANARY], input_type="search_query")
    with pytest.raises(EgressDeniedError) as other_query:
        reranker.rerank(CANARY, released_rerank(reranker.boundary, "otra"), top_n=1)
    with pytest.raises(EgressDeniedError) as nothing_left:
        reranker.boundary.release_rerank(CANARY, [], reranker.boundary.review([]), set())

    errors = [e.value for e in (unauthorised, sent, other_query, nothing_left)]
    told = "".join(_everything_said(e) + json.dumps(e.record) for e in errors)
    assert not _leaked(told + _logs(caplog))


def test_a_repr_shows_neither_the_query_nor_its_words():
    released = boundary().release_query(CANARY)
    outcome = SearchOutcome(SearchStatus.OK, Strategy.DENSE, CANARY)

    assert not _leaked(repr(released) + str(released) + repr(outcome))
    assert outcome.query == CANARY and list(released) == [CANARY]  # still usable in memory


@pytest.mark.parametrize(
    "arguments",
    [
        ["search", "--unknown", CANARY],
        ["search", "consulta", CANARY],
        ["search", "--strategy", CANARY, "consulta"],
        ["search", "--chars", CANARY, "consulta"],
        ["search", f"--{CANARY}"],
        [CANARY],
    ],
    ids=["unknown-option", "extra", "choice", "type", "as-option", "as-command"],
)
def test_a_usage_error_does_not_repeat_the_arguments(arguments, capsys, caplog):
    caplog.set_level(logging.DEBUG)

    with pytest.raises(SystemExit) as stopped:
        cli.main(arguments)

    output = capsys.readouterr()
    assert stopped.value.code == 2 and "usage:" in output.err
    assert not _leaked(output.out + output.err + _logs(caplog))


@pytest.mark.parametrize(
    "arguments, message",
    [
        (["search"], "the following arguments are required: query"),
        (["search", "--as-of"], "expected one argument"),
    ],
)
def test_a_usage_error_without_values_still_says_what_is_missing(arguments, message, capsys):
    with pytest.raises(SystemExit):
        cli.main(arguments)

    assert message in capsys.readouterr().err


def test_a_command_refused_for_lack_of_authorisation_does_not_repeat_the_query(
    monkeypatch, capsys, caplog
):
    caplog.set_level(logging.DEBUG)
    client = CohereDouble().client()
    monkeypatch.setattr(providers, "cohere_client", lambda **_: client)

    for flags in ([], ["--allow-paid-api"]):
        assert cli.main(["search", "--strategy", "dense", *flags, CANARY]) == 4

    output = capsys.readouterr()
    assert "PENDING_DATA_EGRESS_AUTHORIZATION" in output.err
    assert not _leaked(output.out + output.err + _logs(caplog))
