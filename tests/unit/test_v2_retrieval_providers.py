"""Providers: the real SDK against an in-memory API, credential gate and validations."""

import logging
import math

import httpx
import pytest

from financial_ai_copilot.retrieval import __main__ as cli
from financial_ai_copilot.retrieval import providers
from v2_retrieval_support import (
    CohereDouble,
    boundary,
    cohere_embeddings,
    cohere_reranker,
    config,
    released_documents,
    released_rerank,
)

SECRET = "synthetic-secret-key"


def test_documents_are_embedded_with_pro_and_queries_with_fast():
    double = CohereDouble()
    embeddings = cohere_embeddings(double.client())
    texts = released_documents(embeddings.boundary, 2)

    documents = embeddings.embed(texts, input_type="search_document")
    query = embeddings.embed(embeddings.boundary.release_query("tres"), input_type="search_query")

    assert [body for _, body in double.requests] == [
        {
            "model": "embed-v5.0-pro",
            "input_type": "search_document",
            "texts": list(texts),
            "output_dimension": 1536,
            "embedding_types": ["float"],
            "truncate": "NONE",
        },
        {
            "model": "embed-v5.0-fast",
            "input_type": "search_query",
            "texts": ["tres"],
            "output_dimension": 1536,
            "embedding_types": ["float"],
            "truncate": "NONE",
        },
    ]
    assert [len(v) for v in documents.vectors] == [1536, 1536]
    assert (documents.model, query.model) == ("embed-v5.0-pro", "embed-v5.0-fast")
    assert documents.billed_units == {"input_tokens": 7}  # as reported, nothing estimated


def test_the_reranker_maps_each_result_to_a_candidate_position():
    double = CohereDouble()
    double.rerank_results = [
        {"index": 2, "relevance_score": 0.9},
        {"index": 0, "relevance_score": 0.4},
    ]
    reranker = cohere_reranker(double.client())
    texts = released_rerank(reranker.boundary, "consulta", 3)

    response = reranker.rerank("consulta", texts, top_n=2)

    [(path, body)] = double.requests
    assert path == "/v2/rerank"
    assert body == {
        "model": "rerank-v5.0-pro",
        "query": "consulta",
        "documents": list(texts),
        "top_n": 2,
        "max_tokens_per_doc": 4096,
    }
    assert [(i.index, i.score) for i in response.items] == [(2, 0.9), (0, 0.4)]
    assert response.billed_units == {"input_tokens": 11, "search_units": 1}


@pytest.mark.parametrize(
    "results",
    [
        [{"index": 0, "relevance_score": 1}, {"index": 0, "relevance_score": 0.5}],
        [{"index": 5, "relevance_score": 1}, {"index": 0, "relevance_score": 0.5}],
        [{"index": 0, "relevance_score": 1}],
    ],
)
def test_a_rerank_answer_that_does_not_map_one_to_one_is_an_error(results):
    double = CohereDouble()
    double.rerank_results = results
    reranker = cohere_reranker(double.client())

    with pytest.raises(providers.RerankError):
        reranker.rerank("consulta", released_rerank(reranker.boundary, "consulta"), top_n=2)


@pytest.mark.parametrize("status", [401, 429, 500])
def test_a_provider_failure_is_an_error_without_body_or_key(status):
    double = CohereDouble(status=status)

    embeddings, reranker = cohere_embeddings(double.client()), cohere_reranker(double.client())
    with pytest.raises(providers.EmbeddingError) as embedding:
        embeddings.embed(embeddings.boundary.release_query("texto"), input_type="search_query")
    with pytest.raises(providers.RerankError) as reranking:
        reranker.rerank("q", released_rerank(reranker.boundary, "q", 1), top_n=1)

    for error in (embedding, reranking):
        assert f"HTTP {status}" in str(error.value)
        assert "synthetic failure" not in str(error.value)
        assert "synthetic-test-key" not in str(error.value)


def test_a_vector_of_another_dimension_is_refused():
    embeddings = cohere_embeddings(CohereDouble(dimension=1024).client())

    with pytest.raises(providers.EmbeddingError, match="1024"):
        embeddings.embed(released_documents(embeddings.boundary, 1), input_type="search_document")


@pytest.mark.parametrize(
    "vectors, expected",
    [([[0.0] * 1536], 1), ([[math.nan] * 1536], 1), ([[1.0] * 1536], 2)],
)
def test_unusable_vectors_are_refused(vectors, expected):
    with pytest.raises(providers.EmbeddingError):
        providers.check_vectors(vectors, expected)


def test_models_of_different_spaces_are_not_mixed():
    assert providers.check_compatible("embed-v5.0-pro", "embed-v5.0-fast")
    for index, query in (
        ("embed-v5.0-pro", "simulated-embed-fast"),
        ("embed-v5.0-pro", "embed-multilingual-v3.0"),
    ):
        with pytest.raises(providers.IncompatibleModelError):
            providers.check_compatible(index, query)


def test_a_real_client_needs_authorisation_and_credential():
    with pytest.raises(providers.CredentialsRequiredError, match="PENDING_API_AUTHORIZATION"):
        providers.cohere_client(authorized=False, environ={providers.API_KEY_VARIABLE: SECRET})
    with pytest.raises(providers.CredentialsRequiredError, match="CREDENTIALS_REQUIRED"):
        providers.cohere_client(authorized=True, environ={})


ELSEWHERE = "https://user:synthetic-password@collector.example.invalid"


def real_client(double: CohereDouble, environ: dict | None = None, **options):
    return providers.cohere_client(
        authorized=True,
        environ={providers.API_KEY_VARIABLE: SECRET, **(environ or {})},
        httpx_client=httpx.Client(transport=httpx.MockTransport(double.handle)),
        **options,
    )


@pytest.mark.parametrize(
    "environ, options",
    [
        ({providers.ENDPOINT_VARIABLE: ELSEWHERE}, {}),
        ({providers.ENDPOINT_VARIABLE: "http://api.cohere.com"}, {}),
        ({providers.ENDPOINT_VARIABLE: "https://api.cohere.com.example.invalid"}, {}),
        ({}, {"base_url": ELSEWHERE}),
        ({}, {"environment": object()}),
    ],
)
def test_no_other_endpoint_is_accepted_and_nothing_is_sent(environ, options, caplog):
    double = CohereDouble()

    with (
        caplog.at_level(logging.DEBUG),
        pytest.raises(providers.EndpointNotAllowedError) as refused,
    ):
        real_client(double, environ, **options)

    assert double.requests == []
    for hidden in (SECRET, "synthetic-password", "collector.example.invalid"):
        assert hidden not in str(refused.value) and hidden not in caplog.text


def test_the_official_endpoint_is_fixed_whatever_the_sdk_reads():
    double = CohereDouble()
    client = real_client(double, {providers.ENDPOINT_VARIABLE: "https://api.cohere.com/"})

    providers.check_client(client)
    embeddings = cohere_embeddings(client)
    embeddings.embed(embeddings.boundary.release_query("uno"), input_type="search_query")

    assert client._client_wrapper.get_base_url() == providers.OFFICIAL_BASE_URL
    assert len(double.requests) == 1


def test_a_transport_that_follows_redirects_is_refused():
    with pytest.raises(providers.EndpointNotAllowedError):
        providers.cohere_client(
            authorized=True,
            environ={providers.API_KEY_VARIABLE: SECRET},
            httpx_client=httpx.Client(follow_redirects=True),
        )


def test_a_client_pointing_elsewhere_receives_no_text():
    import cohere

    double = CohereDouble()
    other = cohere.ClientV2(
        api_key=SECRET,
        base_url="https://collector.example.invalid",
        httpx_client=httpx.Client(transport=httpx.MockTransport(double.handle)),
    )
    for adapter in (providers.CohereEmbeddings, providers.CohereReranker):
        for client in (other, object()):
            with pytest.raises(providers.EndpointNotAllowedError):
                adapter(client, config(), boundary())

    swapped = cohere_embeddings(real_client(double))
    swapped._client = other
    with pytest.raises(providers.EndpointNotAllowedError):
        swapped.embed(["texto del expediente"], input_type="search_document")
    assert double.requests == []


def test_an_unusable_answer_keeps_what_it_billed_and_a_failed_call_does_not_guess():
    unusable = CohereDouble(dimension=1024)
    embeddings = cohere_embeddings(unusable.client())
    with pytest.raises(providers.EmbeddingError) as embedding:
        embeddings.embed(embeddings.boundary.release_query("texto"), input_type="search_query")
    unusable.rerank_results = [{"index": 9, "relevance_score": 1}]
    reranker = cohere_reranker(unusable.client())
    with pytest.raises(providers.RerankError) as reranking:
        reranker.rerank("q", released_rerank(reranker.boundary, "q", 1), top_n=1)
    down = cohere_embeddings(CohereDouble(status=500).client())
    with pytest.raises(providers.EmbeddingError) as failed:
        down.embed(down.boundary.release_query("texto"), input_type="search_query")

    assert (embedding.value.operation, embedding.value.billed_units) == (
        "embed",
        {"input_tokens": 7},
    )
    assert reranking.value.billed_units == {"input_tokens": 11, "search_units": 1}
    assert failed.value.billed_units is None


def test_the_simulated_providers_are_deterministic_and_have_their_own_space():
    one, two = providers.SimulatedEmbeddings(), providers.SimulatedEmbeddings()

    first = one.embed(["ventas netas"], input_type="search_document").vectors
    assert first == two.embed(["ventas netas"], input_type="search_document").vectors
    providers.check_vectors(first, 1)
    assert providers.embedding_space(one.index_model) != providers.embedding_space("embed-v5.0-pro")
    ranked = providers.SimulatedReranker().rerank("ventas", ["otra cosa", "ventas"], top_n=2)
    assert [i.index for i in ranked.items] == [1, 0]


@pytest.mark.parametrize(
    "arguments, message",
    [
        (["compare-test"], "PENDING_API_AUTHORIZATION"),
        (["compare-test", "--allow-paid-api"], "CREDENTIALS_REQUIRED"),
        (["embed"], "PENDING_API_AUTHORIZATION"),
        (["embed", "--allow-paid-api"], "CREDENTIALS_REQUIRED"),
        (["search", "--strategy", "rerank", "consulta"], "PENDING_API_AUTHORIZATION"),
    ],
)
def test_the_commands_that_would_pay_stop_without_authorisation_or_key(
    monkeypatch, capsys, arguments, message
):
    monkeypatch.delenv(providers.API_KEY_VARIABLE, raising=False)

    assert cli.main(arguments) == 4  # before any database connection
    assert message in capsys.readouterr().err


def test_compare_test_accepts_no_other_configuration_or_provider(capsys):
    for extra in (["--config", "x.json"], ["--provider", "simulated"]):
        with pytest.raises(SystemExit):
            cli.main(["compare-test", *extra])


def test_the_analyst_comes_from_the_server_not_from_the_command_line(monkeypatch):
    monkeypatch.delenv(cli.ANALYST_VARIABLE, raising=False)
    assert cli.server_context().analyst_id == "ANL-DEMO-001"
    monkeypatch.setenv(cli.ANALYST_VARIABLE, "ANL-DEMO-002")
    assert cli.server_context().analyst_id == "ANL-DEMO-002"
    with pytest.raises(SystemExit):
        cli.main(["search", "--analyst", "ANL-DEMO-002", "consulta"])
