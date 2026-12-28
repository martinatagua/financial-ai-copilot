"""Embedding and reranking providers: Cohere API v2 and offline simulated ones.

A real client is built only with an explicit authorisation to spend AND ``COHERE_API_KEY``. The
key is read from the environment of the server process, never stored, logged or echoed, and the
errors raised here carry only the class and HTTP status of a provider failure.

The endpoint is fixed: the key and the text of the documents only go to ``OFFICIAL_BASE_URL``.
``CO_API_URL``, which the SDK would honour, is refused, redirects are not followed and a client
that points elsewhere is rejected before any text is sent.

The simulated providers are deterministic and offline. They exercise the pipeline: they are not
semantic models, so their rankings say nothing about retrieval quality. Their model names and
embedding space differ from Cohere's, so their vectors are never mixed with real ones.
"""

import hashlib
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from financial_ai_copilot.retrieval import NORMALIZER_VERSION, billing
from financial_ai_copilot.retrieval.boundary import (
    EMBED_DOCUMENTS,
    EMBED_QUERY,
    RERANK,
    AuthorizationRequiredError,
    EgressDeniedError,
    ProviderDataBoundary,
)
from financial_ai_copilot.retrieval.config import DIMENSION, RetrievalConfig
from financial_ai_copilot.retrieval.normalize import search_text

API_KEY_VARIABLE = "COHERE_API_KEY"
ENDPOINT_VARIABLE = "CO_API_URL"
OFFICIAL_BASE_URL = "https://api.cohere.com"
InputType = Literal["search_document", "search_query"]

# Models with the same space may index and query each other (Cohere documents it for Embed 5
# Pro and Fast). Anything not listed here is rejected.
EMBEDDING_SPACES = {
    "embed-v5.0-pro": "cohere-embed-v5.0",
    "embed-v5.0-fast": "cohere-embed-v5.0",
    "simulated-embed-pro": "simulated-hash-v1",
    "simulated-embed-fast": "simulated-hash-v1",
}


class ProviderError(RuntimeError):
    """A provider failed or answered something unusable. Never means 'no results'.

    ``billed_units`` is what the provider reported for the failed call; None: not known."""

    operation: str | None = None  # embed | rerank
    billed_units: dict[str, float] | None = None


class EmbeddingError(ProviderError):
    pass


class RerankError(ProviderError):
    pass


class IncompatibleModelError(ProviderError):
    """Vectors of different spaces cannot be compared."""


class EndpointNotAllowedError(ProviderError):
    """Something tried to send the key or the documents to another server."""


class CredentialsRequiredError(AuthorizationRequiredError):
    """The real provider cannot be used: authorisation or credential is missing."""


@dataclass(frozen=True)
class EmbeddingResponse:
    vectors: list[list[float]]
    model: str
    input_type: str
    billed_units: dict[str, float] = field(default_factory=dict)  # as reported; never estimated


@dataclass(frozen=True)
class RerankItem:
    index: int  # position in the documents that were sent
    score: float  # relevance for ordering; not a probability of being correct


@dataclass(frozen=True)
class RerankResponse:
    items: list[RerankItem]
    model: str
    billed_units: dict[str, float] = field(default_factory=dict)


class EmbeddingProvider(Protocol):
    name: str
    index_model: str
    query_model: str
    boundary: ProviderDataBoundary | None  # None: in process, nothing leaves
    parameters: Mapping[str, Any]  # what generates a document vector, besides the model

    def embed(self, texts: Sequence[str], *, input_type: InputType) -> EmbeddingResponse: ...


class Reranker(Protocol):
    name: str
    model: str
    boundary: ProviderDataBoundary | None

    def rerank(self, query: str, documents: Sequence[str], *, top_n: int) -> RerankResponse: ...


def embedding_space(model: str) -> str:
    try:
        return EMBEDDING_SPACES[model]
    except KeyError:
        raise IncompatibleModelError(f"unknown embedding model {model!r}") from None


def check_compatible(index_model: str, query_model: str) -> str:
    space = embedding_space(index_model)
    if embedding_space(query_model) != space:
        raise IncompatibleModelError(
            f"{query_model} and {index_model} do not share an embedding space"
        )
    return space


def check_vectors(vectors: Sequence[Sequence[float]], expected: int) -> None:
    """Count, dimension and finite, non-null values. Nothing wrong is ever stored or compared."""
    if len(vectors) != expected:
        raise EmbeddingError(f"{len(vectors)} vectors for {expected} texts")
    for vector in vectors:
        if len(vector) != DIMENSION:
            raise EmbeddingError(f"vector of dimension {len(vector)}; {DIMENSION} is required")
        if not all(math.isfinite(v) for v in vector) or not any(vector):
            raise EmbeddingError("vector with non-finite values or all zeros")


def check_rerank(response: RerankResponse, documents: int, top_n: int) -> None:
    indexes = [item.index for item in response.items]
    if (
        len(indexes) != min(top_n, documents)
        or len(set(indexes)) != len(indexes)
        or not all(0 <= i < documents for i in indexes)
        or not all(math.isfinite(item.score) for item in response.items)
    ):
        raise RerankError("the reranker answer does not map one to one to the candidates")


# --------------------------------------------------------------------------- Cohere


def _check_endpoint(url: object) -> None:
    """The value is not echoed: an address may carry credentials."""
    if not isinstance(url, str) or url.rstrip("/") != OFFICIAL_BASE_URL:
        raise EndpointNotAllowedError(
            f"the only Cohere endpoint allowed is {OFFICIAL_BASE_URL}: unset {ENDPOINT_VARIABLE} "
            "and do not configure another one"
        )


def check_client(client: Any) -> None:
    """A client whose endpoint cannot be proved to be the official one is not used."""
    wrapper = getattr(client, "_client_wrapper", None)
    _check_endpoint(wrapper.get_base_url() if wrapper else None)


def cohere_client(
    *, authorized: bool, environ: Mapping[str, str] | None = None, **options: Any
) -> Any:
    """``cohere.ClientV2``, only with authorisation and credential, and only to the official
    endpoint."""
    if not authorized:
        raise CredentialsRequiredError(
            "PENDING_API_AUTHORIZATION: real Cohere calls are paid and need --allow-paid-api"
        )
    environ = os.environ if environ is None else environ
    if redirected := environ.get(ENDPOINT_VARIABLE):
        _check_endpoint(redirected)
    if "base_url" in options:
        _check_endpoint(options.pop("base_url"))
    if "environment" in options:
        raise EndpointNotAllowedError("the Cohere environment cannot be chosen")
    key = environ.get(API_KEY_VARIABLE, "").strip()
    if not key:
        raise CredentialsRequiredError(
            f"CREDENTIALS_REQUIRED: set {API_KEY_VARIABLE} in the environment (see .env.example)"
        )
    import cohere
    import httpx

    timeout = options.pop("timeout", 60.0)
    transport = options.pop("httpx_client", None) or httpx.Client(
        timeout=timeout, follow_redirects=False
    )
    if transport.follow_redirects:
        raise EndpointNotAllowedError("redirects would let another server receive the documents")
    client = cohere.ClientV2(
        api_key=key,
        base_url=OFFICIAL_BASE_URL,
        httpx_client=transport,
        timeout=timeout,
        max_retries=options.pop("max_retries", 2),
        log_warning_experimental_features=False,
        **options,
    )
    check_client(client)
    return client


def _failure(
    kind: type[ProviderError], operation: str, exc: Exception | str, response: Any = None
) -> ProviderError:
    if isinstance(exc, str):
        error = kind(exc)
    else:
        status = getattr(exc, "status_code", None)
        detail = type(exc).__name__ + (f", HTTP {status}" if isinstance(status, int) else "")
        error = kind(f"cohere {operation} failed ({detail})")
    error.operation = operation
    units, _ = _reported(None if isinstance(exc, str) else exc, response)
    error.billed_units = units or None
    return error


def _read_units(units: Any) -> tuple[dict[str, float], bool]:
    """(units, unreadable). Never raises: an answer is kept whatever its bill looks like. Anything
    that is not a finite, non-negative number makes the whole report unreadable: a bill that is
    partly understood is unknown, never smaller."""
    if units is None:
        return {}, False
    try:
        if not isinstance(units, dict):
            units = units.model_dump()
        present = {name: value for name, value in units.items() if value is not None}
        readable = all(
            isinstance(value, int | float)
            and not isinstance(value, bool)
            and math.isfinite(value)
            and value >= 0
            for value in present.values()
        )
    except Exception:
        return {}, True
    return (present, False) if readable else ({}, True)


def _reported(exc: Exception | None, response: Any) -> tuple[dict[str, float], bool]:
    """What a call reported: in its response, or in the body of its HTTP error."""
    if response is not None:
        return _billed(response)
    body = getattr(exc, "body", None)
    meta = body.get("meta") if isinstance(body, dict) else getattr(body, "meta", None)
    if meta is None:
        return {}, False
    if isinstance(meta, dict):
        return _read_units(meta.get("billed_units"))
    if not hasattr(meta, "billed_units"):
        return {}, True
    return _read_units(meta.billed_units)


def _response_id(exc: Exception | None, response: Any) -> str | None:
    """The identifier the provider put in its answer, if any."""
    source = response if response is not None else getattr(exc, "body", None)
    value = source.get("id") if isinstance(source, dict) else getattr(source, "id", None)
    return value[:128] if isinstance(value, str) and value else None


def _note_answer(
    call: billing.OpenCall,
    response: Any,
    exc: Exception | None = None,
    http_status: int | None = None,
) -> dict[str, float]:
    units, unreadable = _reported(exc, response)
    call.answered(
        units,
        unreadable=unreadable,
        response_id=_response_id(exc, response),
        http_status=http_status,
    )
    return units


def _note_failure(call: billing.OpenCall, exc: Exception, response: Any) -> None:
    status = getattr(exc, "status_code", None)
    status = status if isinstance(status, int) else None
    if response is not None or status is not None:  # otherwise nothing came back
        _note_answer(call, response, exc, status)
    call.call.error = type(exc).__name__


def _billed(response: Any) -> tuple[dict[str, float], bool]:
    meta = getattr(response, "meta", None)
    if meta is None:
        return {}, False
    if not hasattr(meta, "billed_units"):
        return {}, True
    return _read_units(meta.billed_units)


def client_settings(client: Any) -> dict[str, Any]:
    """What of the SDK client decides how many HTTP attempts one call can make, read from the
    client that makes them."""
    wrapper = client._client_wrapper.httpx_client
    retries = wrapper.base_max_retries
    return {
        "max_retries": retries,
        "retry_policy": "none"
        if not retries
        else "SDK: 408, 409, 429, 5xx and connection errors, with backoff",
        "follow_redirects": wrapper.httpx_client.follow_redirects,
    }


def cohere_parameters() -> dict[str, Any]:
    """What goes with every embedding request: recorded with the vector exactly as sent."""
    return {
        "output_dimension": DIMENSION,  # the API default is 2048
        "embedding_types": ["float"],
        "truncate": "NONE",  # a text that does not fit is an error, never silently cut
    }


def _check_boundary(boundary: ProviderDataBoundary) -> None:
    if not isinstance(boundary, ProviderDataBoundary):
        raise EgressDeniedError("an external provider needs a ProviderDataBoundary")


class CohereEmbeddings:
    name = "cohere"

    def __init__(
        self, client: Any, config: RetrievalConfig, boundary: ProviderDataBoundary
    ) -> None:
        check_client(client)
        _check_boundary(boundary)
        self._client = client
        self.boundary = boundary
        self.index_model: str = config.embedding.index_model
        self.query_model: str = config.embedding.query_model
        self.parameters = cohere_parameters()
        check_compatible(self.index_model, self.query_model)

    @property
    def sdk_settings(self) -> dict[str, Any]:
        return client_settings(self._client)

    def embed(self, texts: Sequence[str], *, input_type: InputType) -> EmbeddingResponse:
        with billing.provider_call("embed") as call:
            return self._embed(call, texts, input_type)

    def _embed(
        self, call: billing.OpenCall, texts: Sequence[str], input_type: InputType
    ) -> EmbeddingResponse:
        check_client(self._client)
        operations = {"search_document": EMBED_DOCUMENTS, "search_query": EMBED_QUERY}
        _check_boundary(self.boundary)
        if input_type not in operations:
            raise EgressDeniedError("nothing was sent: unknown input type")
        self.boundary.check(texts, operations[input_type])  # before any request exists
        model = self.index_model if input_type == "search_document" else self.query_model
        response = None
        call.send()
        try:
            response = self._client.embed(
                model=model,
                input_type=input_type,
                texts=list(texts),
                **self.parameters,
            )
            vectors = response.embeddings.float_
        except Exception as exc:  # the SDK and the transport raise many types
            _note_failure(call, exc, response)
            raise _failure(EmbeddingError, "embed", exc, response) from None
        units = _note_answer(call, response)
        try:
            if vectors is None:
                raise EmbeddingError("cohere embed returned no float vectors")
            check_vectors(vectors, len(texts))
        except EmbeddingError as exc:
            raise _failure(EmbeddingError, "embed", str(exc), response) from None
        return EmbeddingResponse(vectors, model, input_type, units)


class CohereReranker:
    name = "cohere"

    def __init__(
        self, client: Any, config: RetrievalConfig, boundary: ProviderDataBoundary
    ) -> None:
        check_client(client)
        _check_boundary(boundary)
        self._client = client
        self.boundary = boundary
        self.model: str = config.rerank.model
        self._max_tokens = config.rerank.max_tokens_per_doc

    @property
    def sdk_settings(self) -> dict[str, Any]:
        return client_settings(self._client)

    def rerank(self, query: str, documents: Sequence[str], *, top_n: int) -> RerankResponse:
        with billing.provider_call("rerank") as call:
            return self._rerank(call, query, documents, top_n)

    def _rerank(
        self, call: billing.OpenCall, query: str, documents: Sequence[str], top_n: int
    ) -> RerankResponse:
        check_client(self._client)
        _check_boundary(self.boundary)
        self.boundary.check(documents, RERANK, query=query)
        response = None
        call.send()
        try:
            response = self._client.rerank(
                model=self.model,
                query=query,
                documents=list(documents),
                top_n=top_n,
                max_tokens_per_doc=self._max_tokens,
            )
            items = [RerankItem(r.index, float(r.relevance_score)) for r in response.results]
        except Exception as exc:
            _note_failure(call, exc, response)
            raise _failure(RerankError, "rerank", exc, response) from None
        result = RerankResponse(items, self.model, _note_answer(call, response))
        try:
            check_rerank(result, len(documents), top_n)
        except RerankError as exc:
            raise _failure(RerankError, "rerank", str(exc), response) from None
        return result


# --------------------------------------------------------------------------- simulated


def _features(text: str) -> list[str]:
    words = [w.strip(".,;:()¿?¡!«»\"'`|—-") for w in search_text(text).split()]
    words = [w for w in words if len(w) > 2 or w.isdigit()]
    return words + [w[i : i + 4] for w in words for i in range(max(len(w) - 3, 0))]


class SimulatedEmbeddings:
    """Feature hashing of words and four-letter fragments. Offline and deterministic."""

    name = "simulated"
    index_model = "simulated-embed-pro"
    query_model = "simulated-embed-fast"
    boundary = None  # in process

    @property
    def parameters(self) -> dict[str, Any]:
        # The features are words of the normalised text: another normaliser, other vectors.
        return {"algorithm": "feature-hash-v1", "normalizer_version": NORMALIZER_VERSION}

    def embed(self, texts: Sequence[str], *, input_type: InputType) -> EmbeddingResponse:
        model = self.index_model if input_type == "search_document" else self.query_model
        vectors = []
        for text in texts:
            vector = [0.0] * DIMENSION
            for feature in _features(text) or ["empty"]:
                digest = hashlib.sha256(feature.encode("utf-8")).digest()
                vector[int.from_bytes(digest[:4]) % DIMENSION] += 1.0 if digest[4] % 2 else -1.0
            norm = math.sqrt(sum(v * v for v in vector))
            if not norm:
                vector[0], norm = 1.0, 1.0
            vectors.append([v / norm for v in vector])
        return EmbeddingResponse(vectors, model, input_type)


class SimulatedReranker:
    """Share of the query words found in each document. Offline and deterministic."""

    name = "simulated"
    model = "simulated-rerank"
    boundary = None

    def rerank(self, query: str, documents: Sequence[str], *, top_n: int) -> RerankResponse:
        wanted = set(_features(query))
        scores = [
            len(wanted & set(_features(document))) / (len(wanted) or 1) for document in documents
        ]
        order = sorted(range(len(documents)), key=lambda i: (-scores[i], i))[:top_n]
        return RerankResponse([RerankItem(i, scores[i]) for i in order], self.model)
