"""Vector integrity without a database (U1 to U10). SYNTHETIC vectors, no Cohere call."""

import ctypes
import hashlib
import json
import math
import struct
from dataclasses import replace

import psycopg
import pytest

from financial_ai_copilot.retrieval import NORMALIZER_VERSION, evaluation, providers, store
from financial_ai_copilot.retrieval import vector_integrity as integrity
from financial_ai_copilot.retrieval.config import DIMENSION
from financial_ai_copilot.retrieval.search import Strategy
from v2_retrieval_support import CohereDouble, cohere_embeddings, config, released_documents

SIMULATED = integrity.identity_of("simulated", config())
CONTENT = "0" * 64


def _f32(value: float) -> float:
    return struct.unpack(">f", struct.pack(">f", value))[0]


def _next_f32(value: float) -> float:
    """One unit in the last place further from zero."""
    bits = struct.unpack(">I", struct.pack(">f", value))[0]
    return struct.unpack(">f", struct.pack(">I", bits + 1))[0]


def _vector(seed: int = 1) -> list[float]:
    """Unit length, different for each seed, exactly float32."""
    values = [0.0] * DIMENSION
    values[seed % DIMENSION], values[(seed + 1) % DIMENSION] = _f32(0.6), _f32(0.8)
    return values


def _data(values: list[float]) -> bytes:
    return integrity.vector_bytes(values)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _row(unit: str, text: str, values: list[float], **changes) -> dict:
    """A correctly sealed vector of the simulated provider, as ``_read`` returns it. ``changes``
    alter it afterwards, without sealing it again."""
    row = {
        "retrieval_unit_id": unit,
        "content": text,
        "content_sha256": _sha(text),
        "model": SIMULATED.model,
        "input_type": SIMULATED.input_type,
        "provider": SIMULATED.provider,
        "embedding_space": SIMULATED.space,
        "dimension": DIMENSION,
        "parameters_sha256": SIMULATED.parameters_sha256,
        "embedding_sha256": integrity.embedding_sha256(_sha(text), SIMULATED, _data(values)),
        "data": _data(values),
        "run_type": "EMBED",
        "run_config": {
            "provider": SIMULATED.provider,
            "model": SIMULATED.model,
            "input_type": SIMULATED.input_type,
            "dimension": DIMENSION,
            "parameters_sha256": SIMULATED.parameters_sha256,
        },
    }
    return row | changes


def _codes(rows: list[dict]) -> set[str]:
    return {p.code for p in integrity.evaluate(rows, SIMULATED).problems}


def _resealed(row: dict) -> dict:
    """The hash an attacker who knows the format would write over what the row now says."""
    header = [
        integrity.RECORD_FORMAT,
        *(str(row[name]) for name in ("content_sha256", "provider", "model", "embedding_space")),
        *(str(row[name]) for name in ("input_type", "dimension", "parameters_sha256")),
    ]
    data = "".join(f"{value}\n" for value in header).encode() + row["data"]
    return row | {"embedding_sha256": hashlib.sha256(data).hexdigest()}


# --------------------------------------------------------------------------- U1 to U3: the hash


def test_u1_the_hash_of_a_known_vector_is_fixed():
    values = [1.0, -2.5] + [0.0] * (DIMENSION - 2)

    assert integrity.vector_bytes(values)[:12] == bytes.fromhex("060000003f800000c0200000")
    assert len(integrity.vector_bytes(values)) == 4 + 4 * DIMENSION
    assert NORMALIZER_VERSION == "2"  # part of the parameters, so of the hash below
    assert integrity.embedding_sha256(CONTENT, SIMULATED, integrity.vector_bytes(values)) == (
        "9f65436e3eb1e7198c399361df29c5cc1934227cd8782d5d9f2f56013b8ee39f"
    )


@pytest.mark.parametrize("position", [0, DIMENSION // 2, DIMENSION - 1])
def test_u2_one_unit_in_the_last_place_changes_the_hash(position):
    values = [_f32(0.0255)] * DIMENSION
    altered = list(values)
    altered[position] = _next_f32(altered[position])

    assert integrity.canonical_vector(altered) == altered  # it survives the conversion
    hashes = {integrity.embedding_sha256(CONTENT, SIMULATED, _data(v)) for v in (values, altered)}
    assert len(hashes) == 2
    assert "HASH_MISMATCH" in _codes([_row("u", "text", values, data=_data(altered))])


@pytest.mark.parametrize(
    "content, changes",
    [
        ("1" * 64, {}),
        (CONTENT, {"provider": "cohere"}),
        (CONTENT, {"model": "another-model"}),
        (CONTENT, {"space": "another-space"}),
        (CONTENT, {"input_type": "search_query"}),
        (CONTENT, {"dimension": 1535}),
        (CONTENT, {"parameters": {"algorithm": "feature-hash-v2", "normalizer_version": "2"}}),
    ],
    ids=["content", "provider", "model", "space", "input-type", "dimension", "parameters"],
)
def test_u3_every_field_of_the_header_is_part_of_the_hash(content, changes):
    data = _data(_vector())

    assert integrity.embedding_sha256(content, replace(SIMULATED, **changes), data) != (
        integrity.embedding_sha256(CONTENT, SIMULATED, data)
    )


@pytest.mark.parametrize("value", [1.5, None, object()])
def test_u3_parameters_without_one_json_form_are_refused(value):
    with pytest.raises(ValueError, match="parameters"):
        replace(SIMULATED, parameters={"name": value})


# --------------------------------------------------------------------------- U4: float32


def _strtof():
    """The parser of pgvector: the C library, from decimal straight to float32."""
    function = ctypes.CDLL(None).strtof
    function.restype = ctypes.c_float
    function.argtypes = [ctypes.c_char_p, ctypes.c_void_p]
    return lambda text: function(text.encode(), None)


def test_u4_the_literal_and_the_hash_hold_the_same_bits_at_float32_midpoints():
    parse = _strtof()
    # Halfway between two float32 values: rounded once to even, or twice and elsewhere.
    midpoints = [1.0 + 2.0**-24, 1.0 + 3 * 2.0**-24, -(1.0 + 2.0**-24)]
    values = [midpoints[i % 3] / 40 if i % 2 else midpoints[i % 3] for i in range(DIMENSION)]
    assert struct.pack(">f", parse(repr(midpoints[0]))) != struct.pack(">f", midpoints[0])

    literal, digest = store._sealed_row(CONTENT, SIMULATED, values)

    parsed = [parse(item) for item in literal[1:-1].split(",")]
    assert parsed == integrity.canonical_vector(values)
    assert integrity.embedding_sha256(CONTENT, SIMULATED, _data(parsed)) == digest


# --------------------------------------------------------------------------- U5: refusals

# Below the upper bound of the norm before the conversion, above it afterwards.
_ROUNDS_OUT = math.sqrt(integrity.MAX_SQUARED_NORM / DIMENSION) * (1 - 1e-10)


@pytest.mark.parametrize(
    "vector",
    [
        [math.nan] + [0.5] * (DIMENSION - 1),
        [math.inf] + [0.5] * (DIMENSION - 1),
        [-math.inf] + [0.5] * (DIMENSION - 1),
        [1e39] + [0.5] * (DIMENSION - 1),
        [3.5e38] + [0.5] * (DIMENSION - 1),
        [0.5] * (DIMENSION - 1),
        [0.5] * (DIMENSION + 1),
        [0.0] * DIMENSION,
        [-0.0] * DIMENSION,
        [1e-60] * DIMENSION,  # all zeros once it is float32
        [1e-30] * DIMENSION,  # not zero, and pgvector scores it 1.0 against anything
        [1e19] * DIMENSION,
        [_ROUNDS_OUT] * DIMENSION,
        ["0.5"] * DIMENSION,
        [None] * DIMENSION,
    ],
    ids=[
        "nan",
        "inf",
        "minus-inf",
        "overflow",
        "just-over-float32",
        "short",
        "long",
        "zeros",
        "minus-zeros",
        "underflow-to-zero",
        "tiny",
        "huge",
        "out-after-conversion",
        "text",
        "none",
    ],
)
def test_u5_a_vector_that_cannot_be_compared_is_refused(vector):
    with pytest.raises(providers.EmbeddingError):
        integrity.canonical_vector(vector)
    with pytest.raises(providers.EmbeddingError):
        integrity.seal(CONTENT, SIMULATED, vector)


def test_u5_the_values_are_validated_after_the_conversion():
    """Just under the lower bound as float64, inside it as the float32 that is stored."""
    value = math.sqrt(integrity.MIN_SQUARED_NORM / DIMENSION) * (1 - 1e-8)
    assert DIMENSION * value**2 < integrity.MIN_SQUARED_NORM

    assert integrity.canonical_vector([value] * DIMENSION) == [_f32(value)] * DIMENSION


def test_u5_a_component_that_underflows_is_kept_as_zero_when_the_vector_is_not_null():
    values = integrity.canonical_vector([1e-60, 1.0] + [0.0] * (DIMENSION - 2))

    assert values[:2] == [0.0, 1.0]


# --------------------------------------------------------------------------- U6 and U7: verdicts


def test_u6_an_intact_set_has_no_problem():
    rows = [_row(f"u{i}", f"text {i}", _vector(i)) for i in range(5)]

    report = integrity.evaluate(rows, SIMULATED)

    assert report.require(SIMULATED, strict=True) is report
    assert report.units == len(report.snapshot) == 5
    assert report.snapshot == {r["retrieval_unit_id"]: r["embedding_sha256"] for r in rows}


def _run_config(**changes) -> dict:
    return {"run_config": _row("u", "text", _vector())["run_config"] | changes}


@pytest.mark.parametrize(
    "changes, expected",
    [
        ({"data": _data(_vector(7))}, {"HASH_MISMATCH"}),
        ({"embedding_sha256": "f" * 64}, {"HASH_MISMATCH"}),
        ({"embedding_sha256": None}, {"UNSEALED"}),
        ({"parameters_sha256": None}, {"UNSEALED"}),
        ({"provider": "cohere"}, {"HASH_MISMATCH", "PROVIDER_MISMATCH"}),
        ({"embedding_space": "another"}, {"HASH_MISMATCH", "SPACE_MISMATCH"}),
        ({"parameters_sha256": "a" * 64}, {"HASH_MISMATCH", "PARAMETERS_MISMATCH"}),
        ({"dimension": 1535}, {"DIMENSION_MISMATCH", "HASH_MISMATCH"}),
        ({"content": "another text"}, {"UNIT_CONTENT_MISMATCH"}),
        ({"run_type": "SEARCH"}, {"RUN_MISMATCH"}),
        ({"run_type": None, "run_config": None}, {"RUN_MISMATCH"}),
        (_run_config(provider="cohere"), {"RUN_MISMATCH"}),
        (_run_config(model="another-model"), {"RUN_MISMATCH"}),
        (_run_config(input_type="search_query"), {"RUN_MISMATCH"}),
        (_run_config(dimension=1024), {"RUN_MISMATCH"}),
        (_run_config(parameters_sha256="a" * 64), {"RUN_MISMATCH"}),
        (_run_config(operation="DISCARD"), {"RUN_MISMATCH"}),
        ({"run_config": {}}, {"RUN_MISMATCH"}),
    ],
    ids=[
        "vector",
        "hash",
        "no-hash",
        "no-parameters-hash",
        "provider",
        "space",
        "parameters",
        "dimension",
        "unit-text",
        "not-an-embed-run",
        "no-run",
        "run-provider",
        "run-model",
        "run-input-type",
        "run-dimension",
        "run-parameters",
        "discard-run",
        "run-without-identity",
    ],
)
def test_u6_every_defect_has_its_code(changes, expected):
    rows = [_row("u", "text", _vector(), **changes), _row("v", "other", _vector(3))]

    report = integrity.evaluate(rows, SIMULATED)

    assert {p.code for p in report.problems} == expected
    assert {p.units for p in report.problems} == {("u",)}
    with pytest.raises(integrity.EmbeddingIntegrityError):
        report.require(SIMULATED)


@pytest.mark.parametrize(
    "field, value, code",
    [
        ("provider", "cohere", "PROVIDER_MISMATCH"),
        ("embedding_space", "another", "SPACE_MISMATCH"),
        ("parameters_sha256", "a" * 64, "PARAMETERS_MISMATCH"),
    ],
)
def test_u6_a_row_resealed_for_another_identity_is_still_refused(field, value, code):
    row = _resealed(_row("u", "text", _vector(), **{field: value}))

    codes = _codes([row])

    assert code in codes and "HASH_MISMATCH" not in codes  # the hash is right, the origin is not


@pytest.mark.parametrize(
    "values", [[0.0] * DIMENSION, [1e-30] * DIMENSION, [1e19] * DIMENSION], ids=["0", "-", "+"]
)
def test_u6_a_sealed_vector_that_cannot_be_compared_is_invalid(values):
    assert _codes([_row("u", "text", values)]) == {"VECTOR_INVALID"}


def test_u6_stored_bytes_of_another_shape_are_a_dimension_mismatch():
    short = struct.pack(">HH2f", 2, 0, 0.6, 0.8)

    assert "DIMENSION_MISMATCH" in _codes([_row("u", "text", _vector(), data=short)])


def test_u6_a_unit_without_a_vector_is_not_ready_rather_than_altered():
    rows = [_row("u", "text", _vector()), _row("v", "other", _vector(3), data=None)]

    report = integrity.evaluate(rows, SIMULATED)

    assert report.missing == ("v",) and report.problems == ()
    with pytest.raises(integrity.IndexNotReadyError, match="1 units lack an embedding") as failed:
        report.require(SIMULATED)
    assert not isinstance(failed.value, integrity.EmbeddingIntegrityError)


def test_u6_equal_vectors_of_different_texts_fail_only_the_strict_inspection():
    rows = [_row("u", "text", _vector()), _row("v", "other", _vector())]

    report = integrity.evaluate(rows, SIMULATED)

    assert report.require(SIMULATED) is report
    assert {p.units for p in report.duplicates} == {("u",), ("v",)}
    with pytest.raises(integrity.EmbeddingIntegrityError, match="DUPLICATE_VECTOR"):
        report.require(SIMULATED, strict=True)
    # The same text twice is one vector, not a duplicate.
    twice = [_row("u", "text", _vector()), _row("w", "text", _vector())]
    assert integrity.evaluate(twice, SIMULATED).duplicates == ()


def test_u7_two_vectors_swapped_with_their_hashes_are_found():
    first, second = _row("u", "text", _vector(1)), _row("v", "other", _vector(3))
    moved = ("data", "embedding_sha256")
    swapped = [
        first | {name: second[name] for name in moved},
        second | {name: first[name] for name in moved},
    ]

    report = integrity.evaluate(swapped, SIMULATED)

    assert [(p.code, p.units) for p in report.problems] == [
        ("HASH_MISMATCH", ("u",)),
        ("HASH_MISMATCH", ("v",)),
    ]


# --------------------------------------------------------------------------- U8: fingerprint


def _fingerprint(rows: list[dict], identity=SIMULATED) -> dict:
    return integrity.evaluate(rows, SIMULATED).fingerprint(identity)


def test_u8_the_fingerprint_follows_every_vector_and_the_identity_but_not_the_order():
    rows = [_row(f"u{i}", f"text {i}", _vector(i)) for i in range(4)]
    base = _fingerprint(rows)

    assert base["record_format"] == "fac-embedding/1" and base["count"] == 4
    assert base["identity"] == SIMULATED.record()
    assert _fingerprint(rows[::-1]) == base
    another = [*rows[:3], _row("u3", "text 3", _vector(9))]
    assert _fingerprint(another)["snapshot_sha256"] != base["snapshot_sha256"]
    # A vector altered without its hash counts too: the snapshot is recomputed.
    altered = [*rows[:3], rows[3] | {"data": _data(_vector(9))}]
    assert _fingerprint(altered)["snapshot_sha256"] != base["snapshot_sha256"]
    for changes in ({"provider": "cohere"}, {"parameters": {"algorithm": "other"}}):
        assert _fingerprint(rows, replace(SIMULATED, **changes)) != base


# --------------------------------------------------------------------------- U9: Cohere


def test_u9_the_declared_parameters_of_cohere_are_the_ones_sent():
    double = CohereDouble()
    embeddings = cohere_embeddings(double.client())
    identity = integrity.EmbeddingIdentity.of(embeddings)

    embeddings.embed(released_documents(embeddings.boundary, 2), input_type="search_document")
    embeddings.embed(embeddings.boundary.release_query("q"), input_type="search_query")

    declared = {"output_dimension": 1536, "embedding_types": ["float"], "truncate": "NONE"}
    assert identity.parameters == declared
    for _, body in double.requests:
        assert {name: body[name] for name in declared} == declared
        assert set(body) == {"model", "input_type", "texts", *declared}
    assert [body["input_type"] for _, body in double.requests] == [
        "search_document",
        "search_query",
    ]
    assert integrity.identity_of("cohere", config()) == identity


def test_u9_the_simulated_vectors_depend_on_the_normaliser():
    assert SIMULATED.parameters == {
        "algorithm": "feature-hash-v1",
        "normalizer_version": NORMALIZER_VERSION,
    }
    canonical = json.dumps(SIMULATED.parameters, sort_keys=True, separators=(",", ":"))
    assert SIMULATED.parameters_sha256 == _sha(canonical)


# --------------------------------------------------------------------------- U10: the error


def test_u10_an_integrity_failure_is_not_a_provider_or_database_error_and_holds_no_text():
    secret = "CONTENIDO SINTETICO 938271"
    report = integrity.evaluate([_row("u", secret, _vector(), data=_data(_vector(5)))], SIMULATED)

    with pytest.raises(integrity.EmbeddingIntegrityError) as failed:
        report.require(SIMULATED)

    error = failed.value
    assert isinstance(error, store.IndexNotReadyError)
    assert not isinstance(error, providers.ProviderError | psycopg.Error)
    assert "938271" not in str(error) + repr(error) + json.dumps(error.record)
    assert error.record["problems"][0]["units"] == ["u"]


def test_u10_an_evaluation_stops_instead_of_noting_a_failed_case():
    class Broken:
        def search(self, *_, **__):
            raise integrity.EmbeddingIntegrityError("synthetic")

    with pytest.raises(integrity.EmbeddingIntegrityError):
        evaluation.evaluate_strategy(
            Broken(),
            Strategy.DENSE,
            "dev",
            evaluation.load_cases("dev")[:1],
            corpus_verified=True,
        )
