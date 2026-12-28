"""Normalisation (negations, dates, currencies, percentages, identifiers), RRF and depth."""

import pytest

from financial_ai_copilot.retrieval import config as configuration
from financial_ai_copilot.retrieval.config import load_config
from financial_ai_copilot.retrieval.evaluation import benchmark_modules, ndcg_at_5
from financial_ai_copilot.retrieval.normalize import exact_terms, search_text
from financial_ai_copilot.retrieval.ranking import (
    Candidate,
    Scored,
    order_key,
    reciprocal_rank_fusion,
    section_ranks,
    top_sections,
)

# --------------------------------------------------------------------------- normalisation


@pytest.mark.parametrize(
    "left, right",
    [
        ("aprobación", "aprobacion"),
        ("obligación", "OBLIGACION"),
        ("antigüedad", "antiguedad"),
        ("decisión", "decision"),
        ("90,000.00", "90000"),
        ("S/ 75,000", "PEN 75,000"),
    ],
)
def test_the_same_words_and_amounts_are_searched_alike(left, right):
    assert search_text(left).split() == search_text(right).split()


@pytest.mark.parametrize(
    "text, terms",
    [
        ("interés del 1,5 %", ["pct:1.5"]),
        ("tasa del 22,5 %", ["pct:22.5"]),
        ("S/ 1,50", ["num:1.5"]),
        ("S/. 90,000", ["num:90000"]),
        ("S/.90,000", ["num:90000"]),
        ("90 000 PEN", ["num:90000"]),
        ("USD 5000", ["num:5000"]),
        ("US$ 5,000", ["num:5000"]),
        ("1.234,56 PEN", ["num:1234.56"]),
        ("2000 PEN", ["num:2000"]),
        ("PEN 2,000", ["num:2000"]),
        ("2026-12-15", ["date:2026-12-15", "month:2026-12"]),
        ("31/12/2025", ["date:2025-12-31", "month:2025-12"]),
        ("1º de julio de 2026", ["date:2026-07-01", "month:2026-07"]),
        ("noviembre de 2026", ["month:2026-11"]),
        ("1 de julio", []),  # a day is not an amount
        ("ejercicio 2025", ["year:2025"]),  # nor a year
        ("SYN-APP-0003", ["id:syn-app-0003"]),
        ("SYN-POL-CRED", ["id:syn-pol-cred"]),
        ("SYN-EXP-0003_v1.0", ["id:syn-exp-0003"]),
        ("versión 1.0", ["version:1.0"]),  # once, not also as a number
        ("versiones 1.0 y 2.0", ["version:1.0", "version:2.0"]),
        ("política 2.0", ["version:2.0"]),
        ("Valor: 22 | Unidad: %", ["pct:22"]),  # a table of the serializer
        ("no ha sido registrado", ["neg:registrado"]),
        ("no aprobada", ["neg:aprobado"]),
        ("no cumple ni presenta garantía", ["neg:cumple", "neg:presenta"]),
    ],
)
def test_each_piece_of_a_text_becomes_one_kind_of_term(text, terms):
    assert exact_terms(text) == terms


@pytest.mark.parametrize(
    "left, right",
    [("US$ 5,000", "USD 5000"), ("S/. 90,000", "90 000 soles"), ("1,5 %", "1.5 %")],
)
def test_the_financial_formats_are_searched_alike(left, right):
    assert sorted(search_text(left).split()) == sorted(search_text(right).split())


def test_the_normalizer_version_separates_the_index(monkeypatch):
    chunking = load_config().chunking
    current = chunking.index_id

    monkeypatch.setattr(configuration, "NORMALIZER_VERSION", "1")

    assert chunking.index_id != current


def test_the_enie_is_kept():
    assert search_text("año") != search_text("ano")


@pytest.mark.parametrize(
    "text, term",
    [
        ("La solicitud no está aprobada", "neg:aprobado"),
        ("en evaluación, sin decisión registrada", "neg:decision"),
        ("Las constancias no fueron recibidas", "neg:recibido"),
        ("SYN-APP-0003", "id:syn-app-0003"),
        ("SYN-APP-0004", "id:syn-app-0004"),
        ("la obligación OBL-0003-01", "id:obl-0003-01"),
        ("una TEA de 22 %", "pct:22"),
        ("el 1.5% mensual", "pct:1.5"),
        ("22 por ciento", "pct:22"),
        ("vence el 2027-05-31", "date:2027-05-31"),
        ("al 30/11/2026", "date:2026-11-30"),
        ("el 30 de noviembre de 2026", "date:2026-11-30"),
        ("el 1 de setiembre de 2026", "date:2026-09-01"),
        ("flujo de septiembre de 2026", "month:2026-09"),
        ("la versión 2.0", "version:2.0"),
        ("por 3,150,000.00 PEN", "num:3150000"),
        ("212.0 miles", "num:212"),
    ],
)
def test_exact_terms_keep_what_full_text_search_loses(text, term):
    assert term in exact_terms(text)


@pytest.mark.parametrize(
    "text",
    [
        "Saldo final (PEN): 14,347.93\nEnero de 2027",  # the end of an amount, another line
        "14,347.93 enero de 2027",
        "el 31/02/2027",
    ],
)
def test_no_date_is_made_out_of_an_amount_or_an_impossible_day(text):
    assert not [t for t in exact_terms(text) if t.startswith("date:")]


def test_identifiers_and_dates_are_not_read_as_amounts():
    terms = exact_terms("SYN-APP-0003 y OBL-0003-01 el 2026-12-15")

    assert not [t for t in terms if t.startswith("num:")]
    assert exact_terms("el crédito está aprobado") == []


# --------------------------------------------------------------------------- ranking


def unit(document: str, section: str, position: int, suffix: str = "") -> Candidate:
    return Candidate(
        retrieval_unit_id=f"{document}/1.0/{section}/U{position}{suffix}",
        document_id=document,
        document_version="1.0",
        section_id=section,
        position=position,
        unit_kind="TEXT",
        content="synthetic",
        content_sha256="0" * 64,
        source_sha256="0" * 64,
        application_id=None,
        document_scope="SHARED",
        trust_level="TRUSTED",
        verification_status="NOT_APPLICABLE",
        ingestion_status="INGESTED",
        element_ids=(),
    )


def scored(*units: Candidate) -> list[Scored]:
    return [Scored(u, 1.0 - i / 100) for i, u in enumerate(units)]


A, A2 = unit("D1", "S1", 1), unit("D1", "S1", 2)
B, C = unit("D1", "S2", 3), unit("D2", "S1", 4)
PREAMBLE = unit("D1", "S0", 0)


def test_a_section_counts_once_however_many_chunks_it_has():
    ranks = section_ranks(scored(A, A2, B))

    assert {k: v[0] for k, v in ranks.items()} == {"D1/1.0/S1": 1, "D1/1.0/S2": 2}


def test_rrf_adds_the_reciprocal_section_ranks_and_keeps_both_rankings():
    fused = reciprocal_rank_fusion(scored(A, A2, B), scored(B, C), k=60)

    assert [f.section for f in fused] == ["D1/1.0/S2", "D1/1.0/S1", "D2/1.0/S1"]
    best = fused[0]
    assert best.score == pytest.approx(1 / 62 + 1 / 61)
    assert (best.lexical_rank, best.vector_rank) == (2, 1)
    assert best.representative == B
    first = fused[1]
    assert first.score == pytest.approx(1 / 61)  # two chunks, counted once
    assert (first.lexical_rank, first.vector_rank, first.representative) == (1, None, A)
    assert first.units == (A, A2)  # the references of both chunks are kept


def test_the_representative_comes_from_the_list_that_ranks_the_section_best():
    fused = reciprocal_rank_fusion(scored(B, A), scored(A2), k=60)

    assert fused[0].section == "D1/1.0/S1" and fused[0].representative == A2


def test_rrf_k_is_configurable_and_ties_follow_document_and_position():
    fused = reciprocal_rank_fusion(scored(C), scored(B), k=10)

    assert [f.score for f in fused] == [pytest.approx(1 / 11)] * 2
    assert [f.section for f in fused] == ["D1/1.0/S2", "D2/1.0/S1"]


def test_five_distinct_sections_are_read_past_repeated_chunks_and_the_preamble():
    others = [unit("D3", f"S{n}", 10 + n) for n in range(1, 8)]
    ranked = scored(PREAMBLE, A, A2, B, C, *others)

    sections, examined = top_sections(ranked)

    assert [s for s, _ in sections] == [
        "D1/1.0/S1",
        "D1/1.0/S2",
        "D2/1.0/S1",
        "D3/1.0/S1",
        "D3/1.0/S2",
    ]
    assert examined == 7
    assert top_sections(scored(A, A2)) == ([("D1/1.0/S1", scored(A)[0])], 2)
    many = scored(*[unit("D1", "S1", n, f"-{n}") for n in range(60)])
    assert top_sections(many)[1] == 50  # the budget


def test_the_runtime_depth_rule_is_the_frozen_one():
    _, rules = benchmark_modules()
    ranked = sorted(scored(PREAMBLE, B, A, C, A2), key=order_key)
    chunks = [
        (
            item.score,
            item.unit.document_id,
            item.unit.document_version,
            item.unit.position,
            [item.unit.section_id] if item.unit.canonical_section else [],
        )
        for item in ranked
    ]

    sections, examined = rules.ranked_sections(chunks)

    mine, my_examined = top_sections(ranked)
    assert ([s for s, _ in mine], my_examined) == (sections, examined)


def test_ndcg_reproduces_the_worked_example_of_the_metrics_file():
    sections = ["A/S2", "A/S3", "A/S4", "B/S1", "C/S5"]

    assert round(ndcg_at_5(sections, {"A/S3", "C/S5"}), 4) == 0.6241
    assert ndcg_at_5(["x"], {"x"}) == 1.0
    assert ndcg_at_5([], {"x"}) == 0.0
