"""Completeness states, without database. Only the PDF conversions need the Docling models."""

import pytest
from docling_core.types.doc import BoundingBox, DoclingDocument, ProvenanceItem, TableData
from docling_core.types.doc.document import DocItemLabel

from financial_ai_copilot.ingestion import store
from financial_ai_copilot.ingestion.conversion import blocked, convert, extract_pdf
from financial_ai_copilot.ingestion.model import UnsupportedContentError
from financial_ai_copilot.ingestion.pdf_inspection import PageInfo
from financial_ai_copilot.ingestion.review import CODES, ReviewWarning, status_of
from v2_ingestion_support import markdown_entry, pdf_entry, pdf_models_available
from v2_pdf_fixture import (
    CHART_AMOUNTS,
    build_chart_pdf,
    build_pdf,
    build_scanned_pdf,
    build_scanned_table_pdf,
    build_small_image_pdf,
    image_on_page,
)

needs_models = pytest.mark.skipif(
    not pdf_models_available(), reason="the Docling PDF models are not downloaded"
)


def _convert(data: bytes):
    return convert(pdf_entry(data), data)


def _codes(extraction) -> list[str]:
    return [w.code for w in extraction.warnings]


def _types(extraction) -> set[str]:
    return {e.element_type for e in extraction.elements}


# ----------------------------------------------------------------------------------- the states


def test_the_state_follows_from_the_warnings():
    assert len(CODES) == len(set(CODES)) == 10
    assert status_of([]) == "INGESTED"
    review = ReviewWarning("UNREAD_IMAGE", "IMAGE", "x")
    block = ReviewWarning("SCANNED_PAGE", "PAGE", "x")
    assert status_of([review]) == "NEEDS_REVIEW"
    assert status_of([review, block]) == "BLOCKED"


@pytest.mark.parametrize(
    ("results", "expected"),
    [
        ([("PROCESSED", "INGESTED"), ("SKIPPED", "INGESTED")], "SUCCEEDED"),
        ([("PROCESSED", "INGESTED"), ("SKIPPED", "NEEDS_REVIEW")], "COMPLETED_WITH_WARNINGS"),
        ([("PROCESSED", "NEEDS_REVIEW"), ("SKIPPED", "BLOCKED")], "PARTIAL"),
        ([("PROCESSED", "INGESTED"), ("REJECTED", None)], "PARTIAL"),
        ([("PROCESSED", "NEEDS_REVIEW"), ("FAILED", None)], "PARTIAL"),
        ([("FAILED", None), ("FAILED", None)], "FAILED"),
    ],
)
def test_the_status_of_a_run(results, expected):
    assert store.run_status([store.Result("x", o, status=s) for o, s in results]) == expected


def test_a_blocked_document_keeps_its_warnings_and_no_element():
    error = UnsupportedContentError(
        "no", [ReviewWarning("PAGE_WITHOUT_TEXT", "PAGE", "no", 2, element_id="x/F1")]
    )
    record = blocked(pdf_entry(b"x"), error)
    assert (record.status, record.elements, record.docling) == ("BLOCKED", [], None)
    assert record.warnings == [ReviewWarning("PAGE_WITHOUT_TEXT", "PAGE", "no", 2)]


def test_a_markdown_link_address_that_is_not_stored_needs_review():
    data = b"# Titulo\n\nVer el [anexo de deudas](https://example.invalid/anexo) adjunto.\n"
    result = convert(markdown_entry(data), data)
    assert (result.status, _codes(result)) == ("NEEDS_REVIEW", ["UNSTORED_LINK"])
    assert "example.invalid/anexo" in result.warnings[0].reason


def test_a_markdown_source_without_content_is_not_ingested():
    data = b"<!-- only a comment -->\n"
    with pytest.raises(UnsupportedContentError, match="no content"):
        convert(markdown_entry(data), data)


# ------------------------------------------------- a DoclingDocument made by hand: no models


def _prov(top: float) -> ProvenanceItem:
    box = BoundingBox(l=72, t=top, r=300, b=top - 20)
    return ProvenanceItem(page_no=1, bbox=box, charspan=(0, 0))


def _document(*texts: str) -> DoclingDocument:
    document = DoclingDocument(name="made")
    for i, text in enumerate(texts):
        document.add_text(label=DocItemLabel.TEXT, text=text, prov=_prov(700 - 30 * i))
    return document


def _page(text: str) -> dict[int, PageInfo]:
    return {1: PageInfo(612, 792, 0.0, 0, text)}


def test_a_table_of_zero_rows_and_columns_is_not_an_empty_financial_table():
    document = _document("Balance resumido.")
    document.add_table(data=TableData(num_rows=0, num_cols=0, table_cells=[]), prov=_prov(500))

    result = extract_pdf(pdf_entry(b"x"), document, _page("Balance resumido."))

    assert result.status == "NEEDS_REVIEW" and "TABLE" not in _types(result)
    unread = next(e for e in result.elements if e.element_type == "UNREAD_TABLE")
    assert (unread.page_no, unread.table_id, unread.n_rows) == (1, "S0.D1", None)
    assert unread.provenance["docling_ref"] == "#/tables/0" and unread.bbox
    (warning,) = result.warnings
    assert (warning.code, warning.object_type) == ("EMPTY_TABLE", "TABLE")
    assert warning.element_id == unread.element_id and warning.surface_share > 0


def test_digital_text_that_reaches_no_element_needs_review():
    result = extract_pdf(
        pdf_entry(b"x"), _document("Ventas del periodo."), _page("Ventas del periodo.\n987,654")
    )
    assert (result.status, _codes(result)) == ("NEEDS_REVIEW", ["UNEXTRACTED_TEXT"])
    assert "987,654" in result.warnings[0].reason


# --------------------------------------------------------------------- real PDF conversions


@needs_models
@pytest.mark.parametrize("share", [0.03, 0.05, 0.09])
def test_a_small_scanned_table_needs_review(share):
    result = _convert(build_scanned_table_pdf(share))

    assert result.status == "NEEDS_REVIEW" and "TABLE" not in _types(result)
    assert _codes(result) == ["UNREAD_IMAGE", "EMPTY_TABLE"]
    assert result.warnings[0].surface_share == pytest.approx(share, abs=1e-3)
    assert "UNREAD_TABLE" in _types(result)


@needs_models
@pytest.mark.parametrize(
    ("image", "share"),
    [
        (image_on_page(400, 100, 49, 39.6), 0.004),  # a small scan with information
        (image_on_page(500, 740, 36, 27), 0.002),  # a logo: nothing says it is decorative
    ],
    ids=["scan_0_4_percent", "logo"],
)
def test_an_unclassified_small_image_needs_review(image, share):
    result = _convert(build_small_image_pdf(image))

    assert (result.status, _codes(result)) == ("NEEDS_REVIEW", ["UNREAD_IMAGE"])
    assert result.warnings[0].surface_share == pytest.approx(share, abs=1e-3)


@needs_models
def test_a_scanned_page_of_70_percent_is_blocked():
    data = build_scanned_pdf()
    with pytest.raises(UnsupportedContentError) as caught:
        _convert(data)
    record = blocked(pdf_entry(data), caught.value)
    assert (record.status, record.elements) == ("BLOCKED", [])
    (warning,) = record.warnings
    assert (warning.code, warning.page_no) == ("SCANNED_PAGE", 2)
    assert warning.surface_share == pytest.approx(0.7023, abs=1e-3)


@needs_models
def test_the_amounts_of_a_vector_chart_are_kept_and_it_needs_review():
    result = _convert(build_chart_pdf())

    figure = next(e for e in result.elements if e.element_type == "FIGURE")
    inside = {e.text: e for e in result.elements if e.parent_element_id == figure.element_id}
    assert set(CHART_AMOUNTS) <= set(inside)
    assert inside["120,500"].page_no == 1 and inside["120,500"].bbox
    assert inside["120,500"].provenance["inside_graphic"] == figure.provenance["docling_ref"]
    assert (result.status, _codes(result)) == ("NEEDS_REVIEW", ["GRAPHIC_CONTENT"])
    assert result.warnings[0].element_id == figure.element_id


@needs_models
def test_a_complete_digital_pdf_is_ingested():
    result = _convert(build_pdf())
    assert (result.status, result.warnings) == ("INGESTED", [])
    assert {e.ingestion_status for e in result.elements} == {"INGESTED"}
