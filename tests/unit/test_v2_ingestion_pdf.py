"""The PDF path on a small synthetic digital PDF. No OCR.

Docling needs its layout and table models. They are not downloaded by the tests: if they are not
in the local Hugging Face cache, the module is skipped (see docs/v2_ingestion/README.md).
"""

import re

import pytest

from financial_ai_copilot.ingestion.model import ExtractionError, content_sha256
from financial_ai_copilot.ingestion.pdf_models import PDF_MODELS, artifacts_path
from v2_ingestion_support import pdf_entry, pdf_models_available
from v2_pdf_fixture import (
    SCANNED_LINES,
    TABLE_ROWS,
    build_pdf,
    build_scanned_pdf,
    build_untitled_pdf,
    image_on_page,
)

if not pdf_models_available():
    pytest.skip("the Docling PDF models are not downloaded", allow_module_level=True)

from financial_ai_copilot.ingestion.conversion import convert

DATA = build_pdf()


@pytest.fixture(scope="module")
def extraction():
    return convert(pdf_entry(DATA), DATA)


def test_each_element_keeps_its_page_and_coordinates(extraction):
    for element in extraction.elements:
        assert element.page_no in (1, 2) and element.source_line_start is None, element
        assert set(element.bbox) == {"l", "t", "r", "b", "coord_origin"}, element
    pages = {e.text: e.page_no for e in extraction.elements}
    assert pages["S1. Resultados"] == 1 and pages["S2. Observaciones"] == 2
    second = [e for e in extraction.elements if e.section_id == "S2"]
    assert {e.page_no for e in second} == {2} and len(second) == 2


def test_the_table_keeps_rows_columns_and_values(extraction):
    table = next(e for e in extraction.elements if e.element_type == "TABLE")
    assert (table.n_rows, table.n_cols, table.section_id) == (4, 3, "S1")
    assert table.table_id == "S1.D1" and table.provenance["table_id_origin"] == "derived"
    grid = {(e.row_idx, e.col_idx): e for e in extraction.elements if e.element_type == "CELL"}
    assert [[grid[r, c].text for c in range(3)] for r in range(4)] == [list(r) for r in TABLE_ROWS]
    assert grid[1, 2].provenance["column_header"] == "2026"
    assert grid[1, 2].provenance["row_header"] == "Ventas netas"
    assert all(grid[0, c].is_column_header for c in range(3))


def test_the_classification_and_determinism_of_a_pdf(extraction):
    assert {(e.trust_level, e.application_id) for e in extraction.elements} == {
        ("UNTRUSTED", "SYN-APP-0003")
    }
    again = convert(pdf_entry(DATA), DATA)
    assert content_sha256(again.elements) == content_sha256(extraction.elements)


def test_a_pdf_without_a_text_layer_is_rejected_because_there_is_no_ocr():
    empty = build_pdf(("0 0 m 100 100 l S\n",))
    with pytest.raises(ExtractionError, match="no text layer"):
        convert(pdf_entry(empty), empty)


def test_a_pdf_with_one_page_without_text_is_not_ingested_partially():
    digital = "BT /F1 11 Tf 72 700 Td (Texto digital de la primera pagina.) Tj ET\n"
    mixed = build_pdf((digital, "0 0 m 100 100 l S\n"))
    with pytest.raises(ExtractionError, match=r"pages \[2\] have no text layer"):
        convert(pdf_entry(mixed), mixed)


# ------------------------------------------------- H1: a scanned page with a digital line on top


def test_a_scanned_page_with_a_digital_overlay_is_not_accepted_as_ingested():
    data = build_scanned_pdf()
    # The figures exist only as pixels of the image: no extraction of text can recover them.
    assert not [line for line in SCANNED_LINES if line.encode("latin-1") in data]
    with pytest.raises(ExtractionError, match=r"pages \[2\].*scanned"):
        convert(pdf_entry(data), data)


# ------------------------------------------------- H3: a PDF without a document title


def test_a_numbered_first_heading_is_a_section_and_not_the_title():
    data = build_untitled_pdf()
    elements = convert(pdf_entry(data), data).elements
    headings = [e for e in elements if e.element_type == "HEADING"]

    assert [(h.section_id, h.section_path, h.page_no) for h in headings] == [
        ("S1", ["S1. Antecedentes"], 1),
        ("S2", ["S2. Conclusiones"], 2),
    ]
    assert [h.provenance["heading_level"] for h in headings] == [2, 2]
    assert {(e.section_id, e.page_no) for e in elements} == {("S1", 1), ("S2", 2)}


def test_a_pdf_with_a_title_keeps_its_hierarchy(extraction):
    headings = [e for e in extraction.elements if e.element_type == "HEADING"]
    title = "Informe sintetico de prueba"
    assert [h.section_path for h in headings] == [
        [title],
        [title, "S1. Resultados"],
        [title, "S2. Observaciones"],
    ]


def test_a_small_image_is_left_out_with_a_warning():
    page = "BT /F1 11 Tf 72 600 Td (Texto digital con un logotipo en la cabecera.) Tj ET\n"
    data = build_pdf((image_on_page(40, 720, 120, 40) + page,))
    result = convert(pdf_entry(data), data)
    assert result.status == "NEEDS_REVIEW"
    assert [(w.code, w.page_no, w.surface_share) for w in result.warnings] == [
        ("UNREAD_IMAGE", 1, 0.0099)
    ]
    assert {e.ingestion_status for e in result.elements} == {"NEEDS_REVIEW"}


def test_the_models_are_the_pinned_commits():
    assert all(re.fullmatch(r"[0-9a-f]{40}", r) for r in PDF_MODELS.values())
    for repository, revision in PDF_MODELS.items():
        link = artifacts_path() / repository.replace("/", "--")
        assert link.resolve().name == revision
