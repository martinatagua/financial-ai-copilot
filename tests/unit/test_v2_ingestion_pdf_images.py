"""H1: images of a PDF page are found in the PDF itself. Needs no Docling model."""

import pytest

from financial_ai_copilot.ingestion.conversion import convert
from financial_ai_copilot.ingestion.model import ExtractionError
from financial_ai_copilot.ingestion.pdf_inspection import MAX_IMAGE_COVERAGE, image_coverage
from v2_ingestion_support import pdf_entry
from v2_pdf_fixture import (
    PAGE_HEIGHT,
    PAGE_WIDTH,
    build_pdf,
    build_scanned_pdf,
    image_on_page,
)

PAGE_AREA = PAGE_WIDTH * PAGE_HEIGHT
TEXT = "BT /F1 11 Tf 72 740 Td (Linea de texto digital superpuesta.) Tj ET\n"
# An inline image (BI ... EI) instead of an image object.
INLINE = "q 500 0 0 600 50 50 cm BI /W 2 /H 2 /CS /G /BPC 8 /F /AHx ID 00FF00FF> EI Q\n"


def _coverage(content: str) -> float:
    return image_coverage(build_pdf((content,)))[1]


def test_a_digital_page_has_no_image():
    assert image_coverage(build_pdf()) == {1: 0.0, 2: 0.0}


def test_the_scanned_page_of_the_fixture_is_measured():
    coverage = image_coverage(build_scanned_pdf())
    assert coverage[1] == 0.0
    assert coverage[2] == pytest.approx(532 * 640 / PAGE_AREA, abs=1e-3)


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        (image_on_page(0, 0, PAGE_WIDTH, PAGE_HEIGHT), 1.0),
        ("/ScanForm Do\n", 1.0),
        (INLINE, 500 * 600 / PAGE_AREA),
        # A scan cut in strips, none of them large on its own.
        ("".join(image_on_page(40, 60 + 30 * i, 500, 30) for i in range(10)), 150000 / PAGE_AREA),
        # Overlapping images count once.
        (image_on_page(40, 60, 300, 300) * 3, 90000 / PAGE_AREA),
        # Only what is visible counts.
        (image_on_page(PAGE_WIDTH - 100, 0, 500, PAGE_HEIGHT), 100 / PAGE_WIDTH),
        (image_on_page(2000, 0, 500, 500), 0.0),
    ],
    ids=["full_page", "inside_form", "inline", "strips", "overlap", "half_outside", "outside"],
)
def test_the_covered_surface(content, expected):
    assert _coverage(content + TEXT) == pytest.approx(expected, abs=1e-3)


@pytest.mark.parametrize(
    "content",
    [image_on_page(40, 60, 532, 640), "/ScanForm Do\n", INLINE],
    ids=["scan", "inside_form", "inline"],
)
def test_a_page_with_a_large_image_and_digital_text_is_refused(content):
    data = build_pdf((content + TEXT,))
    with pytest.raises(ExtractionError, match=r"pages \[1\].*scanned"):
        convert(pdf_entry(data), data)


def test_the_threshold_separates_a_logo_from_a_scan():
    logo = _coverage(image_on_page(40, 720, 120, 40) + TEXT)
    assert 0 < logo < MAX_IMAGE_COVERAGE
    side = (PAGE_AREA * MAX_IMAGE_COVERAGE) ** 0.5
    assert _coverage(image_on_page(10, 10, side + 2, side + 2)) >= MAX_IMAGE_COVERAGE


def test_a_pdf_that_cannot_be_read_is_refused():
    data = b"%PDF-1.4\nbroken"
    with pytest.raises(ExtractionError, match="cannot be inspected"):
        convert(pdf_entry(data), data)
