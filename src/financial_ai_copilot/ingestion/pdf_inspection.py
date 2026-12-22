"""What each PDF page holds, read from the PDF itself and not from Docling.

Extracted elements are no evidence that nothing was lost: what exists only as pixels is not seen,
and layout analysis may leave digital text out. So every page is read with docling-parse (the PDF
reader Docling uses): the surface painted with images, and all the digital text.

The image measure is the union of the visible image rectangles over the visible page. It also sees
inline images, image masks, images inside forms and patterns. It is a geometric indicator, not a
classification: see the limitations in docs/v2_ingestion/README.md.
"""

from dataclasses import dataclass
from io import BytesIO
from itertools import pairwise

# A page whose images reach this share of its surface is taken as holding scanned content and the
# document is BLOCKED. Smaller images leave it NEEDS_REVIEW.
MAX_IMAGE_COVERAGE = 0.10

Box = tuple[float, float, float, float]  # left, bottom, right, top


@dataclass(frozen=True)
class PageInfo:
    width: float
    height: float
    image_share: float  # 0 to 1
    images: int
    text: str  # every digital text line of the page


def _union_area(boxes: list[Box]) -> float:
    """Area of the union, so that overlaps count once and a scan cut in strips adds up."""
    area = 0.0
    for left, right in pairwise(sorted({x for box in boxes for x in (box[0], box[2])})):
        covered, reached = 0.0, float("-inf")
        for bottom, top in sorted((b, t) for x0, b, x1, t in boxes if x0 <= left and x1 >= right):
            covered += max(0.0, top - max(bottom, reached))
            reached = max(reached, top)
        area += covered * (right - left)
    return area


def inspect_pages(data: bytes) -> dict[int, PageInfo]:
    from docling_parse.pdf_parser import ContentConfig, DoclingPdfParser

    document = DoclingPdfParser(loglevel="fatal").load(BytesIO(data))
    try:
        pages = {}
        for number in range(1, document.number_of_pages() + 1):
            page = document.get_page(
                number, content_config=ContentConfig(include_bitmap_bytes=False)
            )
            width, height = page.dimension.width, page.dimension.height
            boxes = []
            for image in page.bitmap_resources:
                r = image.rect
                xs, ys = (r.r_x0, r.r_x1, r.r_x2, r.r_x3), (r.r_y0, r.r_y1, r.r_y2, r.r_y3)
                box = (max(min(xs), 0), max(min(ys), 0), min(max(xs), width), min(max(ys), height))
                if box[0] < box[2] and box[1] < box[3]:
                    boxes.append(box)
            pages[number] = PageInfo(
                width,
                height,
                _union_area(boxes) / (width * height),
                len(boxes),
                "\n".join(cell.text for cell in page.textline_cells),
            )
        return pages
    finally:
        document.unload()


def image_coverage(data: bytes) -> dict[int, float]:
    """For each page number, the share of the page covered by images (0 to 1)."""
    return {number: page.image_share for number, page in inspect_pages(data).items()}
