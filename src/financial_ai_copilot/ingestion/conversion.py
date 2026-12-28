"""Docling conversion of Markdown and digital PDF into elements with provenance.

Markdown: Docling gives the structure; the source map gives lines and literal text. Both must
match one to one, so nothing can be lost, added or altered without the document being rejected.

PDF: Docling gives structure, pages and bounding boxes. Only digital PDFs with a text layer are
supported; there is no OCR. Whatever is not read is recorded as a warning, which leaves the
document NEEDS_REVIEW or BLOCKED (see review): a page with a large image or without text blocks
it; smaller images, graphics, unreadable tables and digital text missing from the elements call
for review. The layout and table models are fetched from Hugging Face at pinned commits (see
pdf_models) into the user's cache, never into the repository.
"""

import io
import os
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field, replace
from functools import cache
from importlib.metadata import version
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from docling.datamodel.base_models import ConversionStatus, DocumentStream, InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling_core.types.doc import DoclingDocument
from docling_core.types.doc.document import ContentLayer

from financial_ai_copilot.ingestion.catalog import CatalogEntry
from financial_ai_copilot.ingestion.markdown_source import Block, parse_markdown
from financial_ai_copilot.ingestion.model import (
    SECTION_HEADING,
    Builder,
    Element,
    ExtractionError,
    UnsupportedContentError,
)
from financial_ai_copilot.ingestion.pdf_inspection import (
    MAX_IMAGE_COVERAGE,
    PageInfo,
    inspect_pages,
)
from financial_ai_copilot.ingestion.pdf_models import artifacts_path
from financial_ai_copilot.ingestion.review import ReviewWarning, status_of

PARSER_NAME = "docling-slim"


def parser_version() -> str:
    return version(PARSER_NAME)


@dataclass
class Extraction:
    entry: CatalogEntry
    elements: list[Element]
    docling: dict[str, Any] | None  # Docling's own structured export, kept for audit
    ignored_comments: int = 0
    warnings: list[ReviewWarning] = field(default_factory=list)  # content that was not read
    status: str = "INGESTED"


def _extraction(
    entry: CatalogEntry,
    elements: list[Element],
    docling: dict[str, Any],
    warnings: list[ReviewWarning],
    comments: int = 0,
) -> Extraction:
    if not elements:
        raise UnsupportedContentError("no content was extracted", warnings)
    status = status_of(warnings)
    for element in elements:
        element.ingestion_status = status
    return Extraction(entry, elements, docling, comments, warnings, status)


def blocked(entry: CatalogEntry, error: Exception) -> Extraction:
    """What is recorded of a document that cannot be processed: warnings and no content."""
    warnings = getattr(error, "warnings", None) or [
        ReviewWarning("UNSUPPORTED_CONTENT", "DOCUMENT", str(error))
    ]
    # No element is stored, so no warning can point at one.
    warnings = [replace(w, element_id=None) for w in warnings]
    return Extraction(entry, [], None, warnings=warnings, status="BLOCKED")


@cache
def _converter(source_format: str) -> DocumentConverter:
    if source_format == "MARKDOWN":
        return DocumentConverter(allowed_formats=[InputFormat.MD])
    options = PdfPipelineOptions(
        do_ocr=False, do_table_structure=True, artifacts_path=artifacts_path()
    )
    return DocumentConverter(
        allowed_formats=[InputFormat.PDF],
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)},
    )


def _run(source_format: str, name: str, data: bytes) -> DoclingDocument:
    try:
        stream = DocumentStream(name=name, stream=io.BytesIO(data))
        result = _converter(source_format).convert(stream)
    except Exception as exc:  # Docling raises many types; the document is rejected either way
        raise ExtractionError(f"Docling could not convert it ({type(exc).__name__})") from exc
    if result.status != ConversionStatus.SUCCESS:
        raise ExtractionError(f"Docling conversion status: {result.status.value}")
    return result.document


def convert(entry: CatalogEntry, data: bytes) -> Extraction:
    if entry.source_format == "MARKDOWN":
        return _convert_markdown(entry, data)
    return _convert_pdf(entry, data)


# ------------------------------------------------------------------------------------ Markdown


def _children(document: DoclingDocument, node: Any) -> list[Any]:
    return [ref.resolve(document) for ref in node.children]


def _is_inline(node: Any) -> bool:
    return type(node).__name__ == "InlineGroup"


def _inline_text(document: DoclingDocument, node: Any) -> str:
    if not _is_inline(node):
        return node.text
    return "".join(_inline_text(document, child) for child in _children(document, node))


def _units(document: DoclingDocument, node: Any) -> list[tuple[str, str, Any]]:
    """(kind, text, item) of a Docling Markdown document in reading order."""
    units: list[tuple[str, str, Any]] = []
    for item in _children(document, node):
        name = type(item).__name__
        if name in ("ListGroup", "OrderedList", "UnorderedList"):
            units.append(("list_start", "", item))
            units += _units(document, item)
            units.append(("list_end", "", item))
        elif name == "GroupItem":
            units += _units(document, item)
        elif _is_inline(item):
            units.append(("paragraph", _inline_text(document, item), item))
        elif name == "TableItem":
            units.append(("table", "", item))  # its children are rich cells, already in the grid
        elif name in ("TitleItem", "SectionHeaderItem", "ListItem", "TextItem", "CodeItem"):
            text, rest = item.text, _children(document, item)
            if not text and rest and _is_inline(rest[0]):
                text, rest = _inline_text(document, rest[0]), rest[1:]
            kind = {
                "TitleItem": "heading",
                "SectionHeaderItem": "heading",
                "ListItem": "list_item",
                "CodeItem": "code",
            }.get(name, "paragraph")
            units.append((kind, text, item))
            if rest:
                holder = item.model_copy(update={"children": item.children[-len(rest) :]})
                units += _units(document, holder)
        else:
            raise UnsupportedContentError(f"unsupported element: {name}")
    return units


def _key(text: str) -> str:
    return "".join(text.split())


def _check(unit: tuple[str, str, Any], block: Block) -> None:
    kind, text, item = unit
    where = f"line {block.line_start}"
    if kind != block.kind:
        raise UnsupportedContentError(
            f"{where}: Docling reads a {kind}, the source has a {block.kind}"
        )
    if kind != "table":
        if _key(text) != _key(block.text):
            raise UnsupportedContentError(
                f"{where}: the text read by Docling differs from the source"
            )
        return
    data = item.data
    if (data.num_rows, data.num_cols) != (len(block.rows), len(block.rows[0])):
        raise UnsupportedContentError(f"{where}: table size differs between Docling and the source")
    for cell in data.table_cells:
        row, col = cell.start_row_offset_idx, cell.start_col_offset_idx
        source = block.rows[row][col] if col < len(block.rows[row]) else ""
        if _key(cell.text) != _key(source):
            raise UnsupportedContentError(f"{where}: cell r{row}c{col} differs from the source")


def _convert_markdown(entry: CatalogEntry, data: bytes) -> Extraction:
    source = parse_markdown(data)
    name = f"{entry.document_id}_v{entry.document_version}.md"
    document = _run("MARKDOWN", name, source.parser_view.encode("utf-8"))
    units = _units(document, document.body)
    blocks = list(source.blocks)
    content = [u for u in units if u[0] not in ("list_start", "list_end")]
    if len(content) != len(blocks):
        raise UnsupportedContentError(
            f"Docling reads {len(content)} blocks and the source has {len(blocks)}"
        )
    for unit, block in zip(content, blocks, strict=True):
        _check(unit, block)

    builder = Builder(entry)
    lists: list[Element] = []  # open lists, outermost first
    items: list[int] = []  # item counter of each open list
    last_item: list[Element | None] = []
    pending = iter(blocks)
    base = {"parser": f"{PARSER_NAME} {parser_version()}", "source_format": "MARKDOWN"}
    for kind, _, item in units:
        if kind == "list_start":
            lists.append(None)  # created with its first item, which gives its first line
            items.append(0)
            last_item.append(None)
            continue
        if kind == "list_end":
            lists.pop(), items.pop(), last_item.pop()
            continue
        block = next(pending)
        values: dict[str, Any] = {
            "source_line_start": block.line_start,
            "source_line_end": block.line_end,
            "provenance": {**base, "docling_ref": item.self_ref},
        }
        if kind == "heading":
            builder.heading(block.level, block.text, **values)
        elif kind == "table":
            _add_table(builder, block, item, values)
        elif kind == "list_item":
            if lists[-1] is None:
                parent = next((e for e in reversed(last_item[:-1]) if e), None)
                list_id = (
                    f"{parent.element_id}/L1"
                    if parent
                    else f"{builder.prefix()}/L{builder.count('L')}"
                )
                lists[-1] = builder.add(
                    list_id,
                    "LIST",
                    "",
                    parent=parent and parent.element_id,
                    source_line_start=block.line_start,
                    source_line_end=block.line_end,
                    provenance=dict(base),
                )
            for open_list in lists:
                if open_list is not None:
                    open_list.source_line_end = block.line_end
            items[-1] += 1
            last_item[-1] = builder.add(
                f"{lists[-1].element_id}/I{items[-1]}",
                "LIST_ITEM",
                block.text,
                parent=lists[-1].element_id,
                **values,
            )
        else:
            letter, element_type = ("C", "CODE") if kind == "code" else ("P", "PARAGRAPH")
            builder.add(
                f"{builder.prefix()}/{letter}{builder.count(letter)}",
                element_type,
                block.text,
                **values,
            )
    warnings = [
        ReviewWarning("UNSTORED_LINK", "LINK", f"the address of a link is not stored: {target}")
        for target in source.links
    ]
    exported = document.export_to_dict()
    return _extraction(entry, builder.elements, exported, warnings, source.comments)


def _add_table(builder: Builder, block: Block, item: Any, values: dict[str, Any]) -> None:
    annotation = block.annotation
    if annotation:
        table_id = annotation.table_id
        if not table_id.startswith(f"{builder.section_id}."):
            raise UnsupportedContentError(f"table {table_id} is annotated outside its section")
    else:
        table_id = f"{builder.section_id or 'S0'}.D{builder.count('D')}"
    n_rows, n_cols = len(block.rows), len(block.rows[0])
    values["provenance"]["table_id_origin"] = "annotation" if annotation else "derived"
    table = builder.add(
        f"{builder.prefix()}/{table_id}",
        "TABLE",
        "",
        table_id=table_id,
        n_rows=n_rows,
        n_cols=n_cols,
        unit=annotation.unit if annotation else None,
        **values,
    )
    cells = {(c.start_row_offset_idx, c.start_col_offset_idx): c for c in item.data.table_cells}
    for (row, col), cell in sorted(cells.items()):
        text = block.rows[row][col] if col < len(block.rows[row]) else ""
        builder.add(
            f"{table.element_id}/r{row}c{col}",
            "CELL",
            text,
            parent=table.element_id,
            table_id=table_id,
            row_id=annotation.rows[row - 1] if annotation and row else None,
            column_id=annotation.columns[col - 1] if annotation and col else None,
            row_idx=row,
            col_idx=col,
            row_span=cell.row_span,
            col_span=cell.col_span,
            is_column_header=cell.column_header,
            # An annotated table labels its rows with the first column.
            is_row_header=bool(row and not col) if annotation else cell.row_header,
            n_rows=n_rows,
            n_cols=n_cols,
            unit=table.unit,
            source_line_start=block.row_lines[row],
            source_line_end=block.row_lines[row],
            provenance={
                **values["provenance"],
                "column_header": block.rows[0][col],
                "row_header": block.rows[row][0],
            },
        )


# ----------------------------------------------------------------------------------------- PDF


def _box(bbox: Any) -> dict[str, Any]:
    return {
        **{side: round(float(getattr(bbox, side)), 2) for side in ("l", "t", "r", "b")},
        "coord_origin": bbox.coord_origin.value,
    }


def _image_warnings(pages: dict[int, PageInfo]) -> list[ReviewWarning]:
    """One warning per page with images: blocking when they are large, for review otherwise."""
    warnings = []
    for number, page in sorted(pages.items()):
        if not page.images:
            continue
        share = round(page.image_share, 4)
        if page.image_share >= MAX_IMAGE_COVERAGE:
            detail = f"images reach {MAX_IMAGE_COVERAGE:.0%} of the page: possible scanned content"
            warnings.append(ReviewWarning("SCANNED_PAGE", "PAGE", detail, number, share))
        else:
            detail = f"{page.images} image(s) not read; they may hold information"
            warnings.append(ReviewWarning("UNREAD_IMAGE", "IMAGE", detail, number, share))
    return warnings


def _convert_pdf(entry: CatalogEntry, data: bytes) -> Extraction:
    try:
        pages = inspect_pages(data)
    except Exception as exc:
        raise ExtractionError(f"the PDF cannot be inspected ({type(exc).__name__})") from exc
    # Before the models: a scan needs none to be refused.
    warnings = _image_warnings(pages)
    if scanned := [w.page_no for w in warnings if w.code == "SCANNED_PAGE"]:
        raise UnsupportedContentError(
            f"pages {scanned} hold possible scanned content; OCR is not implemented", warnings
        )
    name = f"{entry.document_id}_v{entry.document_version}.pdf"
    return extract_pdf(entry, _run("PDF", name, data), pages)


# Page headers and footers are content too: they often carry units or dates.
_LAYERS = {ContentLayer.BODY, ContentLayer.FURNITURE}


def extract_pdf(
    entry: CatalogEntry, document: DoclingDocument, pages: dict[int, PageInfo]
) -> Extraction:
    """Elements and warnings of a converted PDF. ``pages`` is what the PDF itself holds."""
    builder = Builder(entry)
    warnings = _image_warnings(pages)
    base = {"parser": f"{PARSER_NAME} {parser_version()}", "source_format": "PDF"}
    open_list: Element | None = None
    items = 0
    for item, _ in document.iterate_items(included_content_layers=_LAYERS):
        label = item.label.value
        values = _located(item, label, base)
        if label != "list_item":
            open_list = None
        if label in ("picture", "chart"):
            _add_figure(builder, document, item, values, pages, warnings)
        elif label in ("title", "section_header"):
            # Docling gives no reliable heading levels. A numbered heading is always a section;
            # an unnumbered one is the title only as the first heading, on the first page.
            opens = not builder.path and (label == "title" or values["page_no"] == 1)
            level = 1 if opens and not SECTION_HEADING.match(item.text) else 2
            builder.heading(level, item.text, **values)
        elif label == "table":
            _add_pdf_table(builder, item, values, pages, warnings)
        elif label == "list_item":
            if open_list is None:
                open_list, items = (
                    builder.add(
                        f"{builder.prefix()}/L{builder.count('L')}",
                        "LIST",
                        "",
                        page_no=values["page_no"],
                        provenance=dict(base),
                    ),
                    0,
                )
            items += 1
            values["provenance"]["marker"] = getattr(item, "marker", "")
            builder.add(
                f"{open_list.element_id}/I{items}",
                "LIST_ITEM",
                item.text,
                parent=open_list.element_id,
                **values,
            )
        elif hasattr(item, "text"):
            letter, element_type = ("C", "CODE") if label == "code" else ("P", "PARAGRAPH")
            builder.add(
                f"{builder.prefix()}/{letter}{builder.count(letter)}",
                element_type,
                item.text,
                **values,
            )
        else:
            raise UnsupportedContentError(f"unsupported element: {label}")
    _check_every_page_has_text(builder.elements, pages, warnings)
    warnings += _missing_text(builder.elements, pages)
    return _extraction(entry, builder.elements, document.export_to_dict(), warnings)


def _located(item: Any, label: str, base: dict[str, Any]) -> dict[str, Any]:
    """Page, coordinates and provenance of a Docling item."""
    if not item.prov:
        raise UnsupportedContentError("an element has no page provenance")
    first = item.prov[0]
    provenance = {
        **base,
        "docling_ref": item.self_ref,
        "docling_label": label,
        "pages": sorted({p.page_no for p in item.prov}),
    }
    if item.content_layer != ContentLayer.BODY:
        provenance["content_layer"] = item.content_layer.value
    return {"page_no": first.page_no, "bbox": _box(first.bbox), "provenance": provenance}


def _share_of_page(bbox: dict[str, Any], page: PageInfo) -> float:
    area = abs(bbox["r"] - bbox["l"]) * abs(bbox["t"] - bbox["b"])
    return round(min(area / (page.width * page.height), 1.0), 4)


def _add_figure(
    builder: Builder,
    document: DoclingDocument,
    item: Any,
    values: dict[str, Any],
    pages: dict[int, PageInfo],
    warnings: list[ReviewWarning],
) -> None:
    """A picture or chart: keep the digital text inside it, and ask for review.

    What the graphic says (which amount belongs to which bar, its axes) is not represented.
    """
    figure = builder.add(f"{builder.prefix()}/F{builder.count('F')}", "FIGURE", "", **values)
    kept = 0
    for child, _ in document.iterate_items(
        root=item, traverse_pictures=True, included_content_layers=_LAYERS
    ):
        if child.self_ref == item.self_ref or not (
            child.label.value == "table" or getattr(child, "text", "")
        ):
            continue
        child_values = _located(child, child.label.value, {"source_format": "PDF"})
        child_values["provenance"] |= {
            "parser": values["provenance"]["parser"],
            "inside_graphic": item.self_ref,
        }
        kept += 1
        if child.label.value == "table":
            _add_pdf_table(builder, child, child_values, pages, warnings, figure.element_id)
        else:
            builder.add(
                f"{figure.element_id}/P{kept}",
                "PARAGRAPH",
                child.text,
                parent=figure.element_id,
                **child_values,
            )
    kind = "CHART" if item.label.value == "chart" else "PICTURE"
    detail = f"{kept} digital text item(s) kept; the graphic itself was not read"
    warnings.append(
        ReviewWarning(
            "GRAPHIC_CONTENT",
            kind,
            detail,
            figure.page_no,
            _share_of_page(figure.bbox, pages[figure.page_no]),
            figure.element_id,
        )
    )


def _add_pdf_table(
    builder: Builder,
    item: Any,
    values: dict[str, Any],
    pages: dict[int, PageInfo],
    warnings: list[ReviewWarning],
    parent: str | None = None,
) -> None:
    table_id = f"{builder.section_id or 'S0'}.D{builder.count('D')}"
    data = item.data
    values["provenance"]["table_id_origin"] = "derived"
    cells = sorted(data.table_cells, key=lambda c: (c.start_row_offset_idx, c.start_col_offset_idx))
    if not (data.num_rows and data.num_cols and any(c.text.strip() for c in cells)):
        # Not an empty financial table: a table whose content is unknown.
        unread = builder.add(
            f"{builder.prefix()}/{table_id}",
            "UNREAD_TABLE",
            "",
            parent=parent,
            table_id=table_id,
            **values,
        )
        detail = f"a table was detected with {data.num_rows}x{data.num_cols} cells and no content"
        warnings.append(
            ReviewWarning(
                "EMPTY_TABLE",
                "TABLE",
                detail,
                unread.page_no,
                _share_of_page(unread.bbox, pages[unread.page_no]),
                unread.element_id,
            )
        )
        return
    table = builder.add(
        f"{builder.prefix()}/{table_id}",
        "TABLE",
        "",
        parent=parent,
        table_id=table_id,
        n_rows=data.num_rows,
        n_cols=data.num_cols,
        **values,
    )
    grid = {(c.start_row_offset_idx, c.start_col_offset_idx): c.text for c in cells}
    for cell in cells:
        row, col = cell.start_row_offset_idx, cell.start_col_offset_idx
        builder.add(
            f"{table.element_id}/r{row}c{col}",
            "CELL",
            re.sub(r"\s+", " ", cell.text).strip(),
            parent=table.element_id,
            table_id=table_id,
            row_idx=row,
            col_idx=col,
            row_span=cell.row_span,
            col_span=cell.col_span,
            is_column_header=cell.column_header,
            is_row_header=cell.row_header,
            n_rows=data.num_rows,
            n_cols=data.num_cols,
            page_no=table.page_no,
            bbox=_box(cell.bbox) if cell.bbox else None,
            provenance={
                **values["provenance"],
                "column_header": grid.get((0, col)),
                "row_header": grid.get((row, 0)),
            },
        )


def _pages_of(element: Element) -> list[int]:
    return element.provenance.get("pages") or ([element.page_no] if element.page_no else [])


def _check_every_page_has_text(
    elements: list[Element], pages: dict[int, PageInfo], warnings: list[ReviewWarning]
) -> None:
    """A page from which no text was recovered blocks the document."""
    read = {p for e in elements if e.text.strip() for p in _pages_of(e)}
    if missing := sorted(set(pages) - read):
        warnings += [
            ReviewWarning("PAGE_WITHOUT_TEXT", "PAGE", "no digital content was recovered", p)
            for p in missing
        ]
        raise UnsupportedContentError(
            f"pages {missing} have no text layer or no recoverable content", warnings
        )


def _characters(text: str) -> Counter[str]:
    return Counter(c for c in unicodedata.normalize("NFKC", text) if c.isalnum())


def _missing_text(elements: list[Element], pages: dict[int, PageInfo]) -> list[ReviewWarning]:
    """Digital text of the PDF that is in none of its elements, whatever the reason.

    It compares letters and digits, not words, so that line breaks, hyphenation and the way
    cells are split do not matter. It finds losses, not reordering. Each page is compared with
    the elements on it, and then the whole document with each element counted once, because an
    element that spans two pages could hide a loss on one of them.
    """

    def text_of(element: Element) -> str:
        return f"{element.text} {element.provenance.get('marker', '')}"

    def warning(source: str, read: str, number: int | None) -> ReviewWarning | None:
        missing = _characters(source) - _characters(read)
        if not missing:
            return None
        joined = "".join(unicodedata.normalize("NFKC", read).split())
        words = [
            w
            for w in unicodedata.normalize("NFKC", source).split()
            if any(c.isalnum() for c in w) and w not in joined
        ]
        reason = (
            f"{sum(missing.values())} letters or digits of the digital text are in no element"
            f"{': ' + ', '.join(words[:5]) if words else ''}"
        )
        return ReviewWarning("UNEXTRACTED_TEXT", "TEXT", reason, number)

    found = [
        warning(page.text, " ".join(text_of(e) for e in elements if number in _pages_of(e)), number)
        for number, page in sorted(pages.items())
    ]
    if not any(found):
        everything = " ".join(page.text for page in pages.values())
        found = [warning(everything, " ".join(map(text_of, elements)), None)]
    return [w for w in found if w]
