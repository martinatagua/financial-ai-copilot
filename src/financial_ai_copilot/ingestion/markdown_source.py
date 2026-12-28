"""Deterministic map of a Markdown source: metadata, annotations, blocks and their lines.

Docling converts the document and decides its structure. It gives no line numbers for Markdown,
and when a file contains HTML comments it rewrites the whole document through its HTML backend,
which replaces dashes, curly quotes and ellipses. So Docling receives ``parser_view``: the original
text with the front matter and the comments blanked, keeping every line number. This module reads
the same view to give each element its lines and its literal text.

Only a closed subset of Markdown is supported (ATX headings, paragraphs, pipe tables, lists,
block quotes and fenced code). Anything else is rejected instead of being guessed.
"""

import re
from dataclasses import dataclass
from html.entities import html5

import marko

ANNOTATION_FIELDS = ("id", "rows", "columns", "unit")  # nothing else is read from a comment

_FRONT_MATTER = re.compile(r"\A---[ \t]*\n(.*?)^---[ \t]*(?:\n|\Z)", re.DOTALL | re.MULTILINE)
# Code is matched first, so that a comment written inside code stays as text.
_CODE_OR_COMMENT = re.compile(
    r"(?P<code>^```.*?^```[^\n]*$|`[^`\n]*`)|(?P<comment><!--.*?-->)", re.DOTALL | re.MULTILINE
)
_METADATA_LINE = re.compile(r"(?:[A-Za-z_][A-Za-z0-9_-]*:(?:[ \t].*)?|#.*|[ \t]*)\Z")
_ANNOTATION = re.compile(r'<!--\s*table((?:\s+[a-z_]+="[^"<>]*")+)\s*-->')
_ATTRIBUTE = re.compile(r'([a-z_]+)="([^"]*)"')
_HEADING = re.compile(r"^(#{1,6})[ \t]+(.*?)(?:[ \t]+#+)?[ \t]*$")
_LIST_ITEM = re.compile(r"^([ \t]*)(?:[-*+]|\d{1,9}[.)])[ \t]+(.*)$")
_QUOTE = re.compile(r"^[ \t]{0,3}>[ \t]?")
_BREAK = re.compile(r"^[ \t]{0,3}([-*_])(?:[ \t]*\1){2,}[ \t]*$")
_DELIMITER = re.compile(r"^[ \t]*\|?[ \t]*:?-+:?[ \t]*(?:\|[ \t]*:?-+:?[ \t]*)*\|?[ \t]*$")
_HTML = re.compile(r"^[ \t]{0,3}<[A-Za-z/!?]")
_CHAR_REFERENCE = re.compile(r"&(?:#[0-9]{1,7}|#[xX][0-9a-fA-F]{1,6}|[A-Za-z][A-Za-z0-9]*);")


class MarkdownSourceError(RuntimeError):
    """The source uses something the ingestion cannot represent faithfully."""


@dataclass(frozen=True)
class TableAnnotation:
    table_id: str
    rows: tuple[str, ...]
    columns: tuple[str, ...]  # of the columns after the first one, which labels the rows
    unit: str | None


@dataclass(frozen=True)
class Block:
    kind: str  # heading | paragraph | list_item | code | table
    text: str
    line_start: int
    line_end: int
    level: int = 0  # heading level
    rows: tuple[tuple[str, ...], ...] = ()  # table: header row first
    row_lines: tuple[int, ...] = ()
    annotation: TableAnnotation | None = None


@dataclass(frozen=True)
class MarkdownSource:
    header: dict[str, str | None]  # front matter, never applied
    blocks: tuple[Block, ...]
    parser_view: str
    comments: int  # HTML comments left out of the content
    links: tuple[str, ...] = ()  # link targets that the literal text does not contain


def read_header(text: str) -> dict[str, str | None]:
    match = _FRONT_MATTER.match(text.replace("\r\n", "\n").removeprefix("\ufeff"))
    header: dict[str, str | None] = {}
    for line in match[1].splitlines() if match else ():
        # A leading block that is not metadata would otherwise vanish from the content.
        if not _METADATA_LINE.match(line):
            raise MarkdownSourceError("the front matter has a line that is not 'key: value'")
        key, separator, raw = line.partition(":")
        if separator:
            value = raw.strip().strip('"')
            header[key.strip()] = None if value in ("", "null") else value
    return header


def _blank(text: str) -> str:
    return "\n" * text.count("\n")


def plain_text(markdown: str) -> str:
    """The literal text of an inline fragment: markup removed, characters untouched."""

    def walk(node: object) -> str:
        name = type(node).__name__
        if name in ("Image", "InlineHTML"):
            raise MarkdownSourceError(f"unsupported inline element: {name}")
        if name == "LineBreak":
            return " "
        children = getattr(node, "children", "")
        if isinstance(children, str):
            if name != "RawText":
                return children
            return _CHAR_REFERENCE.sub(
                lambda m: html5.get(m[0][1:], m[0]) if m[0][1] != "#" else _numeric(m[0]), children
            )
        return "".join(walk(child) for child in children)

    # The "x " prefix keeps a fragment that starts like a list or a heading as a paragraph.
    text = walk(marko.Markdown().parse("x " + markdown))
    return re.sub(r"[ \t\r\n]+", " ", text[1:]).strip()


def link_targets(markdown: str) -> tuple[str, ...]:
    """Targets of the links whose address is lost when only their text is kept."""

    def shown(node: object) -> str:
        children = getattr(node, "children", "")
        return children if isinstance(children, str) else "".join(map(shown, children))

    def walk(node: object) -> list[str]:
        children = getattr(node, "children", "")
        found = [] if isinstance(children, str) else [t for c in children for t in walk(c)]
        if type(node).__name__ == "Link" and node.dest != shown(node):
            found.append(node.dest)
        return found

    return tuple(dict.fromkeys(walk(marko.Markdown().parse(markdown))))


def _numeric(reference: str) -> str:
    code = int(reference[3:-1], 16) if reference[2] in "xX" else int(reference[2:-1])
    return chr(code) if 0 < code <= 0x10FFFF and not 0xD800 <= code <= 0xDFFF else "\ufffd"


def _cells(line: str) -> tuple[str, ...]:
    parts = re.split(r"(?<!\\)\|", line.strip())
    if parts and not parts[0].strip():
        parts = parts[1:]
    if parts and not parts[-1].strip():
        parts = parts[:-1]
    return tuple(plain_text(part.strip()) if part.strip() else "" for part in parts)


def _annotation(comment: str) -> TableAnnotation:
    match = _ANNOTATION.fullmatch(comment)
    if match is None:
        raise MarkdownSourceError("malformed table annotation")
    pairs = _ATTRIBUTE.findall(match[1])
    names = [name for name, _ in pairs]
    if unknown := sorted(set(names) - set(ANNOTATION_FIELDS)):
        raise MarkdownSourceError(f"table annotation with fields that are not allowed: {unknown}")
    if len(set(names)) != len(names) or not {"id", "rows", "columns"} <= set(names):
        raise MarkdownSourceError("a table annotation needs id, rows and columns, each once")
    values = dict(pairs)
    rows = tuple(values["rows"].split(","))
    columns = tuple(values["columns"].split(","))
    for name, ids in (("rows", rows), ("columns", columns)):
        if len(set(ids)) != len(ids) or not all(ids):
            raise MarkdownSourceError(f"table {values['id']}: empty or repeated {name}")
    return TableAnnotation(values["id"], rows, columns, values.get("unit"))


def parse_markdown(data: bytes) -> MarkdownSource:
    text = data.decode("utf-8").removeprefix("\ufeff").replace("\r\n", "\n")
    header = read_header(text)
    if match := _FRONT_MATTER.match(text):
        text = _blank(match[0]) + text[match.end() :]

    annotations: list[tuple[int, TableAnnotation]] = []  # (line after the comment, annotation)
    comments = 0

    def remove(found: re.Match[str]) -> str:
        nonlocal comments
        if found["code"] is not None:
            return found[0]
        comments += 1
        if re.match(r"<!--\s*table\b", found[0]):
            end_line = text.count("\n", 0, found.end()) + 1
            annotations.append((end_line, _annotation(found[0])))
        return _blank(found[0])

    view = _CODE_OR_COMMENT.sub(remove, text)
    outside_code = _CODE_OR_COMMENT.sub(lambda m: "" if m["code"] is not None else m[0], view)
    if "<!--" in outside_code:
        raise MarkdownSourceError("unterminated HTML comment")
    blocks = _attach(_blocks(view.split("\n")), annotations)
    return MarkdownSource(header, blocks, view, comments, link_targets(view))


def _starts_block(lines: list[str], i: int) -> bool:
    line = lines[i]
    return bool(
        _HEADING.match(line)
        or _LIST_ITEM.match(line)
        or _QUOTE.match(line)
        or _BREAK.match(line)
        or line.startswith("```")
        or _is_table(lines, i)
    )


def _is_table(lines: list[str], i: int) -> bool:
    return (
        lines[i].lstrip().startswith("|")
        and i + 1 < len(lines)
        and bool(_DELIMITER.match(lines[i + 1]))
    )


def _blocks(lines: list[str]) -> list[Block]:
    blocks: list[Block] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        number = i + 1
        if not line.strip() or _BREAK.match(line):
            i += 1
        elif _HTML.match(line):
            raise MarkdownSourceError(f"line {number}: raw HTML is not supported")
        elif line.startswith("```"):
            end = i + 1
            while end < len(lines) and not lines[end].startswith("```"):
                end += 1
            if end == len(lines):
                raise MarkdownSourceError(f"line {number}: unterminated code block")
            blocks.append(Block("code", "\n".join(lines[i + 1 : end]), number, end + 1))
            i = end + 1
        elif heading := _HEADING.match(line):
            blocks.append(
                Block("heading", plain_text(heading[2]), number, number, level=len(heading[1]))
            )
            i += 1
        elif _is_table(lines, i):
            end = i + 2
            while end < len(lines) and lines[end].lstrip().startswith("|"):
                end += 1
            positions = [i, *range(i + 2, end)]
            rows = tuple(_cells(lines[p]) for p in positions)
            blocks.append(
                Block(
                    "table",
                    "",
                    number,
                    end,
                    rows=rows,
                    row_lines=tuple(p + 1 for p in positions),
                )
            )
            i = end
        else:
            item = _LIST_ITEM.match(line)
            quote = _QUOTE.match(line)
            parts = [item[2] if item else _QUOTE.sub("", line).strip()]
            end = i + 1
            while end < len(lines) and lines[end].strip():
                next_line = lines[end]
                if quote and _QUOTE.match(next_line):
                    parts.append(_QUOTE.sub("", next_line).strip())
                elif _starts_block(lines, end):
                    break
                else:
                    parts.append(next_line.strip())
                end += 1
            kind = "list_item" if item else "paragraph"
            blocks.append(Block(kind, plain_text("\n".join(parts)), number, end))
            i = end
    return blocks


def _attach(blocks: list[Block], annotations: list[tuple[int, TableAnnotation]]) -> tuple:
    """Each annotation belongs to the table that follows it, with nothing but blank lines."""
    seen: set[str] = set()
    for after, annotation in annotations:
        index = next((i for i, b in enumerate(blocks) if b.line_start >= after), None)
        if index is None or blocks[index].kind != "table" or blocks[index].annotation:
            raise MarkdownSourceError(f"table {annotation.table_id}: no table follows it")
        if annotation.table_id in seen:
            raise MarkdownSourceError(f"table {annotation.table_id} is annotated twice")
        seen.add(annotation.table_id)
        table = blocks[index]
        if len(annotation.rows) != len(table.rows) - 1:
            raise MarkdownSourceError(f"table {annotation.table_id}: the row ids do not match")
        if len(annotation.columns) != len(table.rows[0]) - 1:
            raise MarkdownSourceError(f"table {annotation.table_id}: the column ids do not match")
        blocks[index] = Block(**{**table.__dict__, "annotation": annotation})
    for block in blocks:
        if block.kind == "table" and any(len(r) > len(block.rows[0]) for r in block.rows):
            raise MarkdownSourceError(
                f"line {block.line_start}: a row has more cells than the header and would be lost"
            )
    return tuple(blocks)
