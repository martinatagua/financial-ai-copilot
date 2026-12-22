"""Tiny SYNTHETIC PDFs written by hand: digital pages, scanned images and a vector chart.

They are only fixtures for the PDF path of the ingestion. They are not part of the benchmark and
no binary is versioned.
"""

import zlib

from PIL import Image, ImageDraw, ImageFont

PAGE_WIDTH, PAGE_HEIGHT = 612, 792
TABLE_ROWS = (
    ("Concepto", "2025", "2026"),
    ("Ventas netas", "1,100", "1,250"),
    ("Costo de ventas", "700", "790"),
    ("Utilidad bruta", "400", "460"),
)
# Figures that exist only as pixels of the scanned images: no text layer contains them.
SCANNED_LINES = ("Deuda total: S/ 987,654", "Ventas anuales: S/ 1,234,567", "Mora: 45 dias")
SCANNED_TABLE = (
    ("Concepto", "2025", "2026"),
    ("Activo total", "812,340", "905,120"),
    ("Pasivo total", "455,010", "498,700"),
    ("Patrimonio", "357,330", "406,420"),
)
CHART_AMOUNTS = ("120,500", "98,750", "143,200", "87,900")


def _text(x: float, y: float, value: str, size: int = 11, font: str = "F1") -> str:
    escaped = value.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    return f"BT /{font} {size} Tf {x} {y} Td ({escaped}) Tj ET\n"


def _first_page() -> str:
    out = _text(72, 720, "Informe sintetico de prueba", 18, "F2")
    out += _text(72, 680, "S1. Resultados", 14, "F2")
    out += _text(72, 655, "Documento ficticio de Financiera Andina Demo para probar la ingesta.")
    out += _text(72, 640, "Las cifras de la tabla son inventadas y se expresan en miles de soles.")
    top, height, edges = 610, 22, (72, 250, 350, 450)
    for i in range(len(TABLE_ROWS) + 1):
        out += f"{edges[0]} {top - i * height} m {edges[-1]} {top - i * height} l S\n"
    for x in edges:
        out += f"{x} {top} m {x} {top - len(TABLE_ROWS) * height} l S\n"
    for i, row in enumerate(TABLE_ROWS):
        for x, value in zip(edges, row, strict=False):
            out += _text(x + 6, top - i * height - 15, value, 11, "F2" if i == 0 else "F1")
    return out


def _second_page() -> str:
    out = _text(72, 720, "S2. Observaciones", 14, "F2")
    out += _text(72, 695, "La segunda pagina conserva su numero de pagina y sus coordenadas.")
    return out


# ------------------------------------------------------------------------------------ images


def image_on_page(x: float, y: float, width: float, height: float, name: str = "Scan") -> str:
    """Content stream operators that paint one of the images in that rectangle."""
    return f"q {width} 0 0 {height} {x} {y} cm /{name} Do Q\n"


def scanned_table_on_page(share: float, x: float = 72, y: float = 480) -> str:
    """The scanned table covering ``share`` of the page surface."""
    height = (share * PAGE_WIDTH * PAGE_HEIGHT / 2.4) ** 0.5
    return image_on_page(x, y, round(height * 2.4, 2), round(height, 2), "TableScan")


def _scan() -> Image.Image:
    """A "scan" of a page with financial figures."""
    image = Image.new("L", (900, 1100), 255)
    draw = ImageDraw.Draw(image)
    for i, line in enumerate(SCANNED_LINES):
        draw.text((60, 120 + 120 * i), line, fill=0, font=ImageFont.load_default(size=48))
    return image


def _table_scan() -> Image.Image:
    """A "scan" of a ruled financial table."""
    image = Image.new("L", (600, 250), 255)
    draw = ImageDraw.Draw(image)
    for i in range(len(SCANNED_TABLE) + 1):
        draw.line((10, 10 + 56 * i, 590, 10 + 56 * i), fill=0, width=3)
    for x in (10, 270, 430, 590):
        draw.line((x, 10, x, 10 + 56 * len(SCANNED_TABLE)), fill=0, width=3)
    for i, row in enumerate(SCANNED_TABLE):
        for x, value in zip((20, 280, 440), row, strict=True):
            draw.text((x, 22 + 56 * i), value, fill=0, font=ImageFont.load_default(size=28))
    return image


def _stream(dictionary: str, data: bytes) -> bytes:
    head = f"<< {dictionary} /Length {len(data)} >>\nstream\n"
    return head.encode("latin-1") + data + b"\nendstream"


def _image_object(image: Image.Image) -> bytes:
    width, height = image.size
    return _stream(
        f"/Type /XObject /Subtype /Image /Width {width} /Height {height} "
        "/ColorSpace /DeviceGray /BitsPerComponent 8 /Filter /FlateDecode",
        zlib.compress(image.tobytes()),
    )


# ------------------------------------------------------------------------------------ builder


def build_pdf(pages: tuple[str, ...] | None = None) -> bytes:
    """A valid PDF with the given content streams (by default, the two pages of the fixture).

    A stream may paint ``/Scan``, ``/TableScan`` or ``/ScanForm`` (the scan inside a form).
    """
    streams = (_first_page(), _second_page()) if pages is None else pages
    fonts = 3 + 2 * len(streams)
    painted = any(f"/{n} " in s for s in streams for n in ("Scan", "ScanForm", "TableScan"))
    scan, form, table = fonts + 2, fonts + 3, fonts + 4
    xobjects = ""
    if painted:
        xobjects = f"/XObject << /Scan {scan} 0 R /ScanForm {form} 0 R /TableScan {table} 0 R >> "
    bodies = ["<< /Type /Catalog /Pages 2 0 R >>"]
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(len(streams)))
    bodies.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(streams)} >>")
    for i, stream in enumerate(streams):
        bodies.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {PAGE_WIDTH} {PAGE_HEIGHT}] "
            f"/Resources << {xobjects}/Font << /F1 {fonts} 0 R /F2 {fonts + 1} 0 R >> >> "
            f"/Contents {4 + 2 * i} 0 R >>"
        )
        bodies.append(f"<< /Length {len(stream.encode('latin-1'))} >>\nstream\n{stream}endstream")
    for name in ("Helvetica", "Helvetica-Bold"):
        bodies.append(f"<< /Type /Font /Subtype /Type1 /BaseFont /{name} >>")
    objects = [body.encode("latin-1") for body in bodies]
    if painted:
        inside = image_on_page(0, 0, PAGE_WIDTH, PAGE_HEIGHT).encode("latin-1")
        objects.append(_image_object(_scan()))
        objects.append(
            _stream(
                f"/Type /XObject /Subtype /Form /BBox [0 0 {PAGE_WIDTH} {PAGE_HEIGHT}] "
                f"/Resources << /XObject << /Scan {scan} 0 R >> >>",
                inside,
            )
        )
        objects.append(_image_object(_table_scan()))

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode("latin-1") + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("latin-1")
    out += "".join(f"{offset:010d} 00000 n \n" for offset in offsets).encode("latin-1")
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
    ).encode("latin-1")
    return bytes(out)


# ------------------------------------------------------------------------------------ documents


def build_scanned_pdf() -> bytes:
    """A digital page, then a scanned page with one line of digital text on top."""
    overlay = "Este anexo se adjunta a la solicitud de credito presentada por la empresa."
    scanned = image_on_page(40, 60, 532, 640) + _text(72, 380, overlay)
    return build_pdf((_first_page(), scanned))


def build_small_image_pdf(image: str) -> bytes:
    """A digital page with a paragraph and one small image (``image`` paints it)."""
    page = _text(72, 720, "S1. Balance resumido", 14, "F2")
    page += _text(72, 690, "La tabla siguiente se adjunta como imagen de un documento firmado.")
    return build_pdf((page + image,))


def build_scanned_table_pdf(share: float) -> bytes:
    return build_small_image_pdf(scanned_table_on_page(share))


def build_chart_pdf() -> bytes:
    """A digital page with a bar chart drawn with vectors and labelled with four amounts."""
    page = _text(72, 730, "S1. Ventas por trimestre", 14, "F2")
    page += _text(72, 705, "El grafico resume las ventas trimestrales en miles de soles.")
    page += "0.8 w 100 380 m 100 660 l S 100 380 m 520 380 l S\n"
    for i, (amount, height) in enumerate(zip(CHART_AMOUNTS, (200, 160, 240, 140), strict=True)):
        x = 130 + 100 * i
        page += f"0.35 0.55 0.8 rg {x} 380 60 {height} re f 0 0 0 rg\n"
        page += _text(x + 10, 380 + height + 8, amount)
        page += _text(x + 18, 362, f"T{i + 1}")
    return build_pdf((page,))


def build_untitled_pdf() -> bytes:
    """Two pages that open straight with numbered sections: there is no document title."""
    first = _text(72, 720, "S1. Antecedentes", 14, "F2")
    first += _text(72, 690, "Texto digital de la primera seccion del documento sin titulo.")
    second = _text(72, 720, "S2. Conclusiones", 14, "F2")
    second += _text(72, 690, "Texto digital de la segunda seccion, en la segunda pagina.")
    return build_pdf((first, second))
