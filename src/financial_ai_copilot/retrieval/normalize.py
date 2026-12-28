"""Text normalisation for Spanish lexical search, applied identically to units and queries.

PostgreSQL's ``spanish`` configuration (measured on 17.x) does not serve this corpus alone:

* ``aprobacion`` and ``aprobación`` give different lexemes, so accents are folded (``ñ`` kept)
  and the ``-ción``/``-sión`` ending is restored, which is what the stemmer recognises;
* ``no`` and ``sin`` are stop words, so negations are kept as exact terms;
* ``90,000.00`` and ``2026-12-15`` are split into fragments, so amounts are written in one form
  and dates, identifiers, percentages, years and versions become exact terms.

Amounts follow the Peruvian form (``90,000.00``); the Spanish one is read when it cannot be
mistaken (``1,5``, ``1.234,56``, ``1.234.567``) and so are groups separated by spaces
(``90 000``). ``1,500`` and ``1.500`` stay ambiguous and are read as Peruvian. Each piece of a
text becomes one kind of term only: a day, a year, a version or a percentage is not an amount.

The original text of a unit is never changed: this is only what is searched.
"""

import re
import unicodedata
from datetime import date

_FOLD = str.maketrans("áàâäéèêëíìîïóòôöúùûü", "aaaaeeeeiiiioooouuuu")
_ION = re.compile(r"(?<=[cs])ion\b")
_SOLES = re.compile(r"(?<![a-z])s/\.?|\bsoles\b")
_DOLLARS = re.compile(r"\bus\$|\bdolares\b")

_SPACE_GROUPS = re.compile(r"(?<![\d.,/-])\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?![\d/])")
_DOT_GROUPS = re.compile(
    r"(?<![\d.,])(?:\d{1,3}(?:\.\d{3})+,\d{1,2}|\d{1,3}(?:\.\d{3}){2,})(?![.,]?\d)"
)
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_DECIMAL_COMMA = re.compile(r"(?<![\d.,])(\d+),(\d{1,2})(?![.,]?\d)")
_CENTS = re.compile(r"(?<=\d)\.00(?!\d)")

_IDENTIFIER = re.compile(
    r"\b(?:syn(?:-[a-z0-9]+)+|[a-z]{2,}(?:-[a-z0-9]+)*-\d+(?:-\d+)*)(?![a-z0-9-])"
)
_MONTHS = [
    "enero",
    "febrero",
    "marzo",
    "abril",
    "mayo",
    "junio",
    "julio",
    "agosto",
    "septiembre",
    "octubre",
    "noviembre",
    "diciembre",
]
_MONTH = "|".join([*_MONTHS, "setiembre"])
_DAY_OF = r"(?<![\d.,])\b(\d{1,2})(?:[^\S\n]*\.?º)?(?:[^\S\n]+de)?[^\S\n]+"
_ISO_DATE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_DAY_FIRST_DATE = re.compile(r"\b(\d{1,2})([/.-])(\d{1,2})\2(\d{4})\b")
_LONG_DATE = re.compile(rf"{_DAY_OF}({_MONTH})\s+(?:de\s+|del\s+)?(\d{{4}})\b")
_MONTH_YEAR = re.compile(rf"\b({_MONTH})\s+(?:de\s+|del\s+)?(\d{{4}})\b")
_ISO_MONTH = re.compile(r"\b(\d{4})-(\d{2})(?![-\d])")
_DAY_MONTH = re.compile(rf"{_DAY_OF}(?:{_MONTH})\b")

_YEAR = re.compile(r"(?<![\w.,/-])(?:19|20)\d{2}(?![\w/-]|[.,]\d)")
# A four digit number next to any of these is an amount or a quantity, not a year.
_BEFORE_AMOUNT = re.compile(r"(?:\bpen|\busd)\s*$")
_AFTER_AMOUNT = re.compile(r"\s*(?:pen\b|usd\b|miles\b|millones\b|dias\b|meses\b|%|\|\s*unidad)")

# The second form is how a table of the serializer writes a value and its unit.
_PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s*(?:%|por\s+ciento|\|\s*unidad:\s*%)")
_VERSION = re.compile(
    r"\b(?:version(?:es)?|v\.?|politica(?:\s+interna)?|reglas(?:\s+internas)?)\s*"
    r"(\d+\.\d+(?:\s*(?:,|y|e|o)\s+\d+\.\d+)*)(?!\d|\s*%)"
)
_NUMBER = re.compile(r"(?<![\w.-])\d+(?:\.\d+)?(?![\w-]|\.\d)")
# Function words that PostgreSQL drops only when accented, plus question words it keeps.
_STOP = re.compile(
    r"\b(?:mas|tambien|si|estan|sera|seria|habra|habia|tenia|tendra|fueramos|segun|cuales|"
    r"cuant[oa]s?)\b"
)
_NEGATORS = frozenset({"no", "sin", "nunca", "ni", "ningun", "ninguna", "tampoco"})
_NEGATION = re.compile(rf"\b(?:{'|'.join(sorted(_NEGATORS))})\b(?=((?:\s+[a-zñ]+){{1,5}}))")
# Words between a negation and what it negates.
_SKIP = _NEGATORS | frozenset(
    {"esta", "estan", "estaba", "es", "son", "ha", "han", "se", "fue", "fueron", "ser", "sido"}
    | {"estado", "le", "les", "lo", "la", "los", "las", "un", "una", "el", "de", "del", "que"}
)
# "no aprobada" and "no aprobado" negate the same participle.
_PARTICIPLE = re.compile(r"([ai])d[oa]s?$")


def _letters(text: str) -> str:
    """Lowercase, without accents (``ñ`` kept) and with one name per currency."""
    text = unicodedata.normalize("NFC", text).lower().translate(_FOLD)
    return _DOLLARS.sub(" usd ", _SOLES.sub(" pen ", text))


def _numbers(text: str) -> str:
    """Amounts without thousands separators, with a decimal point and without ``.00``."""
    text = _SPACE_GROUPS.sub(lambda m: re.sub(r"\s", "", m[0]), text)
    text = _DOT_GROUPS.sub(lambda m: m[0].replace(".", "").replace(",", "."), text)
    text = _THOUSANDS.sub("", text)
    return _CENTS.sub("", _DECIMAL_COMMA.sub(r"\1.\2", text))


def fold(text: str) -> str:
    return _numbers(_letters(text))


def search_text(text: str) -> str:
    """What is given to ``to_tsvector('spanish', ...)``."""
    return _ION.sub("ión", _STOP.sub(" ", fold(text)))


def _canonical(number: str) -> str:
    """``212.0`` and ``212`` are one amount; ``2.0`` stays as written, it may be a version."""
    whole, dot, fraction = number.partition(".")
    if not dot:
        return number
    if trimmed := fraction.rstrip("0"):
        return f"{whole}.{trimmed}"
    return number if len(whole) == 1 and fraction == "0" else whole


def _month(name: str) -> int:
    return 9 if name == "setiembre" else _MONTHS.index(name) + 1


def _is_date(year: str, month: str | int, day: str) -> bool:
    try:
        date(int(year), int(month), int(day))
    except ValueError:
        return False
    return True


def exact_terms(text: str) -> list[str]:
    """Sorted exact tokens of a text: what stemming or stop words would lose.

    Each kind is read in turn and removed, so that the next one does not read it again."""
    value = _letters(text)
    terms: set[str] = set()
    terms.update("id:" + m[0] for m in _IDENTIFIER.finditer(value))
    rest = _IDENTIFIER.sub(" ", value)

    dates = [(m[1], m[2], m[3]) for m in _ISO_DATE.finditer(rest)]
    dates += [(m[4], m[3], m[1]) for m in _DAY_FIRST_DATE.finditer(rest)]
    dates += [(m[3], _month(m[2]), m[1]) for m in _LONG_DATE.finditer(rest)]
    for year, month, day in dates:
        if not _is_date(year, month, day):
            continue
        terms.add(f"date:{int(year):04d}-{int(month):02d}-{int(day):02d}")
        terms.add(f"month:{int(year):04d}-{int(month):02d}")
    for pattern in (_ISO_DATE, _DAY_FIRST_DATE, _LONG_DATE):
        rest = pattern.sub(" ", rest)
    terms.update(f"month:{m[2]}-{_month(m[1]):02d}" for m in _MONTH_YEAR.finditer(rest))
    rest = _MONTH_YEAR.sub(" ", rest)
    terms.update(f"month:{m[1]}-{m[2]}" for m in _ISO_MONTH.finditer(rest))
    rest = _DAY_MONTH.sub(" ", _ISO_MONTH.sub(" ", rest))

    def year_or_amount(match: re.Match[str]) -> str:
        before, after = match.string[: match.start()], match.string[match.end() :]
        if _BEFORE_AMOUNT.search(before) or _AFTER_AMOUNT.match(after):
            return match[0]
        terms.add("year:" + match[0])
        return " "

    rest = _numbers(_YEAR.sub(year_or_amount, rest))
    terms.update("pct:" + _canonical(m[1]) for m in _PERCENT.finditer(rest))
    rest = _PERCENT.sub(" ", rest)
    for m in _VERSION.finditer(rest):
        terms.update("version:" + number for number in re.findall(r"\d+\.\d+", m[1]))
    rest = _VERSION.sub(" ", rest)
    terms.update("num:" + _canonical(m[0]) for m in _NUMBER.finditer(rest))

    for m in _NEGATION.finditer(fold(text)):
        word = next((w for w in m[1].split() if w not in _SKIP), None)
        if word:
            terms.add("neg:" + _PARTICIPLE.sub(r"\1do", word))
    return sorted(terms)
