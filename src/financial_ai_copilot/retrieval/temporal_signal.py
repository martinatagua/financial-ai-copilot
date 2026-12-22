"""What a query asks about time, read from its own words and from nothing else.

The signal never chooses a date: the temporal context belongs to the server. Each date of a query is
classified by itself, first by the words attached to it, then by its clause, last by its sentence:

* POLICY_DATE: of a policy or a version ("la política de julio", "vigente en julio", the date an
  application was received);
* DATA_DATE: of financial data, operations or business facts ("flujo de caja de julio",
  "constituida en", "opera desde");
* UNKNOWN: it cannot be told ("la visita de julio", "los datos de julio", "en 2025").

The applied context has to cover every POLICY_DATE and UNKNOWN date. In CURRENT an unanswerable
question gets no policy; an AS_OF date that does not cover them is a MISMATCH and gets none either.
Only the consumer can say that the UNKNOWN dates describe data: it never changes a POLICY_DATE.

A relative expression ("hace seis meses") is the calendar period of its unit counted back from the
server's ``anchor_date``; an AS_OF date covers it when it falls inside that period.

These are rules over Spanish words, not understanding. ``NOT_DETECTED`` means that no reference was
found, never that the question is proven to be about today: a question in the past tense without a
date or a version can escape.
"""

import re
import unicodedata
from collections.abc import Collection
from dataclasses import dataclass
from datetime import date, timedelta
from enum import StrEnum

from financial_ai_copilot.retrieval.temporal import TemporalContext, TemporalMode


class TemporalResolution(StrEnum):
    NOT_DETECTED = "NOT_DETECTED"  # no other time of the policy was identified: no guarantee
    RESOLVED = "RESOLVED"  # what it names is covered by the applied date
    MISMATCH = "MISMATCH"  # an explicit AS_OF date that does not cover what the query names
    ALL_VERSIONS = "ALL_VERSIONS"  # every version was searched and labelled; none was chosen
    DATA_DATES_CONFIRMED = "DATA_DATES_CONFIRMED"  # the consumer said the dates describe data
    AMBIGUOUS = "AMBIGUOUS"  # CURRENT, and a date that may or may not be about the policy
    TEMPORAL_CONTEXT_REQUIRED = "TEMPORAL_CONTEXT_REQUIRED"  # CURRENT cannot answer it


# Until the consumer resolves them, no policy is evidence.
_UNANSWERABLE = (
    TemporalResolution.AMBIGUOUS,
    TemporalResolution.TEMPORAL_CONTEXT_REQUIRED,
    TemporalResolution.MISMATCH,
)


@dataclass(frozen=True)
class TemporalSignal:
    """``mentioned_dates`` are written ``2026-07-01``, ``2026-07``, ``--07`` (a month without a
    year), ``2026`` or as the relative words used; ``relative_periods`` gives the days that each
    of the latter stands for (empty ends when there is no lower limit or no period at all)."""

    status: TemporalResolution
    applied: TemporalContext
    mentioned_dates: tuple[str, ...] = ()
    policy_dates: tuple[str, ...] = ()  # POLICY_DATE
    data_dates: tuple[str, ...] = ()  # DATA_DATE, including those the consumer confirmed
    unclear_dates: tuple[str, ...] = ()  # UNKNOWN and not confirmed
    confirmed_dates: tuple[str, ...] = ()  # UNKNOWN ones that the consumer said describe data
    relative_periods: tuple[tuple[str, str, str], ...] = ()  # label, first day, last day
    mentioned_versions: tuple[str, ...] = ()
    cues: tuple[str, ...] = ()  # expressions that ask for another time by themselves
    historical_reference: bool = False  # another time of the policy was plainly asked about
    dates_describe_data: bool = False  # what the consumer confirmed for this search

    @property
    def context_required(self) -> bool:
        return self.status in _UNANSWERABLE

    def record(self) -> dict[str, object]:
        """What is kept of a search. The dates, versions and expressions are words of the query:
        only how many there were is recorded."""
        found = (
            "mentioned_dates",
            "policy_dates",
            "data_dates",
            "unclear_dates",
            "confirmed_dates",
            "relative_periods",
            "mentioned_versions",
            "cues",
        )
        return {
            "status": self.status.value,
            "historical_reference": self.historical_reference,
            "context_required": self.context_required,
            "counts": {name: len(getattr(self, name)) for name in found},
            "dates_describe_data": self.dates_describe_data,
            "applied": self.applied.record(),
        }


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

# Words that count; None: an unstated number ("hace varios meses").
_NUMBERS: dict[str, int | None] = {
    "un par de": 2,
    **dict.fromkeys(("un", "una"), 1),
    "dos": 2,
    "tres": 3,
    "cuatro": 4,
    "cinco": 5,
    "seis": 6,
    "siete": 7,
    "ocho": 8,
    "nueve": 9,
    "diez": 10,
    "once": 11,
    "doce": 12,
    "quince": 15,
    "veinte": 20,
    "treinta": 30,
    **dict.fromkeys(("unos", "unas", "varios", "varias", "pocos", "algunos")),
}
_COUNT = rf"(?:\d+|{'|'.join(_NUMBERS)})"
_PERIOD = r"(?:dias?|semanas?|meses|mes|trimestres?|semestres?|años?)"
# Read before durations are removed: "hace 6 meses" is a moment, "6 meses" is not.
_RELATIVE = re.compile(
    r"\b(?P<last>año|mes|semana|trimestre|semestre) (?:pasad[oa]|anterior)\b"
    rf"|\bhace (?P<n1>{_COUNT}) (?P<u1>{_PERIOD})\b"
    rf"|\b(?P<n2>{_COUNT}) (?P<u2>{_PERIOD}) atras\b"
    r"|\bhace (?:un )?tiempo\b"
)
_UNITS = {
    "dia": "day", "semana": "week", "mes": "month", "trimestre": "quarter", "semestre": "half",
    "año": "year",
}  # fmt: skip
_MONTHS_IN = {"month": 1, "quarter": 3, "half": 6, "year": 12}

# Removed before reading dates, so that their digits are not read as years.
_NOT_DATES = re.compile(
    r"\b[a-z]{2,}(?:-[a-z0-9]+)+\b"  # identifiers
    r"|(?:s/\.?|us\$|\bpen\b|\busd\b)\s*\d[\d.,]*"  # amounts
    r"|\b\d[\d.,]*\s*(?:(?:pen|usd|soles|dolares|miles|millones|dias|meses)\b|%)"
)

# (pattern, how its groups give year, month and day), tried in this order.
_DATES: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(pattern), order)
    for pattern, order in (
        (r"\b(\d{4})-(\d{2})-(\d{2})\b", "ymd"),
        (r"\b(\d{1,2})[/.-](\d{1,2})[/.-](\d{4}|\d{2})\b", "dmy"),
        (
            rf"\b(\d{{1,2}}|primero)(?:\s*\.?º)?(?:\s+de)?\s+({_MONTH})"
            r"(?:\s+(?:de\s+|del\s+)?(\d{4}))?\b",
            "dmy",
        ),
        (rf"\b({_MONTH})\s+(?:de\s+|del\s+)?(\d{{4}})\b", "my"),
        (r"\b(0?[1-9]|1[0-2])/(\d{4})\b", "my"),
        (r"\b(\d{4})-(0[1-9]|1[0-2])(?![-\d])", "ym"),
        (rf"\b({_MONTH})\b", "m"),
        (r"(?<![\w.,/-])((?:19|20)\d{2})(?![\w/-]|[.,]\d)", "y"),
    )
)

_RULE_ANCHOR = (
    r"politicas?|reglas?|reglamento|normas?|normativa|lineamientos?|vigentes?|vigencia|en vigor|"
    r"regia|regian|rige|rigen|exig\w+|requisitos?|parametros?|umbral(?:es)?|limites?|plazo maximo|"
    r"antiguedad (?:maxima|minima)|garante|excepcion(?:es)?|valid[oa]s?|validez|aplica\w*|"
    r"situacion(?! (?:financiera|economica))|version(?:es)?"
)
_DATA_ANCHOR = (
    r"(?:datos|cifras|informacion) (?:financier[oa]s?|contables?|economic[oa]s?)|"
    r"flujos? de caja|costos? de ventas?|flujos?|caja|ventas?|vendi\w+|vende\w*|ingresos?|costos?|"
    r"gastos?|utilidad(?:es)?|margen|activos?|pasivos?|patrimonio|balance|estados? financieros?|"
    r"estado de resultados|saldos?|deudas?|obligacion(?:es)?|cuotas?|pagos?|vence\w*|vencimiento|"
    r"cronograma|inventario|cierre|corte|ejercicio|periodo|informe|realizad[oa]s?|efectuad[oa]s?|"
    r"emitid[oa]s?|firmad[oa]s?|registrad[oa]s?|opera\w*|funciona\w*|constituid[oa]s?|"
    r"fundad[oa]s?|inici\w+|situacion (?:financiera|economica)"
)
# What the policy regulates and a file also holds: it never lets a date pass as mere data.
_TOPIC_ANCHOR = r"plazos?|antiguedad|historial|visita(?: de campo)?"
# "Los datos de julio" says nothing about which data.
_GENERIC_ANCHOR = r"datos|cifras|informacion"
_ANCHORS = (
    rf"(?:(?P<rule>{_RULE_ANCHOR})|(?P<data>{_DATA_ANCHOR})|(?P<topic>{_TOPIC_ANCHOR})|"
    rf"(?P<generic>{_GENERIC_ANCHOR}))"
)
_ANCHOR = re.compile(rf"\b{_ANCHORS}\b")
_RULE = re.compile(rf"\b(?:{_RULE_ANCHOR})\b")
# The words attached to a date: an anchor and only linking words between them.
_ATTACHED = re.compile(
    rf"\b{_ANCHORS}(?P<link>(?:\s+(?:el|la|los|las|de|del|en|al|a|desde|hasta|antes|durante|para|"
    r"a partir de|fecha|mes|dia|año|internas?|de credito|crediticia))*)\s*$"
)
# "La regla de deuda en julio": the data noun names what a rule is about, not a file's data.
_RULE_NOUN = r"(?:politicas?|reglas?|requisitos?|limites?|umbral(?:es)?|parametros?|normas?)"
_ARTICLE = r"(?: (?:el|la|los|las|un|una|su))?"
_RULE_OF = re.compile(rf"\b{_RULE_NOUN} (?:de|del){_ARTICLE}\s*$")
_RULE_ABOUT = re.compile(
    rf"\b{_RULE_NOUN}(?: \w+){{0,2}} (?:sobre|para|respecto a|respecto de){_ARTICLE}\s*$"
)
# A date right after one of these states a fact, unless a policy is what was issued or starts.
_FACT_WORD = (
    r"(?:realizad[oa]s?|efectuad[oa]s?|emitid[oa]s?|firmad[oa]s?|registrad[oa]s?|"
    r"constituid[oa]s?|fundad[oa]s?|opera|operan|funciona|funcionan|inicia|inician|comienza|"
    r"empieza|corte|cierre)"
)
_LINK = r"(?: (?:el|en|al|de|a|desde|a partir de))*\s*$"
_FACT_BEFORE = re.compile(rf"\b{_FACT_WORD}{_LINK}")
_POLICY_FACT = re.compile(
    r"\b(?:politicas?|reglas?|reglamento|normas?|normativa|version)"
    rf"(?: [\w.-]+){{0,2}} {_FACT_WORD}{_LINK}"
)
_SENTENCE_END = re.compile(r"[?!;]|\.(?!\d)")
_CLAUSE_END = re.compile(r"[?!;:()¿¡]|[.,](?!\d)")

# The date an application was received decides which policy applies to it (transition rule).
_RECEIVED = re.compile(
    r"\b(?:recibid|presentad|registrad|ingresad)[oa]s?\s+"
    r"(?:en|el|antes del?|a|durante|desde|hasta)\s+(?:el\s+)?$"
)
# What was received: the closest of these nouns before the participle.
_SUBJECT = re.compile(
    rf"\b(?:(?P<applied>solicitud(?:es)?|politicas?|reglas?|version)|{_DATA_ANCHOR})\b"
)

# Another version, whatever its dates: CURRENT never covers it.
_OTHER_VERSION = re.compile(
    r"\b(?:version|politica|reglas?|normas?|reglamento)"
    r"(?: internas?| de credito| crediticia| de evaluacion crediticia)?"
    r" (?:anterior(?:es)?|previas?|antiguas?|pasadas?|viejas?|derogadas?|reemplazadas?|"
    r"sustituidas?|historicas?)\b"
    r"|\b(?:anterior(?:es)?|previas?|antiguas?|viejas?|primera) (?:version|politica)\b"
    r"|\bantes del cambio\b"
)
# The past of a rule. A date that the applied context covers answers it.
_PAST_VALIDITY = re.compile(
    r"\b(?:regia|regian|(?:estaba|estaban) (?:vigentes?|en vigor)|"
    r"(?:era|eran) (?:valid[oa]s?|vigentes?)|(?:se )?aplicaban?|exigian?|pedian?|establecian?|"
    r"vigentes? (?:entonces|en ese momento|en aquel momento|en esa fecha|en aquella epoca)|"
    r"de entonces|en aquel entonces|decian? (?:la |las )?(?:politica|reglas?|norma))\b"
)
# A version by its word, by "v", or next to the policy or its identifier.
_VERSION = re.compile(
    r"(?:\bversion(?:es)?\s+|\bv\.?\s?(?=\d))"
    r"(\d{1,2}(?:\.\d+)?(?:\s*(?:,|y|e|o)\s+\d+\.\d+)*)(?![\d/%-])"
    r"|\b(?:politica(?: interna)?(?: de credito| crediticia| de evaluacion crediticia)?|"
    r"reglas(?: internas)?|syn-pol(?:-[a-z0-9]+)+)(?:\s*[/,(]\s*|\s+)(\d+\.\d+)(?!\d|\s*%)"
)
# A version of a document of a file is not a version of the policy.
_OTHER_DOCUMENT = re.compile(r"\bsyn-(?!pol)[a-z0-9-]+[\s,/(]*$")


@dataclass(frozen=True)
class _Mention:
    start: int
    end: int
    label: str
    year: int | None = None
    month: int | None = None
    day: int | None = None
    relative: tuple[str | None, int | None] | None = None  # unit, how many of them ago

    def period(self, anchor: date) -> tuple[date, date] | None:
        """The days a relative expression stands for: the calendar day, week, month, quarter,
        half or year that lies that many units before the anchor. Without a number, any day
        before the current one of that unit. None: no date can be told."""
        assert self.relative is not None
        unit, count = self.relative
        try:
            if unit == "day":
                first = last = anchor - timedelta(days=count or 0)
                if count is None:
                    first, last = date.min, anchor - timedelta(days=1)
            elif unit == "week":
                monday = anchor - timedelta(days=anchor.weekday() + 7 * (count or 0))
                first, last = monday, monday + timedelta(days=6)
                if count is None:
                    first, last = date.min, monday - timedelta(days=1)
            elif unit is None:
                first, last = date.min, anchor - timedelta(days=1)
            else:
                size = _MONTHS_IN[unit]
                index = (anchor.year * 12 + anchor.month - 1) // size - (count or 0)
                year, month = divmod(index * size, 12)
                first = date(year, month + 1, 1)
                year, month = divmod((index + 1) * size, 12)
                last = date(year, month + 1, 1) - timedelta(days=1)
                if count is None:
                    first, last = date.min, first - timedelta(days=1)
        except (ValueError, OverflowError):  # before the first year of the calendar
            return None
        return first, last

    def covered_by(self, applied: TemporalContext) -> bool:
        reference: date = applied.reference_date
        if self.relative is not None:
            period = self.period(applied.anchor_date)
            return period is not None and period[0] <= reference <= period[1]
        if self.year not in (None, reference.year):
            return False
        if self.month is None:  # a whole year may hold two versions: only a chosen date settles it
            return applied.mode is TemporalMode.AS_OF
        return self.month == reference.month and self.day in (None, reference.day)


def _fold(text: str) -> str:
    """Lowercase without accents (``ñ`` kept)."""
    text = unicodedata.normalize("NFC", text).lower()
    return text.translate(str.maketrans("áàâäéèêëíìîïóòôöúùûü", "aaaaeeeeiiiioooouuuu"))


def _blank(match: re.Match[str]) -> str:
    return " " * len(match[0])  # positions are kept


def _name_policies(folded: str, policy_ids: Collection[str]) -> str:
    """A policy named by its identifier is the policy: "según <id>" reads as "según politica"."""
    if not policy_ids:
        return folded
    names = "|".join(re.escape(_fold(i)) for i in sorted(policy_ids, key=len, reverse=True))
    return re.sub(rf"(?<![\w-])(?:{names})(?![\w-])", "politica", folded)


def _mention(match: re.Match[str], order: str) -> _Mention:
    parts: dict[str, int | None] = {"y": None, "m": None, "d": None}
    for name, value in zip(order, match.groups(), strict=True):
        if value is None:
            continue
        if name == "m" and not value.isdigit():
            parts["m"] = 9 if value == "setiembre" else _MONTHS.index(value) + 1
        else:
            parts[name] = 1 if value == "primero" else int(value)
    year, month, day = parts["y"], parts["m"], parts["d"]
    if year is not None and year < 100:
        year += 2000
    if month is None:
        label = str(year)
    else:
        label = f"{year}-{month:02d}" if year else f"--{month:02d}"
        label += f"-{day:02d}" if day else ""
    return _Mention(match.start(), match.end(), label, year, month, day)


def _relative(match: re.Match[str]) -> _Mention:
    word = match["last"] or match["u1"] or match["u2"]
    number = "1" if match["last"] else match["n1"] or match["n2"]
    if word is None:  # "hace tiempo"
        unit, count = None, None
    else:
        unit = _UNITS["mes" if word in ("mes", "meses") else word.removesuffix("s")]
        count = int(number) if number.isdigit() else _NUMBERS[number]
    return _Mention(match.start(), match.end(), match[0], relative=(unit, count))


def _mentions(folded: str) -> list[_Mention]:
    found = [_relative(m) for m in _RELATIVE.finditer(folded)]
    rest = _NOT_DATES.sub(_blank, _RELATIVE.sub(_blank, folded))
    for pattern, order in _DATES:
        found += [_mention(m, order) for m in pattern.finditer(rest)]
        rest = pattern.sub(_blank, rest)
    return sorted(found, key=lambda m: m.start)


class _Role(StrEnum):
    POLICY_DATE = "POLICY_DATE"
    DATA_DATE = "DATA_DATE"
    UNKNOWN = "UNKNOWN"


def _span(boundary: re.Pattern[str], folded: str, mention: _Mention) -> tuple[int, int]:
    """The sentence or clause that holds a mention."""
    ends = [0, *(m.end() for m in boundary.finditer(folded)), len(folded)]
    return (
        max(e for e in ends if e <= mention.start),
        min(e for e in ends if e > mention.start),
    )


def _by_kinds(anchors: list[re.Match[str]]) -> _Role:
    kinds = {a.lastgroup for a in anchors}
    if kinds in ({"rule"}, {"rule", "topic"}):
        return _Role.POLICY_DATE
    return _Role.DATA_DATE if kinds == {"data"} else _Role.UNKNOWN


def _attached_role(before: str) -> _Role | None:
    """What the words right before a date say by themselves; None when they do not settle it."""
    attached = _ATTACHED.search(before)
    if not attached or attached["topic"]:
        return None
    if attached["rule"]:
        return _Role.POLICY_DATE
    if attached["generic"]:
        return _Role.UNKNOWN
    head = before[: attached.start()]
    own = re.search(r"\b(?:de|del|al)\b", attached["link"])  # "flujo de caja de julio"
    if _RULE_OF.search(head) or (not own and _RULE_ABOUT.search(head)):
        return _Role.UNKNOWN
    return _Role.DATA_DATE


def _role(folded: str, mention: _Mention) -> _Role:
    """What one date is about. In a sentence that speaks of rules, a date is data only when its tie
    to the data is plain: "flujo de caja de julio", "opera desde 2019". A comma, a verb or "en"
    between them leaves it UNKNOWN."""
    role = _nearest_role(folded, mention)
    start, end = _span(_SENTENCE_END, folded, mention)
    if role is not _Role.DATA_DATE or not _RULE.search(folded, start, end):
        return role
    before = folded[start : mention.start]
    attached = _ATTACHED.search(before)
    # The first linking word counts: in "cuotas en el mes de julio" the "de" belongs to "mes".
    own = attached and attached["data"] and re.match(r"\s+(?:de|del|al)\b", attached["link"])
    return role if own or _FACT_BEFORE.search(before) else _Role.UNKNOWN


def _nearest_role(folded: str, mention: _Mention) -> _Role:
    """Attached words first, then the clause, then the sentence."""
    start, end = _span(_SENTENCE_END, folded, mention)
    before = folded[start : mention.start]
    if received := _RECEIVED.search(before):
        subjects = list(_SUBJECT.finditer(before[: received.start()]))
        if (
            subjects[-1].lastgroup == "applied"
            if subjects
            else _SUBJECT.search(folded[mention.end : end])
        ):
            return _Role.POLICY_DATE
    if _FACT_BEFORE.search(before):
        return _Role.UNKNOWN if _POLICY_FACT.search(before) else _Role.DATA_DATE
    if role := _attached_role(before):
        return role
    for first, last in (_span(_CLAUSE_END, folded, mention), (start, end)):
        anchors = list(_ANCHOR.finditer(folded, first, last))
        if anchors:
            return _by_kinds([a for a in anchors if a.start() < mention.start] or anchors)
    return _Role.UNKNOWN


def read_temporal_signal(
    query: str,
    applied: TemporalContext,
    versions_in_scope: Collection[str],
    *,
    dates_describe_data: bool = False,
    superseded: bool = False,
    policy_ids: Collection[str] = (),
) -> TemporalSignal:
    """``versions_in_scope``: version numbers of the policies that the applied context covers,
    whether they are available or not (from document metadata, never from their text).

    ``dates_describe_data``: the consumer confirms that the UNKNOWN dates of this query describe
    data. It never changes a POLICY_DATE, a version or an expression that asks for another time.

    ``superseded``: a later version replaces what the applied context covers. Only then can an
    AS_OF date be the answer to "the previous version".

    ``policy_ids``: identifiers of the catalogued policies. Naming one speaks of rules."""
    folded = _name_policies(_fold(query), policy_ids)
    mentions = _mentions(folded)
    roles = [(m, _role(folded, m)) for m in mentions]
    policy = [m for m, role in roles if role is _Role.POLICY_DATE]
    data = [m for m, role in roles if role is _Role.DATA_DATE]
    unclear = [m for m, role in roles if role is _Role.UNKNOWN]
    confirmed: list[_Mention] = []
    if dates_describe_data:
        confirmed, unclear = unclear, []
    other_version = [m[0] for m in _OTHER_VERSION.finditer(folded)]
    cues = other_version + [m[0] for m in _PAST_VALIDITY.finditer(folded)]
    versions = [
        number if "." in number else f"{number}.0"
        for match in _VERSION.finditer(folded)
        if not _OTHER_DOCUMENT.search(folded[: match.start()])
        for number in re.findall(r"\d+(?:\.\d+)?", match[1] or match[2])
    ]
    outside = set(versions) - set(versions_in_scope)
    historical = bool(policy or cues or outside)
    asked = [*policy, *unclear]  # what the applied date has to cover
    covered = not outside and all(m.covered_by(applied) for m in asked)

    if not (historical or unclear):
        status = (
            TemporalResolution.DATA_DATES_CONFIRMED
            if confirmed
            else TemporalResolution.NOT_DETECTED
        )
    elif applied.mode is TemporalMode.ALL_VERSIONS:
        status = TemporalResolution.ALL_VERSIONS
    elif applied.mode is TemporalMode.AS_OF:
        answered = covered and (superseded or not other_version)
        status = TemporalResolution.RESOLVED if answered else TemporalResolution.MISMATCH
    elif historical:
        named = policy and not other_version and covered  # it names the reference date itself
        status = (
            TemporalResolution.RESOLVED if named else TemporalResolution.TEMPORAL_CONTEXT_REQUIRED
        )
    else:
        status = TemporalResolution.RESOLVED if covered else TemporalResolution.AMBIGUOUS

    periods = []
    for mention in mentions:
        if mention.relative is not None:
            days = mention.period(applied.anchor_date)
            first, last = days if days else (None, None)
            periods.append(
                (
                    mention.label,
                    first.isoformat() if first and first != date.min else "",
                    last.isoformat() if last else "",
                )
            )
    return TemporalSignal(
        status,
        applied,
        mentioned_dates=tuple(m.label for m in mentions),
        policy_dates=tuple(m.label for m in policy),
        data_dates=tuple(m.label for m in sorted([*data, *confirmed], key=lambda m: m.start)),
        unclear_dates=tuple(m.label for m in unclear),
        confirmed_dates=tuple(m.label for m in confirmed),
        relative_periods=tuple(periods),
        mentioned_versions=tuple(dict.fromkeys(versions)),
        cues=tuple(cues),
        historical_reference=historical,
        dates_describe_data=dates_describe_data,
    )
