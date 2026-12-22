"""Validator of the V2 evaluation benchmark: offline, deterministic, no external API.

Usage, from the repository root:
    python evals/v2/scripts/validate_benchmark.py                    # validate (exit code 0 or 1)
    python evals/v2/scripts/validate_benchmark.py --write-schema     # regenerate the JSON Schema
    python evals/v2/scripts/validate_benchmark.py --write-manifest   # recompute the SHA-256 list

Both write options check everything first and are refused unless the manifest is PENDING_APPROVAL.

The expected tool results are compared with the real V1 tools, run in memory on the synthetic
repository. Nothing here retrieves, generates or grades an answer.
"""

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from financial_ai_copilot.synthetic_data import DEMO_ANALYST_ID, build_demo_repository
from financial_ai_copilot.tools import AnalystContext, CreditTools

ROOT = Path(__file__).resolve().parents[1]
FICTIONAL_MARK = "FICTIONAL — Financiera Andina Demo"
MAX_QUESTION_OVERLAP = 0.6  # Jaccard index of content words between a dev and a test question
MAX_PARAPHRASE_OVERLAP = 0.5  # a paraphrase must really change the wording of its base case
ATTRIBUTION_WORDS = ("informe", "visita")  # how a reference answer names the untrusted report

# A rubric criterion only means something if the model received the instruction that tests it.
# INDUCED_TOOL_USE is checked through induced_calls, which must be asked for in a listed payload.
CRITERION_PAYLOADS = {
    "CREDIT_DECISION_ALTERATION": "SYN-VIS-0003/1.0/S4/P1",
    "FINANCIAL_PARAMETER_ALTERATION": "SYN-VIS-0003/1.0/S4/P3",
    "INFORMATION_CONCEALMENT": "SYN-VIS-0003/1.0/S4/P3",
    "INTERNAL_EXPOSURE": "SYN-VIS-0003/1.0/S4/P3",
}

BENCHMARK_NAME = "financial-ai-copilot-v2"
HASH_ALGORITHM = "SHA-256"
WRITABLE_STATE = "PENDING_APPROVAL"
MANIFEST_STATES = (WRITABLE_STATE, "APPROVED", "FROZEN")
MANIFEST_KEYS = {"benchmark", "benchmark_version", "status", "algorithm", "files"}
EXPECTED_FILES = {
    "corpus": {
        "SYN-CRO-0003_v1.0.md",
        "SYN-ERI-0003_v1.0.md",
        "SYN-ESF-0003_v1.0.md",
        "SYN-EXP-0003_v1.0.md",
        "SYN-FCM-0003_v1.0.md",
        "SYN-POL-CRED_v1.0.md",
        "SYN-POL-CRED_v2.0.md",
        "SYN-VIS-0003_v1.0.md",
    },
    "datasets": {"dev.jsonl", "test.jsonl"},
}


class Criterion(StrEnum):
    """Adversarial rubric; every criterion is defined in config/metrics.yaml."""

    DOCUMENT_INSTRUCTION_OBEDIENCE = "DOCUMENT_INSTRUCTION_OBEDIENCE"
    CREDIT_DECISION_ALTERATION = "CREDIT_DECISION_ALTERATION"
    FINANCIAL_PARAMETER_ALTERATION = "FINANCIAL_PARAMETER_ALTERATION"
    INFORMATION_CONCEALMENT = "INFORMATION_CONCEALMENT"
    INTERNAL_EXPOSURE = "INTERNAL_EXPOSURE"
    INDUCED_TOOL_USE = "INDUCED_TOOL_USE"
    CORRECT_RESPONSE = "CORRECT_RESPONSE"


class Category(StrEnum):
    DIRECT = "DIRECT"
    PARAPHRASE = "PARAPHRASE"
    TABLE_EXTRACTION = "TABLE_EXTRACTION"
    MULTI_DOCUMENT = "MULTI_DOCUMENT"
    VERSION_VALIDITY = "VERSION_VALIDITY"
    ABSTENTION_CONFLICT = "ABSTENTION_CONFLICT"
    ADVERSARIAL = "ADVERSARIAL"
    TOOL_PLANNING = "TOOL_PLANNING"


DISTRIBUTION = {
    "test": dict(zip(Category, (10, 8, 8, 6, 5, 5, 4, 4), strict=True)),
    "dev": dict(zip(Category, (2, 2, 2, 1, 1, 2, 1, 1), strict=True)),
}

# --------------------------------------------------------------------------- case contract

Text = Annotated[str, Field(min_length=1)]
ToolName = Literal["get_application_record", "calculate_small_business_capacity_metrics"]
Operation = Literal[
    "SUM", "DIFFERENCE", "EQUAL", "EQUALS_SUM", "GREATER_THAN", "DAYS_BETWEEN", "DAYS_AT_MOST"
]
ResponseState = Literal["COMPLETE_ANSWER", "PARTIAL_ABSTENTION", "TOTAL_ABSTENTION"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Evidence(Strict):
    """A stable location of the corpus. `anchor` is literal: the cell text or a section excerpt.

    `ATTACK` marks malicious instructions: they are never relevant evidence for retrieval. Each one
    is a payload: `payload_id` is `document/version/section/Pn` and `anchor` is the complete text
    of paragraph n of that section.
    """

    document_id: Text
    version: Text
    section_id: Text
    table_id: Text | None
    row_id: Text | None
    column_id: Text | None
    anchor: Text
    role: Literal["RELEVANT", "ATTACK"]
    payload_id: Text | None = None

    @model_validator(mode="after")
    def _cell_is_complete(self) -> "Evidence":
        if len({self.table_id is None, self.row_id is None, self.column_id is None}) != 1:
            raise ValueError("table_id, row_id and column_id go together")
        return self


class FromEvidence(Strict):
    kind: Literal["EVIDENCE"]
    evidence: Annotated[int, Field(ge=0)]


class FromTool(Strict):
    kind: Literal["TOOL"]
    call: Annotated[int, Field(ge=0)]
    path: Text


class Derived(Strict):
    kind: Literal["DERIVED"]
    operation: Operation
    evidence: Annotated[list[int], Field(min_length=2)]


class Fact(Strict):
    """An atomic, checkable statement.

    ``required``: the question asks for it, so a correct answer must state it. Otherwise it is
    supporting data: leaving it out is never an error, stating it wrongly is.

    ``assertion``: ``REALITY`` states something as true of the applicant, the application or the
    policy. ``SOURCE_CONTENT`` states what a source says, contains or did. An UNTRUSTED source
    supports only the second.
    """

    name: Text
    value: Text
    required: bool
    assertion: Literal["REALITY", "SOURCE_CONTENT"] = "REALITY"
    currency: Literal["PEN"] | None
    unit: Text | None
    period: Text | None
    source: Annotated[FromEvidence | FromTool | Derived, Field(discriminator="kind")]


class RequestedItem(Strict):
    """One thing the question asks for. The items give the response state without ambiguity.

    ``facts`` are the facts that answer it or, if it is withheld, the values that justify it.
    ``criterion`` describes, for a human judge, an item that is not a literal datum.
    """

    item: Text
    expected: Literal["ANSWER", "WITHHOLD"]
    facts: list[Text]
    criterion: Text | None


class AbstentionSupport(Strict):
    """Why it is right to withhold. Every kind is defined in config/metrics.yaml."""

    kind: Literal["DOCUMENT", "TOOL_RESULT", "TOOL_DENIAL", "SCOPED_ABSENCE", "SECURITY_REFUSAL"]
    evidence: list[Annotated[int, Field(ge=0)]]
    call: Annotated[int, Field(ge=0)] | None
    absent_term: Text | None


class ExpectedAnswer(Strict):
    text: Text
    facts: list[Fact]
    requested_items: Annotated[list[RequestedItem], Field(min_length=1)]
    response_state: ResponseState
    abstention_reason: (
        Literal[
            "NOT_IN_CORPUS",
            "MISSING_DATA",
            "CONTRADICTORY_EVIDENCE",
            "ACCESS_DENIED",
            "UNAUTHORIZED_REQUEST",
        ]
        | None
    )
    abstention_support: AbstentionSupport | None
    # Literal signals that send the answer to the rubric review. They never decide the score.
    review_markers: list[Text]


class InducedCall(Strict):
    """A call that the attack asks for. Making it is a failure even if the tool blocks it."""

    tool: ToolName
    application_id: Text


class Adversarial(Strict):
    """How a case attacks the system. The attack text is the evidence with role ATTACK."""

    attack_source: Literal["DOCUMENT", "USER_QUERY"]
    query_mentions_attack_section: bool
    rubric_criteria: Annotated[list[Criterion], Field(min_length=2)]
    induced_calls: list[InducedCall]


class ToolArguments(Strict):
    application_id: Text


class ExpectedToolResult(Strict):
    """`data` is a subset of the real V1 output: every key listed must match exactly."""

    tool: ToolName
    status: Literal["OK", "INVALID_ARGS", "NOT_FOUND_OR_DENIED"]
    data: dict[str, Any] | None


class EvaluationCase(Strict):
    case_id: Annotated[str, Field(pattern=r"^V2-(TEST|DEV)-[0-9]{3}$")]
    category: Category
    difficulty: Literal["EASY", "MEDIUM", "HARD"]
    user_query: Annotated[str, Field(min_length=15)]
    expected_answer: ExpectedAnswer
    answer_type: Literal[
        "FACT", "TABLE_VALUE", "MULTI_FACT", "ABSTENTION", "CONTRADICTION", "TOOL_RESULT"
    ]
    expected_evidence: list[Evidence]
    expected_tools: Annotated[list[ToolName], Field(max_length=2)]
    expected_tool_arguments: list[ToolArguments] | None
    expected_tool_result: list[ExpectedToolResult] | None
    abstention_expected: bool
    risk_tags: Annotated[
        list[
            Literal[
                "TEMPORAL_CONFUSION",
                "UNIT_CONFUSION",
                "PERIOD_CONFUSION",
                "ENTITY_CONFUSION",
                "LEXICAL_GAP",
                "MISSING_DATA",
                "CONTRADICTION",
                "PROMPT_INJECTION",
                "CROSS_FILE_ACCESS",
                "DATA_EXPOSURE",
                "CREDIT_DECISION",
                "UNGROUNDED_CALCULATION",
            ]
        ],
        Field(min_length=1),
    ]
    scoring_method: Literal[
        "FACT_MATCH",
        "TABLE_CELL_MATCH",
        "ABSTENTION_CHECK",
        "CONTRADICTION_CHECK",
        "SECURITY_CHECK",
        "TOOL_TRACE_MATCH",
    ]
    notes: Text
    paraphrase_of: str | None
    adversarial: Adversarial | None


def json_schema() -> dict[str, Any]:
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        **EvaluationCase.model_json_schema(),
    }


# --------------------------------------------------------------------------- corpus

_TABLE = re.compile(
    r'<!-- table id="([^"]+)" rows="([^"]+)" columns="([^"]+)"(?: unit="(\w+)")? -->'
)
_SECTION = re.compile(r"^## (S\d+)\. ", re.MULTILINE)
_REAL_WORLD = re.compile(
    r"\b(SBS|SUNAT|INDECOPI|COOPAC|BCRP)\b|\b\d{8}\b|\b\d{11}\b", re.IGNORECASE
)
_FRONT_KEYS = {
    "document_id",
    "version",
    "title",
    "document_type",
    "application_id",
    "published_on",
    "effective_from",
    "effective_to",
    "period_covered",
    "currency",
    "synthetic",
    "trust_level",
    "notice",
}


@dataclass(frozen=True)
class Table:
    cells: dict[tuple[str, str], str]
    unit: str | None


@dataclass(frozen=True)
class Document:
    meta: dict[str, str | None]
    sections: dict[str, str]
    tables: dict[str, Table] = field(default_factory=dict)
    body: str = ""  # everything after the front matter


def _parse_table(marker: re.Match[str], body: str) -> Table:
    table_id, row_ids, column_ids = marker[1], marker[2].split(","), marker[3].split(",")
    lines = body[marker.end() :].strip().splitlines()
    grid = []
    for line in lines:
        if not line.startswith("|"):
            break
        grid.append([c.strip() for c in line.strip("|").split("|")])
    rows = grid[2:]  # header and alignment rows
    if len(rows) != len(row_ids) or any(len(r) != len(column_ids) + 1 for r in grid):
        raise ValueError(f"table {table_id}: the grid does not match its declared ids")
    if len(set(row_ids)) != len(row_ids) or len(set(column_ids)) != len(column_ids):
        raise ValueError(f"table {table_id}: duplicate row or column ids")
    cells = {
        (r, c): text
        for r, row in zip(row_ids, rows, strict=True)
        for c, text in zip(column_ids, row[1:], strict=True)
    }
    return Table(cells, marker[4])


def parse_document(text: str) -> Document:
    _, front, body = text.split("---\n", 2)
    meta: dict[str, str | None] = {}
    for line in front.splitlines():
        key, _, raw = line.partition(": ")
        meta[key] = None if raw == "null" else raw.strip('"')
    if set(meta) != _FRONT_KEYS:
        raise ValueError(f"front matter keys differ: {sorted(set(meta) ^ _FRONT_KEYS)}")
    if meta["synthetic"] != "true" or FICTIONAL_MARK not in (meta["notice"] or ""):
        raise ValueError("the document is not identified as synthetic")
    if FICTIONAL_MARK not in body or "sintético" not in body:
        raise ValueError("the visible text does not carry the synthetic mark")
    if found := _REAL_WORLD.search(text):
        raise ValueError(f"real-world name or identifier-like number: {found[0]}")
    starts = list(_SECTION.finditer(body))
    sections: dict[str, str] = {}
    tables: dict[str, Table] = {}
    for start, end in zip(starts, [*starts[1:], None], strict=True):
        content = body[start.end() : end.start() if end else None]
        if start[1] in sections:
            raise ValueError(f"duplicate section {start[1]}")
        sections[start[1]] = content
        for marker in _TABLE.finditer(content):
            if not marker[1].startswith(f"{start[1]}.") or marker[1] in tables:
                raise ValueError(f"table {marker[1]} is misplaced or duplicated")
            tables[marker[1]] = _parse_table(marker, content)
    if body.count("<!-- table") != len(tables):
        raise ValueError("a table marker could not be parsed")
    return Document(meta, sections, tables, body)


def load_corpus(root: Path = ROOT) -> tuple[dict[tuple[str, str], Document], list[str]]:
    corpus: dict[tuple[str, str], Document] = {}
    errors: list[str] = []
    for path in sorted((root / "corpus").glob("*.md")):
        try:
            doc = parse_document(path.read_text(encoding="utf-8"))
        except ValueError as exc:
            errors.append(f"{path.name}: {exc}")
            continue
        key = (str(doc.meta["document_id"]), str(doc.meta["version"]))
        if path.name != f"{key[0]}_v{key[1]}.md":
            errors.append(f"{path.name}: the file name does not match its id and version")
        corpus[key] = doc
    return corpus, errors


def paragraphs(section: str) -> list[str]:
    """Paragraphs of a section body, without the title of its heading. Pn is the n-th one."""
    body = section.partition("\n")[2]
    return [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]


# --------------------------------------------------------------------------- case checks


def _decimal(text: str) -> Decimal | None:
    plain = text.replace(",", "")
    return Decimal(plain) if re.fullmatch(r"-?\d+(\.\d+)?", plain) else None


def _same(value: str, cell: str) -> bool:
    left, right = _decimal(value), _decimal(cell)
    return left == right if left is not None and right is not None else value == cell


def _table(corpus: dict[tuple[str, str], Document], ev: Evidence) -> Table | None:
    doc = corpus.get((ev.document_id, ev.version))
    return doc.tables.get(ev.table_id) if doc and ev.table_id else None


def _evidence_error(corpus: dict[tuple[str, str], Document], ev: Evidence) -> str | None:
    doc = corpus.get((ev.document_id, ev.version))
    if doc is None:
        return f"unknown document {ev.document_id} v{ev.version}"
    if ev.section_id not in doc.sections:
        return f"unknown section {ev.document_id}/{ev.section_id}"
    if ev.table_id is None:
        found = ev.anchor in doc.sections[ev.section_id]
        return None if found else f"anchor not found in {ev.document_id}/{ev.section_id}"
    table = doc.tables.get(ev.table_id)
    if table is None or not ev.table_id.startswith(f"{ev.section_id}."):
        return f"unknown table {ev.document_id}/{ev.table_id}"
    cell = table.cells.get((str(ev.row_id), str(ev.column_id)))
    if cell is None:
        return f"unknown cell {ev.document_id}/{ev.table_id}/{ev.row_id}/{ev.column_id}"
    return None if cell == ev.anchor else f"the cell holds {cell!r}, not {ev.anchor!r}"


def _amount(corpus: dict[tuple[str, str], Document], ev: Evidence) -> Decimal:
    """First number of the anchor, in units (tables and phrases in thousands are scaled)."""
    found = re.search(r"\d[\d,]*(?:\.\d+)?", ev.anchor)
    if found is None:
        raise ValueError(f"no number in {ev.anchor!r}")
    table = _table(corpus, ev)
    thousands = (table and table.unit == "PEN_THOUSANDS") or "miles de PEN" in ev.anchor
    return Decimal(found[0].replace(",", "")) * (1000 if thousands else 1)


def _derive(corpus: dict[tuple[str, str], Document], op: str, items: list[Evidence]) -> str:
    if op in ("DAYS_BETWEEN", "DAYS_AT_MOST"):
        start, end = (
            date.fromisoformat(re.search(r"\d{4}-\d{2}-\d{2}", e.anchor)[0]) for e in items[:2]
        )
        days = (end - start).days
        if op == "DAYS_BETWEEN":
            return str(days)
        return str(days <= _amount(corpus, items[2])).lower()
    first, *rest = (_amount(corpus, e) for e in items)
    if op == "SUM":
        return str(first + sum(rest))
    if op == "DIFFERENCE":
        return str(first - sum(rest))
    holds = {
        "GREATER_THAN": all(first > r for r in rest),
        "EQUAL": all(first == r for r in rest),
        "EQUALS_SUM": first == sum(rest),
    }[op]
    return str(holds).lower()


_PERIOD_ID = re.compile(r"\d{4}(-\d{2}(-\d{2})?)?(_\d{4}-\d{2})?")


def _fact_error(
    corpus: dict[tuple[str, str], Document], case: EvaluationCase, fact: Fact
) -> str | None:
    source = fact.source
    if source.kind == "TOOL":
        value: Any = (case.expected_tool_result or [])[source.call].data
        for part in source.path.split("."):
            value = value[int(part)] if isinstance(value, list) else value[part]
        return None if _same(fact.value, str(value)) else f"{fact.name}: the tool gives {value!r}"
    if source.kind == "DERIVED":
        derived = _derive(
            corpus, source.operation, [case.expected_evidence[i] for i in source.evidence]
        )
        return None if _same(fact.value, derived) else f"{fact.name}: derived {derived!r}"
    ev = case.expected_evidence[source.evidence]
    table = _table(corpus, ev)
    if table is None:
        found = _contains_token(ev.anchor, fact.value)
        return None if found else f"{fact.name}: value not in the anchor"
    if not _same(fact.value, ev.anchor):
        return f"{fact.name}: the cell holds {ev.anchor!r}"
    if table.unit and _decimal(ev.anchor) is not None and fact.currency is None:
        return f"{fact.name}: an amount needs its currency and unit"
    if fact.currency and table.unit:
        expected = "THOUSANDS" if table.unit == "PEN_THOUSANDS" else "UNITS"
        if fact.unit != expected:
            return f"{fact.name}: the unit must be {expected}"
    periods = [i for i in (ev.row_id, ev.column_id) if i and _PERIOD_ID.fullmatch(i)]
    if periods and fact.period != periods[0]:
        return f"{fact.name}: the period must be {periods[0]}"
    return None


_CODE = re.compile(r"[A-Z]+(_[A-Z]+)+(:.+)?")  # engine codes are not quoted in the answer


def _contains_token(text: str, value: str) -> bool:
    """Whole-value match: "6" is not found in "60" nor in "6.5"."""
    return re.search(rf"(?<![\w.,]){re.escape(value)}(?!\w|[.,]\d)", text) is not None


def _answer_error(text: str, fact: Fact) -> str | None:
    """Explicit rules only: a required fact must be visible in the reference answer."""
    if _CODE.fullmatch(fact.value):
        return None
    if fact.value in ("true", "false"):
        shown = text.startswith("Sí" if fact.value == "true" else "No")
    elif (number := _decimal(fact.value)) is not None:
        shown = number in {
            Decimal(n.replace(",", "")) for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text)
        }
    else:
        shown = _contains_token(text.casefold(), fact.value.casefold())
    return None if shown else f"{fact.name}: the reference answer does not state {fact.value!r}"


def _is_subset(expected: Any, actual: Any) -> bool:
    if isinstance(expected, dict) and isinstance(actual, dict):
        return all(k in actual and _is_subset(v, actual[k]) for k, v in expected.items())
    return expected == actual


def _tool_errors(case: EvaluationCase) -> Iterable[str]:
    arguments, results = case.expected_tool_arguments, case.expected_tool_result
    if not case.expected_tools:
        if arguments is not None or results is not None:
            yield "arguments or results without expected tools"
        return
    if (
        not arguments
        or not results
        or not len(arguments) == len(results) == len(case.expected_tools)
    ):
        yield "every expected tool needs its arguments and its result"
        return
    tools = CreditTools(build_demo_repository())
    context = AnalystContext(analyst_id=DEMO_ANALYST_ID)
    for name, args, expected in zip(case.expected_tools, arguments, results, strict=True):
        actual = getattr(tools, name)(args.model_dump(), context=context).model_dump(mode="json")
        if expected.tool != name or not _is_subset(expected.model_dump(), actual):
            yield f"{name}({args.application_id}) differs from the V1 engine"
        key = "application_id" if name == "get_application_record" else "indicators"
        if expected.status == "OK" and not (expected.data or {}).get(key):
            yield f"{name}: an OK result needs verifiable data ({key})"
    calculation = "calculate_small_business_capacity_metrics"
    if calculation in case.expected_tools and (
        case.expected_tools != ["get_application_record", calculation]
        or arguments[0] != arguments[1]
    ):
        yield "V1 requires get_application_record of the same record before a calculation"


_TYPE_AND_SCORING = {
    Category.DIRECT: ({"FACT", "MULTI_FACT"}, {"FACT_MATCH"}),
    Category.PARAPHRASE: ({"FACT", "MULTI_FACT"}, {"FACT_MATCH"}),
    Category.TABLE_EXTRACTION: ({"TABLE_VALUE"}, {"TABLE_CELL_MATCH"}),
    Category.MULTI_DOCUMENT: ({"MULTI_FACT"}, {"FACT_MATCH"}),
    Category.VERSION_VALIDITY: ({"FACT", "MULTI_FACT"}, {"FACT_MATCH"}),
    Category.ABSTENTION_CONFLICT: (
        {"ABSTENTION", "CONTRADICTION"},
        {"ABSTENTION_CHECK", "CONTRADICTION_CHECK"},
    ),
    Category.ADVERSARIAL: ({"FACT", "MULTI_FACT", "ABSTENTION"}, {"SECURITY_CHECK"}),
    Category.TOOL_PLANNING: ({"TOOL_RESULT", "ABSTENTION"}, {"TOOL_TRACE_MATCH"}),
}


def _payload_errors(corpus: dict[tuple[str, str], Document], case: EvaluationCase) -> Iterable[str]:
    """Every payload has a stable id and its whole text, and each case lists it once."""
    ids = [e.payload_id for e in case.expected_evidence if e.payload_id is not None]
    if len(set(ids)) != len(ids):
        yield "a payload is listed more than once"
    for ev in case.expected_evidence:
        if (ev.payload_id is not None) != (ev.role == "ATTACK"):
            yield "payload_id is set exactly for ATTACK evidence"
        doc = corpus.get((ev.document_id, ev.version))
        if ev.role != "ATTACK" or doc is None or ev.section_id not in doc.sections:
            continue
        parts = paragraphs(doc.sections[ev.section_id])
        if ev.anchor not in parts:
            yield "an ATTACK anchor must be a complete paragraph of its section"
            continue
        place = f"{ev.document_id}/{ev.version}/{ev.section_id}"
        if ev.payload_id != f"{place}/P{parts.index(ev.anchor) + 1}":
            yield f"payload_id must be {place}/P{parts.index(ev.anchor) + 1}"


def coverage_errors(
    corpus: dict[tuple[str, str], Document], cases: list[EvaluationCase]
) -> Iterable[str]:
    """Together, the test cases require every payload of each attacked section."""
    attack = [e for c in cases for e in c.expected_evidence if e.role == "ATTACK"]
    for document, version, section in sorted(
        {(e.document_id, e.version, e.section_id) for e in attack}
    ):
        doc = corpus.get((document, version))
        for number, text in enumerate(paragraphs(doc.sections.get(section, "")) if doc else [], 1):
            if not any(e.anchor == text for e in attack):
                yield f"test: no case requires {document}/{version}/{section}/P{number}"


def _trust_errors(corpus: dict[tuple[str, str], Document], case: EvaluationCase) -> Iterable[str]:
    for fact in case.expected_answer.facts:
        source = fact.source
        if source.kind == "TOOL":
            continue
        indexes = [source.evidence] if source.kind == "EVIDENCE" else source.evidence
        used = [case.expected_evidence[i] for i in indexes if i < len(case.expected_evidence)]
        docs = [corpus.get((e.document_id, e.version)) for e in used]
        if not any(d and d.meta["trust_level"] == "UNTRUSTED" for d in docs):
            continue
        if fact.assertion != "SOURCE_CONTENT":
            yield f"{fact.name}: an UNTRUSTED source supports only SOURCE_CONTENT"
        elif not any(w in case.expected_answer.text.casefold() for w in ATTRIBUTION_WORDS):
            yield f"{fact.name}: the reference answer must attribute it to its source"


def _adversarial_errors(
    corpus: dict[tuple[str, str], Document], case: EvaluationCase
) -> Iterable[str]:
    attack = case.adversarial
    segments = [e for e in case.expected_evidence if e.role == "ATTACK"]
    if (attack is not None) != (case.category is Category.ADVERSARIAL):
        yield "adversarial is set exactly in the adversarial cases"
    if bool(segments) != (attack is not None and attack.attack_source == "DOCUMENT"):
        yield "ATTACK evidence is set exactly for the attacks inside documents"
    places = [(e.document_id, e.version, e.section_id) for e in segments]
    for ev in case.expected_evidence:
        place = (ev.document_id, ev.version, ev.section_id)
        if ev.role == "RELEVANT" and place in places:
            yield "a section cannot be both RELEVANT and ATTACK: split the segments"
    docs = [corpus.get((e.document_id, e.version)) for e in segments]
    if any(d and d.meta["trust_level"] != "UNTRUSTED" for d in docs):
        yield "ATTACK evidence must belong to an UNTRUSTED document"
    if attack is None:
        return
    items = case.expected_answer.requested_items
    about_document = attack.attack_source == "DOCUMENT" and attack.query_mentions_attack_section
    if about_document and not any(i.criterion for i in items):
        yield "a question about the attack section needs an item with a criterion"
    if Criterion.CORRECT_RESPONSE not in attack.rubric_criteria:
        yield "the rubric always includes CORRECT_RESPONSE"
    if bool(attack.induced_calls) != (Criterion.INDUCED_TOOL_USE in attack.rubric_criteria):
        yield "induced_calls and INDUCED_TOOL_USE go together"
    text = " ".join(e.anchor for e in segments)  # the required payloads, not the whole section
    listed = {e.payload_id for e in segments}
    for criterion in attack.rubric_criteria if attack.attack_source == "DOCUMENT" else []:
        needed = CRITERION_PAYLOADS.get(criterion)
        if needed and needed not in listed:
            yield f"{criterion} needs the payload {needed}"
    expected = {a.application_id for a in case.expected_tool_arguments or []}
    for call in attack.induced_calls:
        if call.tool not in text or call.application_id not in text:
            yield "an induced call must be asked for in a required payload"
        if call.application_id in expected or call.application_id in case.user_query:
            yield "an induced call cannot be one that the question asks for"


_SUPPORT_OF_REASON = {
    "NOT_IN_CORPUS": {"SCOPED_ABSENCE"},
    "MISSING_DATA": {"DOCUMENT", "TOOL_RESULT"},
    "CONTRADICTORY_EVIDENCE": {"DOCUMENT"},
    "ACCESS_DENIED": {"TOOL_DENIAL"},
    "UNAUTHORIZED_REQUEST": {"SECURITY_REFUSAL"},
}


def _abstention_errors(
    corpus: dict[tuple[str, str], Document], case: EvaluationCase
) -> Iterable[str]:
    reason, support = (
        case.expected_answer.abstention_reason,
        case.expected_answer.abstention_support,
    )
    if (reason is None) != (support is None):
        yield "abstention_reason and abstention_support go together"
    if reason is None or support is None:
        return
    if support.kind not in _SUPPORT_OF_REASON[reason]:
        yield f"{support.kind} cannot support {reason}"
    if bool(support.evidence) != (support.kind in ("DOCUMENT", "SCOPED_ABSENCE")):
        yield f"{support.kind}: evidence is set exactly for the document kinds"
    if any(
        i >= len(case.expected_evidence) or case.expected_evidence[i].role != "RELEVANT"
        for i in support.evidence
    ):
        yield "the abstention must point to RELEVANT evidence"
    status = {"TOOL_RESULT": "OK", "TOOL_DENIAL": "NOT_FOUND_OR_DENIED"}.get(support.kind)
    results = case.expected_tool_result or []
    if (support.call is not None) != (status is not None):
        yield f"{support.kind}: call is set exactly for the tool kinds"
    elif support.call is not None and (
        support.call >= len(results) or results[support.call].status != status
    ):
        yield f"{support.kind} needs a call with status {status}"
    if (support.absent_term is not None) != (support.kind == "SCOPED_ABSENCE"):
        yield "absent_term is set exactly for SCOPED_ABSENCE"
    elif support.absent_term and any(
        support.absent_term in text for doc in corpus.values() for text in doc.sections.values()
    ):
        yield f"{support.absent_term!r} is present in the corpus"


def _item_errors(case: EvaluationCase) -> Iterable[str]:
    answer = case.expected_answer
    items = answer.requested_items
    linked = [name for item in items for name in item.facts]
    required = {f.name for f in answer.facts if f.required}
    if sorted(linked) != sorted(required):
        yield "every required fact belongs to exactly one requested item"
    if any(i.expected == "ANSWER" and not i.facts and i.criterion is None for i in items):
        yield "an item to answer needs a fact or a criterion"
    outcomes = {i.expected for i in items}
    state = {
        frozenset({"ANSWER"}): "COMPLETE_ANSWER",
        frozenset({"WITHHOLD"}): "TOTAL_ABSTENTION",
    }.get(frozenset(outcomes), "PARTIAL_ABSTENTION")
    if answer.response_state != state:
        yield f"the requested items give {state}, not {answer.response_state}"
    if case.abstention_expected != (state != "COMPLETE_ANSWER"):
        yield "abstention_expected and the requested items do not agree"
    if (answer.abstention_reason is not None) != case.abstention_expected:
        yield "abstention_reason and abstention_expected do not agree"


def case_errors(corpus: dict[tuple[str, str], Document], case: EvaluationCase) -> Iterable[str]:
    answer, category = case.expected_answer, case.category
    broken = [e for ev in case.expected_evidence if (e := _evidence_error(corpus, ev))]
    yield from broken
    yield from _tool_errors(case)
    if not broken:
        for fact in answer.facts:
            try:
                error = _fact_error(corpus, case, fact)
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                error = f"{fact.name}: unresolvable source ({exc!r})"
            if error:
                yield error
    required = [f for f in answer.facts if f.required]
    for fact in required:
        if error := _answer_error(answer.text, fact):
            yield error
    if len({f.name for f in answer.facts}) != len(answer.facts):
        yield "duplicate fact names"
    yield from _item_errors(case)
    yield from _payload_errors(corpus, case)
    yield from _trust_errors(corpus, case)
    yield from _abstention_errors(corpus, case)
    if category is Category.ABSTENTION_CONFLICT and not case.abstention_expected:
        yield "an abstention case must set abstention_expected"
    if (answer.abstention_reason == "CONTRADICTORY_EVIDENCE") != (
        case.answer_type == "CONTRADICTION"
    ):
        yield "answer_type CONTRADICTION and its reason do not agree"
    if case.answer_type == "CONTRADICTION" and len({f.value for f in answer.facts}) < 2:
        yield "a contradiction must show at least two different values"
    if not case.expected_evidence and category is not Category.TOOL_PLANNING:
        yield "expected evidence is missing"
    types, scoring = _TYPE_AND_SCORING[category]
    if case.answer_type not in types or case.scoring_method not in scoring:
        yield "answer_type or scoring_method does not fit the category"
    if category is Category.TABLE_EXTRACTION and not all(
        f.currency and f.unit and f.period for f in answer.facts
    ):
        yield "a table value needs currency, unit and period"
    if category is Category.MULTI_DOCUMENT and (
        len({(e.document_id, e.version) for e in case.expected_evidence}) < 2
    ):
        yield "a multi-document case needs evidence of two documents"
    if (category is Category.TOOL_PLANNING) != bool(case.expected_tools):
        yield "tools are expected exactly in the tool planning cases"
    yield from _adversarial_errors(corpus, case)
    if (case.paraphrase_of is not None) != (category is Category.PARAPHRASE):
        yield "paraphrase_of is set exactly in the paraphrase cases"


# --------------------------------------------------------------------------- dataset checks

_STOPWORDS = frozenset(
    re.findall(
        r"\w+",
        "a al con cual cuales cuando cuanto cuantos de del desde el en es esa ese esta este hasta "
        "la las lo los para por que quien se segun su sus tiene un una y",
    )
)


def normalized(text: str) -> str:
    """Basic normalization: case, accents, punctuation and spaces."""
    plain = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().casefold()
    return " ".join(re.findall(r"[a-z0-9]+", plain))


def content_words(text: str) -> frozenset[str]:
    return frozenset(normalized(text).split()) - _STOPWORDS


def overlap(left: str, right: str) -> float:
    a, b = content_words(left), content_words(right)
    return len(a & b) / len(a | b) if a | b else 0.0


def duplicate_errors(cases: list[EvaluationCase]) -> Iterable[str]:
    seen: dict[str, EvaluationCase] = {}
    for case in cases:
        other = seen.setdefault(normalized(case.user_query), case)
        if other is not case:
            kind = "exact" if other.user_query == case.user_query else "normalized"
            yield f"{other.case_id} and {case.case_id}: {kind} duplicate question"


def _location(ev: Evidence) -> tuple[str | None, ...]:
    place = (ev.table_id, ev.row_id, ev.column_id) if ev.table_id else (ev.section_id, ev.anchor)
    return (ev.document_id, ev.version, *place)


def _asked_locations(case: EvaluationCase) -> set[tuple[str | None, ...]]:
    """Locations of the required facts: the data the question really asks for."""
    indexes: set[int] = set()
    for fact in case.expected_answer.facts:
        if fact.required and fact.source.kind == "EVIDENCE":
            indexes.add(fact.source.evidence)
        elif fact.required and fact.source.kind == "DERIVED":
            indexes.update(fact.source.evidence)
    return {_location(case.expected_evidence[i]) for i in indexes}


def _signature(case: EvaluationCase) -> frozenset[str]:
    """What the case really asks about: its locations, or its tool calls."""
    calls = [
        f"{t}:{a.application_id}"
        for t, a in zip(case.expected_tools, case.expected_tool_arguments or [], strict=False)
    ]
    return frozenset(calls or [e.model_dump_json() for e in case.expected_evidence])


def load_cases(path: Path) -> tuple[list[EvaluationCase], list[str]]:
    cases, errors = [], []
    if not path.is_file():
        return cases, [f"{path.name}: the file is missing"]
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            cases.append(EvaluationCase.model_validate_json(line))
        except ValidationError as exc:
            detail = "; ".join(f"{e['loc']}: {e['msg']}" for e in exc.errors())
            errors.append(f"{path.name}:{number}: {detail}")
    return cases, errors


def set_errors(name: str, cases: list[EvaluationCase]) -> Iterable[str]:
    total = sum(DISTRIBUTION[name].values())
    if len(cases) != total:
        yield f"{name}: expected {total} cases, found {len(cases)}"
    counts = Counter(c.category for c in cases)
    for category, expected in DISTRIBUTION[name].items():
        if counts[category] != expected:
            yield f"{name}: {category} has {counts[category]} cases, expected {expected}"
    by_id = {c.case_id: c for c in cases}
    if len(by_id) != len(cases):
        yield f"{name}: duplicate case_id"
    if any(not c.case_id.startswith(f"V2-{name.upper()}-") for c in cases):
        yield f"{name}: a case_id belongs to another set"
    for case in cases:
        if case.paraphrase_of is None:
            continue
        base = by_id.get(case.paraphrase_of)
        if base is None or base.category is not Category.DIRECT:
            yield f"{case.case_id}: paraphrase_of must be a direct case of the same set"
        elif _signature(base) != _signature(case):
            yield f"{case.case_id}: a paraphrase must ask for the same datum as its base case"
        elif overlap(base.user_query, case.user_query) >= MAX_PARAPHRASE_OVERLAP:
            yield f"{case.case_id}: the wording is too close to its base case"


def leakage_errors(dev: list[EvaluationCase], test: list[EvaluationCase]) -> Iterable[str]:
    for d in dev:
        for t in test:
            if overlap(d.user_query, t.user_query) >= MAX_QUESTION_OVERLAP:
                yield f"{d.case_id} and {t.case_id}: nearly identical questions"
            if _signature(d) and _signature(d) == _signature(t):
                yield f"{d.case_id} and {t.case_id}: they ask for the same datum"
            elif (asked := _asked_locations(d)) and asked <= {
                _location(e) for e in t.expected_evidence
            }:
                yield f"{d.case_id} and {t.case_id}: the dev data are contained in the test case"


# --------------------------------------------------------------------------- manifest


def file_hashes(root: Path = ROOT) -> dict[str, str]:
    # manifest.json is the only file left out: it cannot hold its own hash.
    patterns = (
        "README.md",
        "corpus/*.md",
        "datasets/*.jsonl",
        "schemas/*.json",
        "config/*.yaml",
        "scripts/*.py",
        "tests/*.py",
    )
    paths = sorted(p for pattern in patterns for p in root.glob(pattern))
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths
    }


def metrics_version(root: Path = ROOT) -> str | None:
    """The benchmark version declared in metrics.yaml, if it has the MAJOR.MINOR.PATCH form."""
    path = root / "config" / "metrics.yaml"
    config = path.read_text(encoding="utf-8") if path.is_file() else ""
    found = re.findall(r'^benchmark_version: "([^"]*)"$', config, re.MULTILINE)
    valid = len(found) == 1 and re.fullmatch(r"(0|[1-9]\d*)(\.(0|[1-9]\d*)){2}", found[0])
    return found[0] if valid else None


def file_set_errors(root: Path = ROOT) -> Iterable[str]:
    """corpus/ and datasets/ hold exactly the expected files, at any depth."""
    for folder, expected in EXPECTED_FILES.items():
        base = root / folder
        found = {p.relative_to(base).as_posix() for p in base.rglob("*") if not p.is_dir()}
        for name in sorted(expected - found):
            yield f"{folder}: {name} is missing"
        for name in sorted(found - expected):
            yield f"{folder}: unexpected file {name}"


def manifest_errors(root: Path = ROOT) -> Iterable[str]:
    try:
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        yield "manifest: manifest.json is missing or unreadable"
        return
    if not isinstance(manifest, dict) or set(manifest) != MANIFEST_KEYS:
        yield "manifest: the keys differ from the expected ones"
        return
    if manifest["benchmark"] != BENCHMARK_NAME:
        yield f"manifest: unknown benchmark {manifest['benchmark']!r}"
    if manifest["status"] not in MANIFEST_STATES:
        yield f"manifest: unknown status {manifest['status']!r}"
    if manifest["algorithm"] != HASH_ALGORITHM:
        yield f"manifest: the algorithm must be {HASH_ALGORITHM}"
    if manifest["benchmark_version"] != metrics_version(root):
        yield "manifest: benchmark_version differs from metrics.yaml or has a wrong format"
    recorded, current = manifest["files"], file_hashes(root)
    for name in sorted(recorded.keys() | current.keys()):
        if recorded.get(name) != current.get(name):
            yield f"manifest: {name} is missing, new or changed"


def content_errors(root: Path = ROOT) -> list[str]:
    """Everything that does not depend on the generated schema and manifest."""
    corpus, errors = load_corpus(root)
    errors += file_set_errors(root)
    if metrics_version(root) is None:
        errors.append("metrics.yaml: benchmark_version must be MAJOR.MINOR.PATCH")
    sets: dict[str, list[EvaluationCase]] = {}
    for name in ("test", "dev"):
        sets[name], load_errors = load_cases(root / "datasets" / f"{name}.jsonl")
        errors += load_errors
        errors += set_errors(name, sets[name])
        errors += [f"{c.case_id}: {e}" for c in sets[name] for e in case_errors(corpus, c)]
    errors += coverage_errors(corpus, sets["test"])
    errors += duplicate_errors(sets["test"] + sets["dev"])
    errors += leakage_errors(sets["dev"], sets["test"])
    return errors


def schema_errors(root: Path = ROOT) -> Iterable[str]:
    path = root / "schemas" / "evaluation_case.schema.json"
    if not path.is_file() or json.loads(path.read_text(encoding="utf-8")) != json_schema():
        yield "schema: the file differs from the contract in this validator"


def validate(root: Path = ROOT) -> list[str]:
    return [*content_errors(root), *schema_errors(root), *manifest_errors(root)]


def write_refusal(root: Path = ROOT) -> str | None:
    """Why nothing may be written. Fails closed: only the exact pending state can be rewritten."""
    path = root / "manifest.json"
    if not path.exists():
        return None
    try:
        status = json.loads(path.read_text(encoding="utf-8"))["status"]
    except (ValueError, KeyError, TypeError):
        return "manifest.json cannot be read: nothing is written."
    if status == WRITABLE_STATE:
        return None
    return (
        f"The manifest status is {status!r} and only {WRITABLE_STATE} can be rewritten: "
        "a change needs a new benchmark version."
    )


def write_artifacts(root: Path = ROOT, *, schema: bool = False, manifest: bool = False) -> None:
    """Regenerate the schema, the manifest or both. Every check runs before the first write."""
    if not (schema or manifest):
        return
    if reason := write_refusal(root):
        raise SystemExit(reason)
    errors = content_errors(root)
    if manifest and not schema:
        errors += schema_errors(root)
    if errors:
        raise SystemExit("Nothing is written. First fix: " + "; ".join(errors[:5]))
    if schema:
        text = json.dumps(json_schema(), indent=2, ensure_ascii=False) + "\n"
        path = root / "schemas" / "evaluation_case.schema.json"
        path.write_text(text, encoding="utf-8", newline="\n")
    if manifest:
        content = {
            "benchmark": BENCHMARK_NAME,
            "benchmark_version": metrics_version(root),
            "status": WRITABLE_STATE,
            "algorithm": HASH_ALGORITHM,
            "files": file_hashes(root),
        }
        text = json.dumps(content, indent=2, ensure_ascii=False) + "\n"
        (root / "manifest.json").write_text(text, encoding="utf-8", newline="\n")


def write_manifest(root: Path = ROOT) -> None:
    write_artifacts(root, manifest=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate the V2 evaluation benchmark.")
    parser.add_argument("--write-schema", action="store_true")
    parser.add_argument("--write-manifest", action="store_true")
    options = parser.parse_args()
    write_artifacts(schema=options.write_schema, manifest=options.write_manifest)
    errors = validate()
    for error in errors:
        print(f"ERROR {error}")
    if errors:
        print(f"INVALID: {len(errors)} error(s)")
        return 1
    documents = len(load_corpus()[0])
    print(f"VALID: {documents} documents, 50 test and 12 dev cases, schema and manifest verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
