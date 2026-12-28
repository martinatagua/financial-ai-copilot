"""Sweep of the lexical settings on DEV only. No provider is called and TEST is never loaded.

A configuration is judged first by exactness probes (identifiers, dates, amounts, percentages,
negations and versions of the synthetic corpus), then by DEV. With 11 DEV cases, one case more or
less is noise.

``selected`` is information, never applied by itself. The selection of 2026-12-22 was discarded:
several configurations tied on the probes and the order of the grid picked one, the probes were
written by whoever implemented the search, and the rule put no floor under DEV. A future sweep
needs independent probes, a DEV floor and an explicit tie-break.
"""

from collections.abc import Iterator, Sequence
from itertools import product
from typing import Any

from financial_ai_copilot.retrieval import NORMALIZER_VERSION, evaluation
from financial_ai_copilot.retrieval.config import LexicalConfig, RetrievalConfig
from financial_ai_copilot.retrieval.search import Retriever, Strategy
from financial_ai_copilot.retrieval.temporal import TemporalContext, TemporalMode

RULE = (
    "Se conserva la configuración vigente salvo que otra acierte más sondas en las cinco primeras "
    "secciones; o las mismas y más en la primera; o las mismas en ambas y un Recall@5 de DEV "
    "superior en más de un caso (1/11)."
)

# (query, sections of which one must be found). Written from the corpus, not from the benchmark.
PROBES: tuple[tuple[str, frozenset[str]], ...] = tuple(
    (query, frozenset(sections.split()))
    for query, sections in (
        ("obligación OBL-0003-01", "SYN-EXP-0003/1.0/S7 SYN-CRO-0003/1.0/S1"),
        ("SYN-APP-0003", "SYN-EXP-0003/1.0/S2"),
        ("2027-08-31", "SYN-EXP-0003/1.0/S7"),
        ("31/08/2027", "SYN-EXP-0003/1.0/S7"),
        ("monto de S/ 90,000", "SYN-EXP-0003/1.0/S2"),
        ("90 000 PEN", "SYN-EXP-0003/1.0/S2"),
        ("interés del 1,5 % mensual", "SYN-CRO-0003/1.0/S2"),
        ("estados financieros no auditados", "SYN-ESF-0003/1.0/S1"),
        ("solicitud sin decisión registrada", "SYN-EXP-0003/1.0/S7"),
        ("plazo máximo de capital de trabajo, versión 2.0", "SYN-POL-CRED/2.0/S3"),
    )
)

GRID: dict[str, tuple] = {
    "query_mode": ("any_term",),
    "rank_function": ("ts_rank", "ts_rank_cd"),
    "rank_normalization": (0, 1),
    "heading_weight": (1.0, 0.7, 0.4),
    "body_weight": (0.7, 0.4, 0.2),
    "exact_weight": (0.0, 0.05, 0.1, 0.2),
}


def candidates(incumbent: LexicalConfig) -> Iterator[LexicalConfig]:
    """The incumbent, the grid and, to show what it does, ``websearch`` with the incumbent."""
    yield incumbent
    values = [LexicalConfig(**dict(zip(GRID, v, strict=True))) for v in product(*GRID.values())]
    values.append(incumbent.model_copy(update={"query_mode": "websearch"}))
    yield from (v for v in values if v != incumbent)


def measure(
    conninfo: str,
    config: RetrievalConfig,
    cases: Sequence[Any],
    plan: evaluation.TemporalPlan,
) -> dict[str, Any]:
    retriever = Retriever(conninfo, config)
    context = evaluation.benchmark_context()
    today = TemporalContext(TemporalMode.CURRENT, evaluation.reference_date(), "BENCHMARK")

    def search(query: str, temporal: TemporalContext, *, probe: bool = False):
        return retriever.search(
            query,
            context=context,
            strategy=Strategy.LEXICAL,
            temporal=temporal,
            record=False,
            dates_describe_data=probe,  # the probes look for data: their dates are not of a policy
        )

    first = top = 0
    failed = []
    for query, wanted in PROBES:
        sections = [s for s, _ in search(query, today, probe=True).sections]
        first += bool(sections[:1] and sections[0] in wanted)
        if wanted & set(sections):
            top += 1
        else:
            failed.append(query)
    records = []
    for case in cases:
        outcome = search(case.user_query, plan.context_for(case.case_id))
        records.append(
            {
                "case_id": case.case_id,
                "execution_status": "OK",
                "latency_ms": outcome.trace["latency_ms"],
                **evaluation.score_case(case, outcome.ranked),
            }
        )
    summary = evaluation.summarize(cases, records)
    return {
        "lexical": config.lexical.model_dump(),
        "probes_at_1": first,
        "probes_at_5": top,
        "probes_missed_at_5": failed,
        **{name: round(summary["metrics"][name]["value"], 4) for name in evaluation.METRICS},
    }


def select(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """``results[0]`` is the incumbent. See ``RULE``."""
    best = results[0]
    for other in results[1:]:
        probes = (other["probes_at_5"], other["probes_at_1"])
        current = (best["probes_at_5"], best["probes_at_1"])
        margin = other["recall_at_5"] - best["recall_at_5"]
        if probes > current or (probes == current and margin > 1 / 11 + 1e-9):
            best = other
    return best


def calibrate(conninfo: str, config: RetrievalConfig) -> dict[str, Any]:
    cases = evaluation.load_cases("dev")
    plan = evaluation.load_temporal_plan()
    results = [
        measure(conninfo, config.model_copy(update={"lexical": lexical}), cases, plan)
        for lexical in candidates(config.lexical)
    ]
    return {
        "set": "dev",
        "normalizer_version": NORMALIZER_VERSION,
        "rule": RULE,
        "probes": [{"query": q, "expected_one_of": sorted(s)} for q, s in PROBES],
        "configurations": len(results),
        "incumbent": results[0],
        "selected": select(results),
        "results": results,
    }
