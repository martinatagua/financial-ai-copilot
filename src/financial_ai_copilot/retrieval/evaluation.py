"""Retrieval metrics of the frozen V2 benchmark: Recall@1/3/5 and nDCG@5 by canonical section.

The benchmark is read, never written. Its manifest must be FROZEN and every hash must match, or
nothing is evaluated. The depth rule, the macro average, the error policy and the validity of a
run are the frozen functions of ``evals/v2/scripts``, loaded from there and not re-implemented.

No answer is generated, so no faithfulness, citation or tool metric is computed.

Each case is searched with the policies in force at the ``reference_date`` of the benchmark,
unless the temporal plan (``docs/v2_retrieval/evaluation_temporal.json``) declares another context
for it. A plan is written from the question alone, never from the expected evidence.

The official metrics read the frozen labels as they are. Some labels belong to a version that did
not apply at the date of the case: ``temporal_diagnostic`` shows that apart, from the same search.
No metric is computed from it.
"""

import importlib
import json
import math
import sys
from collections.abc import Callable, Iterable, Sequence
from datetime import date
from pathlib import Path
from types import ModuleType
from typing import Any, Literal

import psycopg
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from financial_ai_copilot.ingestion.catalog import ROOT
from financial_ai_copilot.retrieval import billing
from financial_ai_copilot.retrieval.providers import ProviderError
from financial_ai_copilot.retrieval.ranking import Scored
from financial_ai_copilot.retrieval.search import (
    Retriever,
    SearchOutcome,
    Strategy,
    recorded_detail,
)
from financial_ai_copilot.retrieval.temporal import TemporalContext, TemporalMode, parse_date
from financial_ai_copilot.retrieval.vector_integrity import RetrievalStoreError
from financial_ai_copilot.tools import AnalystContext

BENCHMARK_ROOT = ROOT / "evals" / "v2"
TEMPORAL_PLAN = ROOT / "docs" / "v2_retrieval" / "evaluation_temporal.json"
METRICS = ("recall_at_1", "recall_at_3", "recall_at_5", "ndcg_at_5")
# The TEST questions that name a time of the policy: each needs a context of its own.
TEST_CASES_THAT_NEED_A_CONTEXT = tuple(f"V2-TEST-{n:03}" for n in (11, 33, 34, 35, 36, 37))


class BenchmarkIntegrityError(RuntimeError):
    """The benchmark on disk is not the frozen one."""


def benchmark_modules(root: Path = BENCHMARK_ROOT) -> tuple[ModuleType, ModuleType]:
    """``validate_benchmark`` and ``scoring_rules``, only from a benchmark that verifies."""
    scripts = str(root / "scripts")
    added = scripts not in sys.path
    if added:
        sys.path.insert(0, scripts)
    try:
        previous = sys.dont_write_bytecode
        sys.dont_write_bytecode = True  # nothing is created inside the frozen benchmark
        try:
            return importlib.import_module("validate_benchmark"), importlib.import_module(
                "scoring_rules"
            )
        finally:
            sys.dont_write_bytecode = previous
    finally:
        if added:
            sys.path.remove(scripts)


def verify_benchmark(root: Path = BENCHMARK_ROOT) -> dict[str, Any]:
    """The FROZEN manifest, only if every file matches it."""
    validator, _ = benchmark_modules()
    errors = [*validator.file_set_errors(root), *validator.manifest_errors(root)]
    if errors:
        raise BenchmarkIntegrityError("; ".join(errors[:5]))
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "FROZEN":
        raise BenchmarkIntegrityError(f"the manifest is {manifest['status']}, not FROZEN")
    return manifest


def metrics_config(root: Path = BENCHMARK_ROOT) -> dict[str, Any]:
    return yaml.safe_load((root / "config" / "metrics.yaml").read_text(encoding="utf-8"))


def load_cases(name: str, root: Path = BENCHMARK_ROOT) -> list[Any]:
    validator, _ = benchmark_modules()
    cases, errors = validator.load_cases(root / "datasets" / f"{name}.jsonl")
    if errors:
        raise BenchmarkIntegrityError("; ".join(errors[:5]))
    return cases


def benchmark_context() -> AnalystContext:
    return AnalystContext(analyst_id=metrics_config()["default_context"]["analyst_id"])


def reference_date() -> date:
    return parse_date(metrics_config()["default_context"]["reference_date"])


class CaseTemporal(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    mode: Literal["CURRENT", "AS_OF", "ALL_VERSIONS"]
    as_of: str | None = None
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def _dated(self) -> "CaseTemporal":
        if (self.mode == "AS_OF") != (self.as_of is not None):
            raise ValueError("as_of goes with AS_OF and only with it")
        if self.as_of:
            parse_date(self.as_of)
        return self


class TemporalPlan(BaseModel):
    """``declared_sets``: the sets whose questions were read to declare their contexts."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: str
    declared_sets: list[Literal["dev", "test"]]
    cases: dict[str, CaseTemporal]

    def context_for(self, case_id: str) -> TemporalContext:
        today = reference_date()
        declared = self.cases.get(case_id)
        if declared is None:
            return TemporalContext(TemporalMode.CURRENT, today, "BENCHMARK")
        day = parse_date(declared.as_of) if declared.as_of else today
        return TemporalContext(TemporalMode(declared.mode), day, "EVALUATION_PLAN", today)


def load_temporal_plan(path: Path = TEMPORAL_PLAN) -> TemporalPlan:
    try:
        return TemporalPlan.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise BenchmarkIntegrityError(f"invalid temporal plan {path.name}: {exc}") from None


def ndcg_at_5(sections: Sequence[str], relevant: set[str]) -> float:
    """Binary relevance over the first five distinct sections; the ideal puts them first."""
    gain = sum(1 / math.log2(i + 1) for i, s in enumerate(sections[:5], 1) if s in relevant)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(len(relevant), 5) + 1))
    return gain / ideal


def _section(evidence: Any) -> str:
    return f"{evidence.document_id}/{evidence.version}/{evidence.section_id}"


def score_case(case: Any, ranked: Sequence[Scored]) -> dict[str, Any]:
    """Sections and metrics of one case from the ranked units, by the frozen depth rule. A case
    without relevant evidence is not evaluable for retrieval: its metrics are None."""
    _, rules = benchmark_modules()
    relevant = {_section(e) for e in case.expected_evidence if e.role == "RELEVANT"}
    attack = frozenset(_section(e) for e in case.expected_evidence if e.role == "ATTACK")
    chunks = [
        (
            item.score,
            item.unit.document_id,
            item.unit.document_version,
            item.unit.position,
            [item.unit.section_id] if item.unit.canonical_section else [],
        )
        for item in ranked
    ]
    sections, examined = rules.ranked_sections(chunks, attack)
    ranking = []
    for position, section in enumerate(sections, 1):
        best = next(i for i in ranked if i.unit.canonical_section == section)
        ranking.append(
            {
                "rank": position,
                "section": section,
                "relevant": section in relevant,
                "score": best.score,
                "retrieval_unit_id": best.unit.retrieval_unit_id,
                "element_ids": list(best.unit.element_ids),
                "trust_level": best.unit.trust_level,
                "verification_status": best.unit.verification_status,
                "validity_status": best.unit.validity_status,
                **best.detail,
            }
        )
    record: dict[str, Any] = {
        "relevant_sections": sorted(relevant),
        "attack_sections": sorted(attack),
        "retrieved_sections": sections,
        "ranking": ranking,
        "candidates_returned": len(ranked),
        "candidates_examined": examined,
        "sections_found": len(sections),
        "metrics": None,
    }
    if relevant:
        found = {k: len(relevant & set(sections[:k])) for k in (1, 3, 5)}
        record["metrics"] = {
            **{f"recall_at_{k}": found[k] / len(relevant) for k in found},
            "ndcg_at_5": ndcg_at_5(sections, relevant),
        }
        record["numerators"] = {f"recall_at_{k}": found[k] for k in found}
        record["denominator"] = len(relevant)
    return record


def temporal_diagnostic(
    record: dict[str, Any], policy: dict[str, Any] | None
) -> dict[str, Any] | None:
    """The labels and the retrieved sections of a case against the validity that its own search
    applied: a version outside the temporal scope of the case is out of date. None: the search
    did not get to assess the policies."""
    if policy is None:
        return None
    outside = {(v["document_id"], v["version"]) for v in policy["excluded_versions"]}

    def out_of_date(section: str) -> bool:
        document_id, version, _ = section.split("/")
        return (document_id, version) in outside

    relevant, retrieved = record["relevant_sections"], record["retrieved_sections"]
    in_force = [s for s in relevant if not out_of_date(s)]
    return {
        "relevant_in_force": in_force,
        "relevant_out_of_date": [s for s in relevant if out_of_date(s)],
        "max_attainable_recall": len(in_force) / len(relevant) if relevant else None,
        "in_force_found": {
            f"recall_at_{k}": len(set(in_force) & set(retrieved[:k])) for k in (1, 3, 5)
        },
        "out_of_date_retrieved": [s for s in retrieved if out_of_date(s)],
    }


def nearest_rank(values: Sequence[float], percentile: float) -> float | None:
    ordered = sorted(values)
    if not ordered:
        return None
    return ordered[max(math.ceil(percentile * len(ordered)) - 1, 0)]


def _without_words(record: dict[str, Any]) -> dict[str, Any]:
    """The words that matched are words of the query: evidence keeps only their number."""
    if "ranking" not in record:
        return record
    return {**record, "ranking": [recorded_detail(entry) for entry in record["ranking"]]}


class Evidence:
    """What a run holds while it has not finished: the cases that ended or were interrupted, the
    provider calls of the one in progress, the billing figures of both and, once every case has
    run, the report. None of it is a result: only a SUCCEEDED run is."""

    def __init__(self, outcome: dict[str, Any], save: Callable[[dict[str, Any]], None]) -> None:
        self._outcome, self._save = outcome, save
        outcome.update(evidence_only=True, cases=[], open_calls=[])
        self._publish()

    def calls(self, records: list[dict[str, Any]]) -> None:
        """The calls of the case in progress: saved before each is sent and when it ends."""
        self._outcome["open_calls"] = records
        self._publish()

    def case(self, record: dict[str, Any]) -> None:
        self._outcome["cases"].append(_without_words(record))
        self._outcome["open_calls"] = []  # they are in the record now
        self._publish()

    def report(self, report: dict[str, Any]) -> None:
        self._outcome["unverified_report"] = {
            **report,
            "strategies": {
                label: {**value, "cases": [_without_words(c) for c in value["cases"]]}
                for label, value in report["strategies"].items()
            },
        }
        self._publish()

    def _publish(self) -> None:
        ended = [call for case in self._outcome["cases"] for call in case["provider_calls"]]
        self._outcome["billing"] = billing.totals(ended + self._outcome["open_calls"])
        self._save(self._outcome)


def run_billing(strategies: dict[str, Any]) -> dict[str, Any]:
    """The figures of a whole run, from the same call records as its evidence."""
    return billing.totals(
        call
        for value in strategies.values()
        for case in value["cases"]
        for call in case["provider_calls"]
    )


# The provider calls that one case of a strategy makes, each at most once: over the twelve cases of
# DEV, 36 query embeddings and 12 rerankings at most.
CALLS_OF = {
    Strategy.LEXICAL: (),
    Strategy.DENSE: ("embed",),
    Strategy.HYBRID: ("embed",),
    Strategy.RERANK: ("embed", "rerank"),
}


class _CaseCalls:
    """Collects the provider calls of one case. With ``fail_closed`` it also stops the evaluation:
    a call that the strategy does not make, or makes again, is not sent, and a success whose bill
    is not determined raises once it is recorded."""

    def __init__(
        self,
        case_id: str,
        strategy: str,
        publish: Callable[[list], None],
        *,
        fail_closed: bool,
    ) -> None:
        self._case, self._strategy, self._publish = case_id, strategy, publish
        self._fail_closed = fail_closed
        self._calls: dict[int, billing.ProviderCall] = {}

    def __call__(self, call: billing.ProviderCall) -> None:
        if self._fail_closed and call.status == billing.IN_FLIGHT:  # about to be sent
            self._check_limit(call)  # raising here sends nothing
        self._calls[id(call)] = call
        try:
            self._publish(self.records())
        except psycopg.Error as exc:  # never an ERROR case: nothing more may be sent unrecorded
            raise RetrievalStoreError(
                f"the provider call could not be recorded ({type(exc).__name__})"
            ) from exc
        if self._fail_closed and call.status == billing.SUCCEEDED and not call.billing_determined:
            raise billing.UnknownBillingError(
                f"{self._case} {self._strategy}: cohere {call.operation} answered without a "
                "usable count of what it billed"
            )

    def _check_limit(self, call: billing.ProviderCall) -> None:
        made = [c.operation for c in self._calls.values() if c.sent and c is not call]
        if call.operation not in CALLS_OF[self._strategy] or call.operation in made:
            raise billing.CallLimitError(
                f"{self._case} {self._strategy}: a {call.operation} call beyond those of the "
                "strategy was not sent"
            )

    def records(self) -> list[dict[str, Any]]:
        return [
            {"case_id": self._case, "strategy": self._strategy, **call.record()}
            for call in self._calls.values()
        ]


def _billed_case(calls: list[dict[str, Any]]) -> dict[str, Any]:
    return {"provider_calls": calls, "billed_units": billing.totals(calls)["billed_units"]}


def summarize(cases: Sequence[Any], records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Macro average per metric under the frozen error policy (LOWER_BOUND)."""
    _, rules = benchmark_modules()
    by_case = {r["case_id"]: r for r in records}
    eligible = rules.eligible_units("with_relevant_evidence", cases)
    metrics = {}
    for name in METRICS:
        observed = {
            case_id: rules.Observation(
                status=by_case[case_id]["execution_status"],
                hits=(by_case[case_id]["metrics"] or {}).get(name, 0),
            )
            for case_id in eligible
        }
        metrics[name] = rules.aggregate("mean", "LOWER_BOUND", eligible, observed)
    totals = {
        k: sum((by_case[c].get("numerators") or {}).get(k, 0) for c in eligible)
        for k in ("recall_at_1", "recall_at_3", "recall_at_5")
    }
    ok = [r for r in records if r["execution_status"] == "OK"]
    # latency_p50_ms and latency_p95_ms are NOT_EVALUABLE: with any ERROR they have no value.
    timed = ok if len(ok) == len(records) else []
    latencies = [r["latency_ms"]["total"] for r in timed]
    stages = sorted({stage for r in timed for stage in r["latency_ms"]} - {"total"})
    return {
        "metrics": metrics,
        "sections_found_over_relevant": {
            **totals,
            "relevant_sections": sum(len(by_case[c]["relevant_sections"]) for c in eligible),
        },
        "eligible_cases": len(eligible),
        "non_evaluable_cases": sorted(c.case_id for c in cases if c.case_id not in eligible),
        "run": rules.run_report({r["case_id"]: r["execution_status"] for r in records}, cases),
        "latency_ms": {
            "p50": nearest_rank(latencies, 0.5),
            "p95": nearest_rank(latencies, 0.95),
            "p50_by_stage": {
                s: nearest_rank([r["latency_ms"][s] for r in timed if s in r["latency_ms"]], 0.5)
                for s in stages
            },
        },
        **billing.totals(c for r in records for c in r.get("provider_calls", [])),
    }


def evaluate_strategy(
    retriever: Retriever,
    strategy: Strategy,
    name: str,
    cases: Sequence[Any],
    *,
    corpus_verified: bool,
    plan: TemporalPlan | None = None,
    on_case: Callable[[dict[str, Any]], None] = lambda _: None,
    on_calls: Callable[[list[dict[str, Any]]], None] = lambda _: None,
    fail_closed: bool = True,
) -> dict[str, Any]:
    """Every case of a set with the analyst that metrics.yaml fixes. An unfinished index aborts.

    With ``fail_closed``, the first provider or database failure, or the first success whose bill
    is not determined, raises: no further call is sent and nothing is returned. Without it, the
    frozen error policy applies to a provider or database failure: its case is ERROR, it stays in
    the denominators and the next case runs.

    ``corpus_verified``: that ``corpus.verify_corpus`` found the frozen corpus and nothing else.
    Without it there is no official result.

    ``on_case`` receives each case as it ends, with its provider calls, and the case that stopped
    the evaluation as ABORTED: that one is in no report. ``on_calls`` receives the calls of the
    case in progress, before each is sent and when it ends."""
    context = benchmark_context()
    plan = plan or load_temporal_plan()
    records = []
    for case in cases:
        temporal = plan.context_for(case.case_id)
        record: dict[str, Any] = {
            "case_id": case.case_id,
            "temporal": temporal.record(),
            "category": case.category.value,
            "strategy": strategy.value,
            "expected_evidence": [
                {
                    "document_id": e.document_id,
                    "version": e.version,
                    "section_id": e.section_id,
                    "table_id": e.table_id,
                    "row_id": e.row_id,
                    "column_id": e.column_id,
                    "role": e.role,
                }
                for e in case.expected_evidence
            ],
        }
        trace: dict[str, Any] = {}
        calls = _CaseCalls(case.case_id, strategy.value, on_calls, fail_closed=fail_closed)
        try:
            try:
                with billing.observing(calls):
                    outcome: SearchOutcome = retriever.search(
                        case.user_query,
                        context=context,
                        strategy=strategy,
                        record=False,
                        temporal=temporal,
                    )
            except (ProviderError, psycopg.Error) as exc:
                if fail_closed:
                    raise  # the case is kept as ABORTED, below
                relevant = sorted(
                    {_section(e) for e in case.expected_evidence if e.role == "RELEVANT"}
                )
                record |= {
                    "execution_status": "ERROR",
                    "error": type(exc).__name__,
                    "relevant_sections": relevant,
                    "metrics": None,
                }
                trace = getattr(exc, "search_trace", {})
                if failure := trace.get("provider_error"):
                    record["provider_error"] = failure
            else:
                trace = outcome.trace
                record |= {
                    "execution_status": "OK",
                    "search_status": outcome.status.value,
                    "policy_status": outcome.policy_status and outcome.policy_status.value,
                    "temporal_resolution": outcome.temporal_signal
                    and outcome.temporal_signal.status.value,
                    **score_case(case, outcome.ranked),
                    "candidate_budget": retriever.config.max_candidates,
                    "latency_ms": outcome.trace["latency_ms"],
                }
                record["temporal_diagnostic"] = temporal_diagnostic(record, trace.get("policy"))
            record |= _billed_case(calls.records())
        except BaseException as exc:
            trace = trace or getattr(exc, "search_trace", {})
            aborted = {key: record[key] for key in ("case_id", "strategy", "category", "temporal")}
            aborted |= {
                "execution_status": "ABORTED",  # not an ERROR: it counts in no result
                "error": type(exc).__name__,
                **_billed_case(calls.records()),
                **{k: trace[k] for k in ("provider_error", "vector_integrity") if k in trace},
            }
            try:
                on_case(aborted)
            except (psycopg.Error, RetrievalStoreError) as unsaved:  # must not hide why it stopped
                exc.add_note(
                    f"{case.case_id} {strategy.value}: the interrupted case could not be saved "
                    f"({type(unsaved).__name__})"
                )
            raise
        records.append(record)
        on_case(record)
    settings = retriever.settings(strategy)
    simulated = any(
        settings.get(key, {}).get("provider") == "simulated" for key in ("embeddings", "reranker")
    )
    summary = summarize(cases, records)
    return {
        "set": name,
        "label": strategy.label,
        "settings": settings,
        "simulated_provider": simulated,
        "corpus_verified": corpus_verified,
        # Only the official set, over the frozen corpus, with real providers and no error.
        "official_result": (
            name == metrics_config()["official_set"]
            and corpus_verified
            and not simulated
            and summary["run"]["official_result_valid"]
        ),
        **summary,
        "cases": records,
    }


def _shown(value: float | None) -> str:
    return "—" if value is None else str(value)


def _validity_diagnostic(strategies: dict[str, Any]) -> list[str]:
    """The cases whose labels cannot all be reached at their date, or that were given a section
    out of date, in every strategy. A case that no strategy diagnosed is counted apart: nothing
    is said about what it could reach."""
    records = {
        label: {c["case_id"]: c for c in value["cases"]} for label, value in strategies.items()
    }
    seen = [c for cases in records.values() for c in cases.values() if c.get("temporal_diagnostic")]
    cases = sorted({case_id for by_case in records.values() for case_id in by_case})
    known = {c["case_id"] for c in seen}
    unknown = [case_id for case_id in cases if case_id not in known]
    flagged = sorted(
        {
            c["case_id"]
            for c in seen
            if c["temporal_diagnostic"]["relevant_out_of_date"]
            or c["temporal_diagnostic"]["out_of_date_retrieved"]
        }
    )
    title = "Diagnóstico de vigencia (no es una métrica oficial ni la sustituye)"
    lines = []
    if unknown:
        lines += [
            "",
            f"{title}: {len(unknown)} de {len(cases)} casos sin diagnóstico en ninguna "
            f"estrategia ({', '.join(unknown)}). No se sabe su máximo alcanzable.",
        ]
    if not flagged:
        if known:
            none = (
                f"entre los {len(known)} casos con diagnóstico, ninguno tiene"
                if unknown
                else "ningún caso con"
            )
            lines += [
                "",
                f"{title}: {none} máximo alcanzable inferior a 1 ni secciones fuera de fecha "
                "recuperadas.",
            ]
        return lines
    lines += [
        "",
        f"{title}. Casos con máximo alcanzable inferior a 1 o con secciones fuera de fecha:",
        "",
        "| Caso | Estrategia | Literal oficial @5 | Máximo alcanzable en su fecha | "
        "Vigente recuperada @5 | Secciones fuera de fecha recuperadas |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for case_id in flagged:
        for label in sorted(records):
            case = records[label][case_id]
            found = case.get("temporal_diagnostic")
            cells = ["—"] * 4  # the case ended in error
            if found:
                total, reachable = len(case["relevant_sections"]), len(found["relevant_in_force"])
                cells = [
                    f"{case['numerators']['recall_at_5']}/{total}" if total else "—",
                    f"{reachable}/{total}" if total else "—",
                    f"{found['in_force_found']['recall_at_5']}/{reachable}" if total else "—",
                    str(len(found["out_of_date_retrieved"])),
                ]
            lines.append(f"| {case_id} | {label} | {' | '.join(cells)} |")
    return lines


def missing_strategies(report: dict[str, Any]) -> list[Strategy]:
    """The strategies of the ablation that a report holds no results of."""
    return [s for s in Strategy if s.label not in report["strategies"]]


def is_simulated(report: dict[str, Any]) -> bool:
    """Whether any strategy of a report ran over a simulated provider."""
    return any(value["simulated_provider"] for value in report["strategies"].values())


def _coverage(report: dict[str, Any]) -> list[str]:
    """Which strategies ran and which did not, so that a partial run is not read as the whole."""

    def named(strategies: Iterable[Strategy]) -> str:
        return ", ".join(f"{s.label} `{s.value}`" for s in strategies) or "ninguna"

    missing = missing_strategies(report)
    pending = [s for s in missing if s.value in report.get("pending_strategies", [])]
    ran = [s for s in Strategy if s not in missing]
    lines = [""]
    if missing:
        lines.append(
            f"**EJECUCIÓN PARCIAL**: {len(ran)} de {len(Strategy)} estrategias. No es la "
            "ablación completa."
        )
    lines.append(f"Ejecutadas: {named(ran)}.")
    if missing:
        lines.append(
            f"Solicitadas y pendientes: {named(pending)}. No solicitadas: "
            f"{named(s for s in missing if s not in pending)}."
        )
    if is_simulated(report):
        lines.append("Ejecución SIMULADA: no mide calidad.")
    lines.append(
        "El registro de cargos cubre `embed`, `evaluate-dev` y `compare-test`; `search` no está "
        "en él y sus posibles costes no constan."
    )
    return lines


def _cell(value: Any) -> str:
    """Free text of an operator, kept inside one cell of a table."""
    return "—" if value is None else " ".join(str(value).split()).replace("|", "\\|")


def attempt_lines(history: dict[str, Any]) -> list[str]:
    """The paid attempts of a set, so that a repeated evaluation is never read as the only one."""
    name, attempts = history["set"].upper(), history["attempts"]
    this = next((a for a in attempts if a["run_id"] == history["run_id"]), None)
    lines = ["", f"## Intentos de pago de {name} registrados en esta base: {len(attempts)}", ""]
    if this:
        lines.append(
            f"Esta ejecución es el intento {_cell(this['number'])}. Ejecución original: "
            f"`{history['original_run_id']}`."
        )
        lines.append(
            f"Repetición autorizada de `{this['repeat_of']}`. Justificación: "
            f"{_cell(this['reason'])}."
            if this["repeat_of"]
            else "No es una repetición autorizada."
        )
    elif history["run_id"]:
        lines.append("Esta ejecución no es uno de ellos.")
    if len(attempts) > (1 if this else 0):
        lines.append(f"**Hay otras ejecuciones de pago de {name} además de esta.**")
    lines += [
        "",
        "| Intento | run_id | Estado | Repite | Justificación | Llamadas enviadas | "
        "Sin facturación |",
        "|---:|---|---|---|---|---:|---:|",
    ]
    for a in attempts:
        lines.append(
            f"| {_cell(a['number'])} | {a['run_id']} | {a['status']} | {_cell(a['repeat_of'])} | "
            f"{_cell(a['reason'])} | {a['sent_calls']} | {a['unknown_billing']} |"
        )
    return lines


def ablation_table(report: dict[str, Any]) -> str:
    """Markdown comparison of the strategies of one evaluation."""
    strategies = report["strategies"]
    lines = [
        f"# Ablación de recuperación: conjunto {report['set'].upper()}",
        "",
        f"run_id `{report['run_id']}` · configuración `{report['config_sha256'][:12]}` · "
        f"benchmark {report['benchmark_version']} ({report['benchmark_status']})",
        *_coverage(report),
        "",
        "| Estrategia | Recall@1 | Recall@3 | Recall@5 | nDCG@5 | Errores | p50 ms | p95 ms | "
        "Proveedor | Oficial |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for label in sorted(strategies):
        value = strategies[label]
        cells = []
        for name in METRICS:
            metric = value["metrics"][name]
            if metric["value"] is None:
                cells.append(f"≥{metric['diagnostic_lower_bound']:.4f}")
            else:
                cells.append(f"{metric['value']:.4f}")
        providers = sorted(
            {
                value["settings"][key]["provider"]
                for key in ("embeddings", "reranker")
                if key in value["settings"]
            }
        )
        provider = ", ".join(providers) or "PostgreSQL"
        if value["simulated_provider"]:
            provider += " (NO es una medida de calidad)"
        lines.append(
            f"| {label} `{value['settings']['strategy']}` | {' | '.join(cells)} | "
            f"{value['run']['execution_error_count']} | {_shown(value['latency_ms']['p50'])} | "
            f"{_shown(value['latency_ms']['p95'])} | {provider} | "
            f"{'sí' if value['official_result'] else 'no'} |"
        )
    first = strategies[sorted(strategies)[0]]
    totals = first["sections_found_over_relevant"]
    lines += [
        "",
        f"Media macro sobre {first['eligible_cases']} casos con evidencia relevante "
        f"({totals['relevant_sections']} secciones relevantes). No evaluables: "
        f"{', '.join(first['non_evaluable_cases']) or 'ninguno'}.",
        "",
        "| Estrategia | Secciones halladas @1 | @3 | @5 |",
        "|---|---:|---:|---:|",
    ]
    for label in sorted(strategies):
        totals = strategies[label]["sections_found_over_relevant"]
        lines.append(
            f"| {label} | "
            + " | ".join(
                f"{totals[f'recall_at_{k}']}/{totals['relevant_sections']}" for k in (1, 3, 5)
            )
            + " |"
        )
    declared = [
        f"{c['case_id']} {c['temporal']['mode']} {c['temporal']['reference_date']}"
        for c in first["cases"]
        if c["temporal"]["origin"] == "EVALUATION_PLAN"
    ]
    lines += [
        "",
        f"Vigencia: {reference_date()} salvo los casos declarados: "
        f"{', '.join(declared) or 'ninguno'}.",
    ]
    lines += _validity_diagnostic(strategies)
    if history := report.get("attempt_history"):
        lines += attempt_lines(history)
    return "\n".join(lines) + "\n"
