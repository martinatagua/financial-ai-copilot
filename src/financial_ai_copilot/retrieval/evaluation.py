"""Retrieval metrics of the frozen V2 benchmark: Recall@1/3/5 and nDCG@5 by canonical section.

The benchmark is read, never written. Its manifest must be FROZEN and every hash must match, or
nothing is evaluated. The depth rule, the macro average, the error policy and the validity of a
run are the frozen functions of ``evals/v2/scripts``, loaded from there and not re-implemented.

No answer is generated, so no faithfulness, citation or tool metric is computed.

Each case is searched with the policies in force at the ``reference_date`` of the benchmark,
unless the temporal plan (``docs/v2_retrieval/evaluation_temporal.json``) declares another context
for it. A plan is written from the question alone, never from the expected evidence.
"""

import importlib
import json
import math
import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from types import ModuleType
from typing import Any, Literal

import psycopg
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from financial_ai_copilot.ingestion.catalog import ROOT
from financial_ai_copilot.retrieval.providers import ProviderError
from financial_ai_copilot.retrieval.ranking import Scored
from financial_ai_copilot.retrieval.search import Retriever, SearchOutcome, Strategy
from financial_ai_copilot.retrieval.temporal import TemporalContext, TemporalMode, parse_date
from financial_ai_copilot.tools import AnalystContext

BENCHMARK_ROOT = ROOT / "evals" / "v2"
TEMPORAL_PLAN = ROOT / "docs" / "v2_retrieval" / "evaluation_temporal.json"
METRICS = ("recall_at_1", "recall_at_3", "recall_at_5", "ndcg_at_5")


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


def nearest_rank(values: Sequence[float], percentile: float) -> float | None:
    ordered = sorted(values)
    if not ordered:
        return None
    return ordered[max(math.ceil(percentile * len(ordered)) - 1, 0)]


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
    billed: dict[str, dict[str, float]] = {}
    for record in records:
        for operation, units in record.get("billed_units", {}).items():
            for unit, value in units.items():
                totals_of = billed.setdefault(operation, {})
                totals_of[unit] = totals_of.get(unit, 0) + value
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
        "billed_units": billed,
        "provider_errors": sum("provider_error" in r for r in records),
        "calls_with_unknown_billing": sum(
            not r.get("provider_error", {}).get("billing_known", True) for r in records
        ),
    }


def evaluate_strategy(
    retriever: Retriever,
    strategy: Strategy,
    name: str,
    cases: Sequence[Any],
    *,
    corpus_verified: bool,
    plan: TemporalPlan | None = None,
) -> dict[str, Any]:
    """Every case of a set with the analyst that metrics.yaml fixes. An unfinished index aborts;
    a provider or database failure marks its case ERROR and it stays in the denominators.

    ``corpus_verified``: that ``corpus.verify_corpus`` found the frozen corpus and nothing else.
    Without it there is no official result."""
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
        try:
            outcome: SearchOutcome = retriever.search(
                case.user_query,
                context=context,
                strategy=strategy,
                record=False,
                temporal=temporal,
            )
        except (ProviderError, psycopg.Error) as exc:
            relevant = sorted({_section(e) for e in case.expected_evidence if e.role == "RELEVANT"})
            record |= {
                "execution_status": "ERROR",
                "error": type(exc).__name__,
                "relevant_sections": relevant,
                "metrics": None,
            }
            trace = getattr(exc, "search_trace", {})
            record["billed_units"] = trace.get("billed_units", {})
            if failure := trace.get("provider_error"):
                record["provider_error"] = failure
        else:
            record |= {
                "execution_status": "OK",
                "search_status": outcome.status.value,
                "policy_status": outcome.policy_status and outcome.policy_status.value,
                "temporal_resolution": outcome.temporal_signal
                and outcome.temporal_signal.status.value,
                **score_case(case, outcome.ranked),
                "candidate_budget": retriever.config.max_candidates,
                "latency_ms": outcome.trace["latency_ms"],
                "billed_units": outcome.trace["billed_units"],
            }
        records.append(record)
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


def ablation_table(report: dict[str, Any]) -> str:
    """Markdown comparison of the strategies of one evaluation."""
    strategies = report["strategies"]
    lines = [
        f"# Ablación de recuperación: conjunto {report['set'].upper()}",
        "",
        f"run_id `{report['run_id']}` · configuración `{report['config_sha256'][:12]}` · "
        f"benchmark {report['benchmark_version']} ({report['benchmark_status']})",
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
    return "\n".join(lines) + "\n"
