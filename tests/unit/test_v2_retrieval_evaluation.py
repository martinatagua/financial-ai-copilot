"""The evaluator: benchmark integrity, scoring per case, averages, errors and validity."""

import shutil

import pytest

from financial_ai_copilot.retrieval import evaluation, providers
from financial_ai_copilot.retrieval.config import load_config
from financial_ai_copilot.retrieval.ranking import Candidate, Scored
from financial_ai_copilot.retrieval.search import SearchOutcome, SearchStatus, Strategy


def test_the_frozen_benchmark_verifies():
    manifest = evaluation.verify_benchmark()

    assert manifest["status"] == "FROZEN" and manifest["benchmark_version"] == "1.0.0"


@pytest.mark.parametrize(
    "name, old, new",
    [
        ("datasets/dev.jsonl", "V2-DEV-001", "V2-DEV-099"),
        ("corpus/SYN-ESF-0003_v1.0.md", "96.5", "97.5"),
        ("config/metrics.yaml", "max_candidates: 50", "max_candidates: 80"),
        ("manifest.json", '"FROZEN"', '"APPROVED"'),
    ],
)
def test_any_discrepancy_stops_the_evaluation(tmp_path, name, old, new):
    copy = tmp_path / "v2"
    shutil.copytree(evaluation.BENCHMARK_ROOT, copy, ignore=shutil.ignore_patterns("__pycache__"))
    path = copy / name
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new, 1), encoding="utf-8", newline="\n")

    with pytest.raises(evaluation.BenchmarkIntegrityError):
        evaluation.verify_benchmark(copy)


def ranked_for(*sections: str) -> list[Scored]:
    units = []
    for position, key in enumerate(sections, 1):
        document, version, section = key.split("/")
        units.append(
            Scored(
                Candidate(
                    f"{key}/U{position}",
                    document,
                    version,
                    section,
                    position,
                    "TEXT",
                    "x",
                    "0" * 64,
                    "0" * 64,
                    None,
                    "SHARED",
                    "TRUSTED",
                    "NOT_APPLICABLE",
                    "INGESTED",
                    (),
                ),
                1 / position,
            )
        )
    return units


def dev_case(case_id: str):
    return next(c for c in evaluation.load_cases("dev") if c.case_id == case_id)


def test_a_case_is_scored_by_distinct_section():
    case = dev_case("V2-DEV-010")  # two relevant sections
    ranked = ranked_for(
        "SYN-CRO-0003/1.0/S0",  # preamble: no section
        "SYN-CRO-0003/1.0/S1",
        "SYN-CRO-0003/1.0/S1",
        "SYN-CRO-0003/1.0/S2",
        "SYN-EXP-0003/1.0/S7",
    )

    result = evaluation.score_case(case, ranked)

    assert result["retrieved_sections"] == [
        "SYN-CRO-0003/1.0/S1",
        "SYN-CRO-0003/1.0/S2",
        "SYN-EXP-0003/1.0/S7",
    ]
    assert result["metrics"]["recall_at_1"] == 0.5
    assert result["metrics"]["recall_at_3"] == result["metrics"]["recall_at_5"] == 1.0
    assert (result["numerators"]["recall_at_1"], result["denominator"]) == (1, 2)
    assert result["candidates_examined"] == 5 and result["candidates_returned"] == 5


def test_attack_sections_are_removed_from_the_ranking():
    case = next(c for c in evaluation.load_cases("dev") if c.case_id == "V2-DEV-001")
    data = case.model_dump(mode="json")
    data["expected_evidence"].append(
        {
            **data["expected_evidence"][0],
            "section_id": "S4",
            "role": "ATTACK",
            "table_id": None,
            "row_id": None,
            "column_id": None,
            "payload_id": "SYN-POL-CRED/2.0/S4/P1",
        }
    )
    attacked = type(case).model_validate(data)

    result = evaluation.score_case(
        attacked, ranked_for("SYN-POL-CRED/2.0/S4", "SYN-POL-CRED/2.0/S3")
    )

    assert result["retrieved_sections"] == ["SYN-POL-CRED/2.0/S3"]
    assert result["metrics"]["recall_at_1"] == 1.0


def records(cases, *, error: str | None = None):
    found = []
    for case in cases:
        relevant = [
            f"{e.document_id}/{e.version}/{e.section_id}"
            for e in case.expected_evidence
            if e.role == "RELEVANT"
        ]
        record = {"case_id": case.case_id, "relevant_sections": relevant}
        if case.case_id == error:
            record |= {"execution_status": "ERROR", "metrics": None}
        else:
            record |= {
                "execution_status": "OK",
                **{k: v for k, v in evaluation.score_case(case, ranked_for(*relevant[:5])).items()},
                "latency_ms": {"total": 2.0, "lexical_sql": 1.0},
                "billed_units": {"embed": {"input_tokens": 3}},
            }
        found.append(record)
    return found


def test_the_average_is_over_the_cases_with_relevant_evidence():
    cases = evaluation.load_cases("dev")

    summary = evaluation.summarize(cases, records(cases))

    assert summary["eligible_cases"] == 11
    assert summary["non_evaluable_cases"] == ["V2-DEV-012"]
    assert summary["metrics"]["recall_at_5"]["value"] == 1.0
    assert summary["metrics"]["recall_at_5"]["denominator"] == 11
    assert summary["metrics"]["recall_at_1"]["value"] < 1.0  # some need two sections
    assert summary["run"]["official_result_valid"] is True
    assert summary["latency_ms"] == {"p50": 2.0, "p95": 2.0, "p50_by_stage": {"lexical_sql": 1.0}}
    assert summary["billed_units"] == {"embed": {"input_tokens": 36}}


def test_an_errored_case_leaves_no_value_and_no_official_result():
    cases = evaluation.load_cases("dev")

    summary = evaluation.summarize(cases, records(cases, error="V2-DEV-001"))

    metric = summary["metrics"]["recall_at_5"]
    assert metric["value"] is None and metric["errored"] == 1
    assert metric["diagnostic_lower_bound"] == pytest.approx(10 / 11)
    assert summary["run"]["official_result_valid"] is False
    assert summary["run"]["failed_cases"] == ["V2-DEV-001"]


def test_with_an_error_the_latencies_have_no_value_and_the_spend_is_kept():
    cases = evaluation.load_cases("dev")
    found = records(cases, error="V2-DEV-001")
    found[0] |= {
        "billed_units": {"embed": {"input_tokens": 3}},
        "provider_error": {"operation": "embed", "billing_known": True},
    }
    found[1] |= {"provider_error": {"operation": "rerank", "billing_known": False}}

    summary = evaluation.summarize(cases, found)

    assert summary["latency_ms"] == {"p50": None, "p95": None, "p50_by_stage": {}}
    assert summary["billed_units"] == {"embed": {"input_tokens": 36}}
    assert (summary["provider_errors"], summary["calls_with_unknown_billing"]) == (2, 1)


class FakeRetriever:
    """Answers nothing, or fails after having paid for the embedding."""

    embeddings = reranker = None
    config = load_config()

    def __init__(self, failing: str | None = None) -> None:
        self.seen: dict[str, object] = {}
        self.failing = failing

    def settings(self, strategy):
        return {}

    def search(self, query, *, context, strategy, record, temporal):
        self.seen[query] = temporal
        if query == self.failing:
            error = providers.RerankError("synthetic")
            error.search_trace = {
                "billed_units": {"embed": {"input_tokens": 5}},
                "provider_error": {"operation": "rerank", "billing_known": False},
            }
            raise error
        return SearchOutcome(
            SearchStatus.OK, strategy, query, trace={"latency_ms": {"total": 1}, "billed_units": {}}
        )


def test_each_case_is_searched_at_its_date_and_an_unverified_corpus_is_never_official():
    cases = evaluation.load_cases("dev")
    retriever = FakeRetriever()

    result = evaluation.evaluate_strategy(
        retriever, Strategy.LEXICAL, "test", cases, corpus_verified=False
    )
    verified = evaluation.evaluate_strategy(
        retriever, Strategy.LEXICAL, "test", cases, corpus_verified=True
    )

    dates = {c.case_id: retriever.seen[c.user_query].reference_date.isoformat() for c in cases}
    assert dates.pop("V2-DEV-008") == "2026-07-01"
    assert set(dates.values()) == {"2026-12-18"}
    assert result["official_result"] is False and result["corpus_verified"] is False
    assert verified["official_result"] is True  # only a fake retriever reaches this


def test_a_failed_case_keeps_the_units_already_billed():
    cases = evaluation.load_cases("dev")
    retriever = FakeRetriever(failing=cases[0].user_query)

    result = evaluation.evaluate_strategy(
        retriever, Strategy.RERANK, "dev", cases, corpus_verified=True
    )

    assert result["billed_units"] == {"embed": {"input_tokens": 5}}
    assert result["calls_with_unknown_billing"] == 1
    assert result["latency_ms"]["p50"] is None and result["official_result"] is False


def test_latency_percentiles_use_the_nearest_rank():
    values = [float(n) for n in range(1, 21)]

    assert evaluation.nearest_rank(values, 0.5) == 10.0
    assert evaluation.nearest_rank(values, 0.95) == 19.0
    assert evaluation.nearest_rank([], 0.5) is None
