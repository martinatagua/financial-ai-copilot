"""The evaluator: benchmark integrity, scoring per case, averages, errors and validity."""

import json
import shutil
from contextlib import nullcontext
from datetime import date
from types import SimpleNamespace

import pytest

from financial_ai_copilot.retrieval import __main__ as cli
from financial_ai_copilot.retrieval import (
    billing,
    corpus,
    evaluation,
    fingerprint,
    providers,
    store,
)
from financial_ai_copilot.retrieval.config import ConfigError, load_config
from financial_ai_copilot.retrieval.ranking import Candidate, Scored
from financial_ai_copilot.retrieval.search import SearchOutcome, SearchStatus, Strategy
from financial_ai_copilot.retrieval.temporal import PolicyVersion, assess_policies
from v2_retrieval_support import CohereDouble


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


def provider_call(operation, units=None, *, status=billing.SUCCEEDED):
    return billing.ProviderCall(operation, status, sent=True, billed_units=units or {}).record()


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
                "provider_calls": [provider_call("embed", {"input_tokens": 3})],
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
        "provider_calls": [provider_call("embed", {"input_tokens": 3}, status=billing.FAILED)]
    }
    found[1]["provider_calls"].append(provider_call("rerank", status=billing.FAILED))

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
            with billing.provider_call("embed") as call:
                call.send()
                call.answered({"input_tokens": 5})
            with billing.provider_call("rerank") as call:
                call.send()
                raise providers.RerankError("synthetic")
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

    result = evaluation.evaluate_strategy(  # the frozen error policy: TEST
        retriever, Strategy.RERANK, "dev", cases, corpus_verified=True, fail_closed=False
    )

    assert result["billed_units"] == {"embed": {"input_tokens": 5}}
    assert result["calls_with_unknown_billing"] == 1
    assert result["latency_ms"]["p50"] is None and result["official_result"] is False


def test_latency_percentiles_use_the_nearest_rank():
    values = [float(n) for n in range(1, 21)]

    assert evaluation.nearest_rank(values, 0.5) == 10.0
    assert evaluation.nearest_rank(values, 0.95) == 19.0
    assert evaluation.nearest_rank([], 0.5) is None


# --------------------------------------------------------------------------- validity diagnostic

POLICIES = [
    PolicyVersion("SYN-POL-CRED", "1.0", date(2026, 2, 1), date(2026, 10, 31)),
    PolicyVersion("SYN-POL-CRED", "2.0", date(2026, 11, 1), None),
]


def validity_at(case_id: str) -> dict:
    """The policy assessment that the search of a case records, at the date of its plan."""
    temporal = evaluation.load_temporal_plan().context_for(case_id)
    return assess_policies(POLICIES, temporal).record()


def diagnosed(case_id: str, *sections: str) -> tuple[dict, dict]:
    name = case_id.split("-")[1].lower()
    case = next(c for c in evaluation.load_cases(name) if c.case_id == case_id)
    scored = evaluation.score_case(case, ranked_for(*sections))
    return scored, evaluation.temporal_diagnostic(scored, validity_at(case_id))


def test_the_historical_case_is_read_in_its_four_dimensions():
    scored, found = diagnosed("V2-DEV-008", "SYN-VIS-0003/1.0/S1", "SYN-EXP-0003/1.0/S7")

    assert (scored["numerators"]["recall_at_5"], scored["denominator"]) == (0, 3)  # official
    assert found["max_attainable_recall"] == pytest.approx(2 / 3)
    assert found["relevant_out_of_date"] == ["SYN-POL-CRED/2.0/S2"]
    assert (found["in_force_found"]["recall_at_5"], len(found["relevant_in_force"])) == (0, 2)
    assert found["out_of_date_retrieved"] == []


@pytest.mark.parametrize(
    "case_id, current, later",
    [("V2-TEST-033", "S3", "S2"), ("V2-TEST-037", "S6", "S2")],
)
def test_the_diagnostic_applies_to_the_other_dated_cases(case_id, current, later):
    """Labels and dates only: no query of TEST is run. The ranking is made up, and holds a
    section that the validity filter would not return, to see it counted."""
    scored, found = diagnosed(case_id, f"SYN-POL-CRED/1.0/{current}", f"SYN-POL-CRED/2.0/{later}")

    assert (scored["numerators"]["recall_at_5"], scored["denominator"]) == (2, 3)
    assert found["max_attainable_recall"] == pytest.approx(2 / 3)
    assert found["in_force_found"] == {"recall_at_1": 1, "recall_at_3": 1, "recall_at_5": 1}
    assert found["out_of_date_retrieved"] == [f"SYN-POL-CRED/2.0/{later}"]


def test_every_label_is_reachable_when_all_versions_are_searched():
    _, found = diagnosed("V2-TEST-034")

    assert found["max_attainable_recall"] == 1.0 and found["relevant_out_of_date"] == []
    assert evaluation.temporal_diagnostic({}, None) is None  # no assessment, no diagnostic


class AssessingRetriever(FakeRetriever):
    """Finds nothing and records the validity of the policies, as a search does."""

    searches = 0

    def settings(self, strategy):
        return {"strategy": strategy.value}

    def search(self, query, *, context, strategy, record, temporal):
        self.searches += 1
        trace = {
            "latency_ms": {"total": 1},
            "billed_units": {},
            "policy": assess_policies(POLICIES, temporal).record(),
        }
        return SearchOutcome(SearchStatus.OK, strategy, query, trace=trace)


def table_of(**strategies) -> str:
    report = {
        "run_id": "r",
        "set": "dev",
        "config_sha256": "0" * 64,
        "benchmark_version": "1.0.0",
        "benchmark_status": "FROZEN",
        "strategies": strategies,
    }
    return evaluation.ablation_table(report)


def test_the_report_shows_the_diagnostic_apart_from_one_search_per_case():
    cases = evaluation.load_cases("dev")
    retriever = AssessingRetriever()

    result = evaluation.evaluate_strategy(
        retriever, Strategy.LEXICAL, "dev", cases, corpus_verified=True
    )
    shown = table_of(A=result)

    assert retriever.searches == len(cases)
    official = evaluation.summarize(cases, result["cases"])["metrics"]
    assert result["metrics"] == official and official["recall_at_5"]["value"] == 0.0
    assert "no es una métrica oficial ni la sustituye" in shown
    rows = [line for line in shown.splitlines() if line.startswith("| V2-")]
    assert rows == ["| V2-DEV-008 | A | 0/3 | 2/3 | 0/2 | 0 |"]
    for case in result["cases"]:  # a report written before there was a diagnostic
        del case["temporal_diagnostic"]
    assert "12 de 12 casos sin diagnóstico" in table_of(A=result)
    assert "ningún caso con" not in table_of(A=result)


class FailingRetriever(AssessingRetriever):
    """Fails for the given queries, before any policy is assessed."""

    def __init__(self, queries) -> None:
        super().__init__()
        self.queries = set(queries)

    def search(self, query, **given):
        if query in self.queries:
            raise providers.RerankError("synthetic")
        return super().search(query, **given)


def evaluated(cases, *failing: str) -> dict:
    queries = [c.user_query for c in cases if c.case_id in failing]
    return evaluation.evaluate_strategy(
        FailingRetriever(queries),
        Strategy.LEXICAL,
        "dev",
        cases,
        corpus_verified=True,
        fail_closed=False,  # the frozen error policy: TEST
    )


def test_a_case_that_failed_everywhere_is_not_said_to_reach_everything():
    cases = evaluation.load_cases("dev")
    failed = evaluated(cases, "V2-DEV-008")

    shown = table_of(A=failed, B=failed)

    assert "1 de 12 casos sin diagnóstico en ninguna estrategia (V2-DEV-008)" in shown
    assert "No se sabe su máximo alcanzable" in shown
    assert "entre los 11 casos con diagnóstico, ninguno tiene máximo alcanzable" in shown
    assert "ningún caso con" not in shown and "| V2-" not in shown  # and no value is made up
    record = next(c for c in failed["cases"] if c["case_id"] == "V2-DEV-008")
    assert "temporal_diagnostic" not in record and record["metrics"] is None
    assert failed["metrics"] == evaluation.summarize(cases, failed["cases"])["metrics"]
    assert failed["metrics"]["recall_at_5"]["errored"] == 1


def test_an_evaluation_where_every_case_failed_claims_nothing_about_validity():
    cases = evaluation.load_cases("dev")

    shown = table_of(A=evaluated(cases, *[c.case_id for c in cases]))

    assert "12 de 12 casos sin diagnóstico" in shown
    assert "ninguno tiene" not in shown and "ningún caso con" not in shown


def test_a_case_that_failed_in_one_strategy_keeps_what_another_one_diagnosed():
    cases = evaluation.load_cases("dev")

    shown = table_of(A=evaluated(cases), B=evaluated(cases, "V2-DEV-008"))

    assert "| V2-DEV-008 | A | 0/3 | 2/3 | 0/2 | 0 |" in shown
    assert "| V2-DEV-008 | B | — | — | — | — |" in shown
    assert "sin diagnóstico" not in shown


# --------------------------------------------------------------------------- the gate of TEST


class ReachedError(Exception):
    """The command got to the database: the plan did not stop it."""


@pytest.fixture
def gate(monkeypatch, tmp_path):
    """``compare-test`` over a changed copy of the plan. Nothing it loads or sends is real."""
    double, loaded = CohereDouble(), []
    client, read = double.client(), evaluation.load_temporal_plan

    def connect():
        raise ReachedError

    monkeypatch.setattr(providers, "cohere_client", lambda **_: client)
    monkeypatch.setattr(evaluation, "load_cases", lambda name: loaded.append(name) or [])
    monkeypatch.setattr(cli, "_connect", connect)
    monkeypatch.setattr(cli, "conninfo_from_env", lambda: "")

    def run(change=lambda plan: None):
        plan = json.loads(evaluation.TEMPORAL_PLAN.read_text(encoding="utf-8"))
        change(plan)
        path = tmp_path / "plan.json"
        path.write_text(json.dumps(plan), encoding="utf-8")
        monkeypatch.setattr(evaluation, "load_temporal_plan", lambda: read(path))
        return cli.main(["compare-test", "--allow-paid-api", "--allow-synthetic-data-egress"])

    run.double, run.loaded = double, loaded
    return run


def test_a_declared_and_complete_plan_passes_the_gate(gate):
    with pytest.raises(ReachedError):
        gate()

    assert gate.double.requests == [] and gate.loaded == []


# Written out: a case that leaves the constant must not leave these tests with it.
NEEDING_A_CONTEXT = [
    "V2-TEST-011",
    "V2-TEST-033",
    "V2-TEST-034",
    "V2-TEST-035",
    "V2-TEST-036",
    "V2-TEST-037",
]


def test_the_cases_that_need_a_context_are_these_six():
    assert sorted(evaluation.TEST_CASES_THAT_NEED_A_CONTEXT) == NEEDING_A_CONTEXT


@pytest.mark.parametrize("case_id", NEEDING_A_CONTEXT)
def test_without_any_one_of_its_contexts_test_is_not_run(gate, capsys, case_id):
    assert gate(lambda plan: plan["cases"].pop(case_id)) == 1  # not even a connection

    assert case_id in capsys.readouterr().err
    assert gate.loaded == [] and gate.double.requests == []


def test_the_missing_cases_are_all_named(gate, capsys):
    def change(plan):
        del plan["cases"]["V2-TEST-011"], plan["cases"]["V2-TEST-037"]

    assert gate(change) == 1

    assert "V2-TEST-011, V2-TEST-037" in capsys.readouterr().err


@pytest.mark.parametrize(
    "case_id, change",
    [
        ("V2-TEST-033", lambda entry: entry.pop("as_of")),
        ("V2-TEST-034", lambda entry: entry.pop("mode")),
        ("V2-TEST-035", lambda entry: entry.pop("reason")),
        ("V2-TEST-036", lambda entry: entry.update(as_of="2026-12-18")),
        ("V2-TEST-037", lambda entry: entry.update(as_of="octubre")),
        ("V2-TEST-011", lambda entry: entry.clear()),
    ],
)
def test_an_incomplete_context_stops_test(gate, capsys, case_id, change):
    assert gate(lambda plan: change(plan["cases"][case_id])) == 1

    assert f"cases.{case_id}" in capsys.readouterr().err
    assert gate.loaded == [] and gate.double.requests == []


def test_an_undeclared_test_set_stops_test(gate, capsys):
    assert gate(lambda plan: plan.update(declared_sets=["dev"])) == 1

    assert "not declared" in capsys.readouterr().err and gate.loaded == []


def test_the_plan_that_would_run_is_checked_before_the_cases_are_loaded(
    gate, monkeypatch, tmp_path
):
    """Whoever read the plan: the one about to run is checked."""
    complete = evaluation.load_temporal_plan()
    cases = {k: v for k, v in complete.cases.items() if k != "V2-TEST-035"}
    reduced = complete.model_copy(update={"cases": cases})
    monkeypatch.setattr(evaluation, "load_temporal_plan", lambda: reduced)

    with pytest.raises(ConfigError, match="V2-TEST-035"):
        cli._evaluate(load_config(), "test", {}, [], tmp_path)

    assert gate.loaded == []


# --------------------------------------------------------------------------- one plan per run


def read_again(*_):
    raise AssertionError("the plan was read again")


def test_the_fingerprint_takes_the_plan_it_is_given(monkeypatch):
    plan = evaluation.load_temporal_plan()
    checked = SimpleNamespace(ok=True, snapshot_sha256="s", problems=[])
    monkeypatch.setattr(evaluation, "load_temporal_plan", read_again)
    monkeypatch.setattr(evaluation, "verify_benchmark", dict)
    monkeypatch.setattr(store, "_exists", lambda conn, table: True)
    monkeypatch.setattr(corpus, "verify_corpus", lambda *_: checked)
    monkeypatch.setattr(fingerprint, "experiment", lambda conn, config, **given: given)

    _, _, experiment = cli._preflight(None, load_config(), {}, plan)

    assert experiment["temporal_plan"] == plan.model_dump()


def test_compare_test_reads_the_plan_once_and_hands_that_object_on(gate, monkeypatch):
    read, reads, used = evaluation.load_temporal_plan, [], []

    def preflight(conn, config, retrievers, plan):
        used.append(plan)
        return None, None, {"digest": "d"}

    monkeypatch.setattr(evaluation, "load_temporal_plan", lambda: reads.append(read()) or reads[-1])
    monkeypatch.setattr(cli, "_connect", nullcontext)
    monkeypatch.setattr(cli, "_preflight", preflight)
    monkeypatch.setattr(cli, "_check_test_gates", lambda conn, experiment: None)
    monkeypatch.setattr(cli.Retriever, "check_ready", lambda *_: None)
    monkeypatch.setattr(cli, "_evaluate", lambda *_, **given: used.append(given["plan"]) or 0)

    assert cli.main(["compare-test", "--allow-paid-api", "--allow-synthetic-data-egress"]) == 0

    [plan] = reads
    assert len(used) == 2 and all(each is plan for each in used)


def test_the_run_takes_the_plan_it_is_given(gate, monkeypatch, tmp_path):
    plan, used = evaluation.load_temporal_plan(), []

    def preflight(conn, config, retrievers, given):
        used.append(given)
        raise ReachedError

    monkeypatch.setattr(evaluation, "load_temporal_plan", read_again)
    monkeypatch.setattr(cli, "_connect", nullcontext)
    monkeypatch.setattr(store, "paid_lock", nullcontext)
    monkeypatch.setattr(cli, "_preflight", preflight)

    with pytest.raises(ReachedError):
        cli._evaluate(load_config(), "test", {}, [], tmp_path, plan=plan)

    assert used[0] is plan
