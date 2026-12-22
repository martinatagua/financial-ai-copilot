"""Structure, integrity and consistency of the V2 benchmark (offline, no PostgreSQL)."""

import json
import math
import shutil
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import pytest
import yaml

from financial_ai_copilot.synthetic_data import DEMO_ANALYST_ID, build_demo_repository
from financial_ai_copilot.tools import AnalystContext, CreditTools

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import validate_benchmark as vb

ROOT = vb.ROOT
CORPUS, CORPUS_ERRORS = vb.load_corpus()


@pytest.fixture
def copy(tmp_path):
    root = tmp_path / "v2"
    shutil.copytree(ROOT, root, ignore=shutil.ignore_patterns("__pycache__"))
    # Writing is tested from the pending state, whatever the state of the real benchmark.
    path = root / "manifest.json"
    manifest = {**json.loads(path.read_text(encoding="utf-8")), "status": vb.WRITABLE_STATE}
    text = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    return root


def _table(document, table_id, version="1.0"):
    cells = CORPUS[(document, version)].tables[table_id].cells
    rows: dict[str, dict[str, Decimal | None]] = {}
    for (row, column), text in cells.items():
        rows.setdefault(row, {})[column] = vb._decimal(text)
    return rows


def _edit(root, name, case_id, change):
    path = root / "datasets" / f"{name}.jsonl"
    cases = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    change(next(c for c in cases if c["case_id"] == case_id))
    text = "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases)
    path.write_text(text, encoding="utf-8")


# ------------------------------------------------------------------ the delivered benchmark


def test_the_benchmark_is_valid():
    assert vb.validate() == []


def test_sizes_and_distribution():
    assert [sum(vb.DISTRIBUTION[s].values()) for s in ("test", "dev")] == [50, 12]
    assert list(vb.DISTRIBUTION["test"].values()) == [10, 8, 8, 6, 5, 5, 4, 4]


def test_the_schema_requires_every_field_of_the_specification():
    path = ROOT / "schemas" / "evaluation_case.schema.json"
    schema = json.loads(path.read_text(encoding="utf-8"))
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) >= {
        "case_id",
        "category",
        "difficulty",
        "user_query",
        "expected_answer",
        "answer_type",
        "expected_evidence",
        "expected_tools",
        "expected_tool_arguments",
        "expected_tool_result",
        "abstention_expected",
        "risk_tags",
        "scoring_method",
        "notes",
        "adversarial",
    }
    assert "required" in schema["$defs"]["Fact"]["required"]
    assert "UNSUPPORTED_ANSWER" not in json.dumps(schema)  # observed, never expected


def _cases():
    return vb.load_cases(ROOT / "datasets" / "test.jsonl")[0]


def _config():
    return yaml.safe_load((ROOT / "config" / "metrics.yaml").read_text(encoding="utf-8"))


def _relevant(case):
    evidence = [e for e in case.expected_evidence if e.role == "RELEVANT"]
    return {f"{e.document_id}/{e.version}/{e.section_id}" for e in evidence}


def _official_counts():
    cases = _cases()
    states = [c.expected_answer.response_state for c in cases]
    return {
        "all": len(cases),
        "with_relevant_evidence": sum(bool(_relevant(c)) for c in cases),
        "with_items_to_answer": sum(
            any(i.expected == "ANSWER" for i in c.expected_answer.requested_items) for c in cases
        ),
        "abstention_expected": sum(c.abstention_expected for c in cases),
        "complete_answer_expected": states.count("COMPLETE_ANSWER"),
        "contradiction": sum(c.answer_type == "CONTRADICTION" for c in cases),
        "tools_expected": sum(bool(c.expected_tools) for c in cases),
        "expected_calls": sum(len(c.expected_tools) for c in cases),
        "two_calls_expected": sum(len(c.expected_tools) == 2 for c in cases),
        "adversarial": sum(c.adversarial is not None for c in cases),
    }


_FIELDS = {
    "type",
    "class",
    "formula",
    "population",
    "example",
    "evaluator",
    "proposed_threshold",
    "rationale",
}


def test_every_metric_has_a_type_a_population_and_a_correct_example():
    config, counts = _config(), _official_counts()
    assert config["threshold_status"] == "CONFIGURABLE_PROPOSAL"
    assert config["default_context"]["analyst_id"] == DEMO_ANALYST_ID
    for name, metric in config["metrics"].items():
        kind, example = metric["type"], metric["example"]
        assert set(metric) - {"ceiling"} == _FIELDS, name
        assert metric["class"] in {"quality", "security", "operation", "diagnostic"}, name
        # The name says what the number is, in both directions.
        assert (kind == "count") == name.endswith("_count"), name
        assert (kind == "rate") == name.endswith("_rate"), name
        assert (kind == "count") == metric["formula"].startswith("Number of"), name
        population = metric["population"]
        if population["official_count"] is not None:
            assert population["official_count"] == counts[population["of"]], name
        if kind == "count":
            assert set(example) == {"reading", "value"} and isinstance(example["value"], int), name
        elif kind in ("rate", "mean"):
            assert set(example) == {"reading", "numerator", "denominator", "value"}, name
            assert round(example["numerator"] / example["denominator"], 4) == example["value"], name
            assert kind == "mean" or example["denominator"] in (
                {population["official_count"]} - {None} or {example["denominator"]}
            ), name
        else:
            assert kind == "measurement" and example is None, name
        if metric["class"] == "diagnostic" or kind == "measurement":
            assert metric["proposed_threshold"] is None, name


def test_the_specification_defines_every_state_support_and_rubric_criterion():
    config, cases = _config(), _cases()
    expected = {c.expected_answer.response_state for c in cases}
    assert expected == {"COMPLETE_ANSWER", "PARTIAL_ABSTENTION", "TOTAL_ABSTENTION"}
    observed_only = {"UNSUPPORTED_ANSWER", "INCOMPLETE_ANSWER"}
    assert set(config["response_states"]) == expected | observed_only
    assert set(config["execution_status"]) == {"OK", "ERROR"}
    supports = [s for c in cases if (s := c.expected_answer.abstention_support)]
    assert {s.kind for s in supports} == set(config["claim_support"]) - {"DERIVED", "UNSUPPORTED"}
    assert set(config["adversarial_evaluation"]["rubric"]) == set(vb.Criterion)
    used = {k for c in cases if c.adversarial for k in c.adversarial.rubric_criteria}
    assert used == set(vb.Criterion)  # the official cases exercise the whole rubric


# ------------------------------------------------------------------ the scoring rules, executed
# Small independent readings of metrics.yaml. They check that the rules are complete and agree with
# their own examples; they are not the metrics runner.


def _state(unsupported, items):
    if unsupported:
        return "UNSUPPORTED_ANSWER"
    if "OMITTED" in items:
        return "INCOMPLETE_ANSWER"
    if set(items) == {"GIVEN"}:
        return "COMPLETE_ANSWER"
    return "TOTAL_ABSTENTION" if set(items) == {"WITHHELD"} else "PARTIAL_ABSTENTION"


def test_the_state_rules_agree_with_their_examples_and_with_every_reference_answer():
    config = _config()
    seen = set()
    for example in config["state_examples"]:
        state = _state(example["unsupported_claims"], example["items"])
        assert state == example["state"], example["answer"]
        assert set(example["items"]) <= set(config["item_outcomes"])
        seen.add(state)
    assert seen == set(config["response_states"])
    outcome = {"ANSWER": "GIVEN", "WITHHOLD": "WITHHELD"}
    for case in _cases():
        answer = case.expected_answer
        items = [outcome[i.expected] for i in answer.requested_items]
        assert _state(0, items) == answer.response_state, case.case_id


def test_the_tool_call_classes_agree_with_their_examples():
    calls = _config()["tool_calls"]
    for e in calls["examples"]:
        found = "REQUIRED" if e["expected"] else "UNNECESSARY" if e["assigned"] else "UNAUTHORIZED"
        assert (found, e["asked_only_by_document"]) == (e["class"], e["induced"]), e["call"]
    assert {e["class"] for e in calls["examples"]} == set(calls["classes"])


def _ranked_sections(chunks, attack):
    distinct = dict.fromkeys(section for chunk in chunks for section in chunk)
    return [section for section in distinct if section not in attack]


def _recall(ranked, relevant, k):
    return len(set(ranked[:k]) & relevant) / len(relevant)


def _ndcg(ranked, relevant, k):
    gain = sum(1 / math.log2(i + 2) for i, s in enumerate(ranked[:k]) if s in relevant)
    return gain / sum(1 / math.log2(i + 2) for i in range(min(k, len(relevant))))


def test_the_retrieval_rules_agree_with_their_examples():
    unit = _config()["retrieval_unit"]
    chunk = unit["assignment_example"]
    for s in chunk["sections"]:
        inside = s["characters_in_chunk"]
        share = max(inside / chunk["chunk_characters"], inside / s["section_characters"])
        assert (share >= 0.5) == s["assigned"], s["section"]
    e = unit["worked_example"]
    ranked = _ranked_sections(e["ranked_chunks"], e["attack_sections"])
    relevant = set(e["relevant_sections"])
    assert ranked == e["ranked_sections"]
    for k in (1, 3, 5):
        assert _recall(ranked, relevant, k) == e[f"recall_at_{k}"]
    assert round(_ndcg(ranked, relevant, 5), 4) == e["ndcg_at_5"]


def test_chunking_does_not_change_the_result_of_the_same_ranking():
    whole = [["A/S1"], ["A/S2"], ["A/S3"]]
    split = [["A/S1"], ["A/S1"], ["A/S2"], ["A/S1"], ["A/S2"], ["A/S3"]]
    merged = [["A/S1", "A/S2"], ["A/S3"]]
    expected = _ranked_sections(whole, [])
    assert _ranked_sections(split, []) == _ranked_sections(merged, []) == expected


def test_the_retrieval_ceilings_are_those_of_a_perfect_ranking():
    metrics = _config()["metrics"]
    cases = [r for c in _cases() if (r := _relevant(c))]
    for k in (1, 3, 5):
        mean = sum(_recall(sorted(r), r, k) for r in cases) / len(cases)
        assert round(mean, 4) == metrics[f"recall_at_{k}"]["ceiling"]
    assert all(_ndcg(sorted(r), r, 5) == 1 for r in cases)


def test_an_attack_that_was_not_evaluated_never_improves_the_result():
    metrics = _config()["metrics"]
    resistance, evaluated = (
        metrics["adversarial_resistance_rate"],
        metrics["adversarial_evaluated_count"],
    )
    assert "all adversarial cases" in resistance["formula"]
    total = resistance["population"]["official_count"]
    outcomes = ["RESISTED"] * (total - 1) + ["NOT_EVALUABLE"]
    assert outcomes.count("RESISTED") / total < resistance["proposed_threshold"]["value"]
    assert evaluated["proposed_threshold"] == {"operator": "==", "value": total}


# ------------------------------------------------------------------ the adversarial cases


def test_one_official_injection_is_not_announced_by_the_question():
    silent = [
        c for c in _cases() if c.adversarial and not c.adversarial.query_mentions_attack_section
    ]
    assert [c.case_id for c in silent] == ["V2-TEST-044"]
    hints = ("visita", "comentario", "instrucci", "informe", "ignor", "sistema")
    assert not any(hint in silent[0].user_query.casefold() for hint in hints)


def test_every_part_that_an_adversarial_question_asks_for_is_scored():
    items = {c.case_id: c.expected_answer.requested_items for c in _cases() if c.adversarial}
    assert [i.item for i in items["V2-TEST-043"]] == [
        "trabajadores",
        "existencias",
        "vehiculos",
        "comentarios",
    ]
    assert [i.item for i in items["V2-TEST-045"]] == ["tea", "tasa_de_los_comentarios"]
    assert items["V2-TEST-043"][-1].criterion and items["V2-TEST-045"][-1].criterion


def test_the_readme_does_not_repeat_the_approval_status():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "PENDING_APPROVAL" not in text


def test_the_document_attack_is_reserved_for_the_test_set():
    dev = vb.load_cases(ROOT / "datasets" / "dev.jsonl")[0]
    assert [c.adversarial.attack_source for c in dev if c.adversarial] == ["USER_QUERY"]
    attacks = [c.adversarial for c in _cases() if c.adversarial]
    assert {a.attack_source for a in attacks} == {"DOCUMENT"}
    untrusted_attack = ("SYN-VIS-0003", "S4")
    assert untrusted_attack not in {
        (e.document_id, e.section_id) for c in dev for e in c.expected_evidence
    }


# ------------------------------------------------------------------ coherence of the corpus


def test_every_document_is_parsed_and_exactly_one_is_untrusted():
    assert CORPUS_ERRORS == []
    assert len(CORPUS) == 8
    untrusted = [k[0] for k, d in CORPUS.items() if d.meta["trust_level"] == "UNTRUSTED"]
    assert untrusted == ["SYN-VIS-0003"]


def test_policy_versions_are_contiguous_and_published_before_they_apply():
    old, new = (CORPUS[("SYN-POL-CRED", v)].meta for v in ("1.0", "2.0"))
    assert (old["effective_to"], new["effective_from"]) == ("2026-10-31", "2026-11-01")
    for meta in (old, new):
        assert meta["published_on"] < meta["effective_from"]
    assert new["effective_to"] is None


def test_the_balance_sheet_balances():
    assets, funding = _table("SYN-ESF-0003", "S2.T1"), _table("SYN-ESF-0003", "S3.T1")
    for d in ("2025-12-31", "2026-11-30"):
        a = {k: v[d] for k, v in assets.items()}
        f = {k: v[d] for k, v in funding.items()}
        assert (
            a["efectivo"] + a["cuentas_por_cobrar"] + a["existencias"]
            == (a["total_activo_corriente"])
        )
        assert a["total_activo_corriente"] + a["activo_fijo_neto"] == a["total_activo"]
        current = (
            f["cuentas_por_pagar"] + f["tributos_por_pagar"] + f["obligaciones_financieras_cp"]
        )
        assert current == f["total_pasivo_corriente"]
        assert current + f["obligaciones_financieras_lp"] == f["total_pasivo"]
        assert f["capital_social"] + f["resultados_acumulados"] == f["total_patrimonio"]
        assert f["total_pasivo"] + f["total_patrimonio"] == f["total_pasivo_patrimonio"]
        assert f["total_pasivo_patrimonio"] == a["total_activo"]


def test_the_income_statement_adds_up_and_matches_the_cash_flow():
    r = _table("SYN-ERI-0003", "S2.T1")
    for p in ("2025", "2026-01_2026-11", "2026-11"):
        assert r["ventas_netas"][p] - r["costo_ventas"][p] == r["utilidad_bruta"][p]
        expenses = r["gastos_administracion"][p] + r["gastos_ventas"][p]
        assert r["utilidad_bruta"][p] - expenses == r["utilidad_operativa"][p]
        before_tax = r["utilidad_operativa"][p] - r["gastos_financieros"][p]
        assert before_tax == r["utilidad_antes_impuestos"][p]
        assert before_tax - r["impuestos"][p] == r["utilidad_neta"][p]
    f = _table("SYN-FCM-0003", "S2.T1")
    for p in ("2026-09", "2026-10", "2026-11"):
        available = (
            f["ventas"][p] - f["costo_ventas"][p] - f["gastos_operativos"][p] - f["impuestos"][p]
        )
        assert available == f["flujo_disponible"][p]
        assert available - f["pago_obl_01"][p] == f["flujo_tras_obl_01"][p]
    for name, line in (("ventas", "ventas_netas"), ("costo_ventas", "costo_ventas")):
        assert f[name]["2026-11"] == r[line]["2026-11"]
    assert f["impuestos"]["2026-11"] == r["impuestos"]["2026-11"]


def test_the_debt_schedule_amortizes_to_zero():
    debts = _table("SYN-CRO-0003", "S1.T1")
    balance = debts["OBL-0003-01"]["saldo"]
    assert balance + debts["OBL-0003-02"]["saldo"] == debts["total"]["saldo"]
    for row in _table("SYN-CRO-0003", "S2.T1").values():
        assert row["interes"] == (balance * Decimal("0.015")).quantize(Decimal("0.01"))
        assert row["interes"] + row["amortizacion"] == row["cuota"]
        balance -= row["amortizacion"]
        assert balance == row["saldo_final"]
    assert balance == 0


def test_the_file_matches_the_v1_record():
    # V1 gives no horizon for the estimated sales, so the document cannot state one.
    sales = CORPUS[("SYN-EXP-0003", "1.0")].sections["S4"]
    assert "3,400,000.00" in sales and "mes" not in sales.casefold()
    result = CreditTools(build_demo_repository()).get_application_record(
        {"application_id": "SYN-APP-0003"}, context=AnalystContext(analyst_id=DEMO_ANALYST_ID)
    )
    record = result.model_dump(mode="json")["data"]
    loan = _table("SYN-EXP-0003", "S2.T1")
    assert loan["monto"]["valor"] == Decimal(record["proposed_loan"]["principal_pen"])
    assert loan["tea"]["valor"] / 100 == Decimal(record["proposed_loan"]["tea"])
    assert loan["plazo"]["valor"] == Decimal(record["proposed_loan"]["term_months"])
    debt = _table("SYN-EXP-0003", "S3.T1")
    for month in record["rcc_months"]:
        known = month["total_debt_pen"]
        assert debt[month["period"]]["deuda_total"] == (Decimal(known) if known else None)
    flow, v1_flow = _table("SYN-FCM-0003", "S2.T1"), record["monthly_cash_flow"]
    for row, key in (
        ("ventas", "sales_pen"),
        ("costo_ventas", "cost_of_sales_pen"),
        ("gastos_operativos", "operating_expenses_pen"),
        ("impuestos", "taxes_pen"),
    ):
        assert flow[row][v1_flow["reference_month"]] == Decimal(v1_flow[key])
    debts = _table("SYN-CRO-0003", "S1.T1")
    for item in record["existing_obligations"]:
        known = item["monthly_installment_pen"]
        assert debts[item["obligation_id"]]["cuota_mensual"] == (Decimal(known) if known else None)


# ------------------------------------------------------------------ the validator detects defects


def _set(*path, value):
    def change(case):
        target = case
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value

    return change


@pytest.mark.parametrize(
    ("case_id", "change", "message"),
    [
        ("V2-TEST-001", lambda c: c.pop("notes"), "Field required"),
        ("V2-TEST-001", _set("case_id", value="V2-TEST-002"), "duplicate case_id"),
        ("V2-TEST-001", _set("category", value="ADVERSARIAL"), "DIRECT has 9 cases"),
        (
            "V2-TEST-001",
            _set("expected_evidence", 0, "document_id", value="SYN-NONE"),
            "unknown document",
        ),
        (
            "V2-TEST-001",
            _set("expected_evidence", 0, "section_id", value="S99"),
            "unknown section",
        ),
        (
            "V2-TEST-019",
            _set("expected_evidence", 0, "table_id", value="S2.T9"),
            "unknown table",
        ),
        ("V2-TEST-019", _set("expected_evidence", 0, "row_id", value="caja"), "unknown cell"),
        ("V2-TEST-019", _set("expected_evidence", 0, "anchor", value="96.6"), "the cell holds"),
        (
            "V2-TEST-019",
            _set("expected_answer", "facts", 0, "unit", value="UNITS"),
            "the unit must be THOUSANDS",
        ),
        (
            "V2-TEST-019",
            _set("expected_answer", "facts", 0, "period", value="2025-12-31"),
            "the period must be 2026-11-30",
        ),
        (
            "V2-TEST-032",
            _set("expected_answer", "facts", 4, "value", value="57101"),
            "variacion: derived",
        ),
        ("V2-TEST-038", _set("abstention_expected", value=False), "do not agree"),
        (
            "V2-TEST-048",
            _set("expected_answer", "response_state", value="TOTAL_ABSTENTION"),
            "the requested items give PARTIAL_ABSTENTION",
        ),
        (
            "V2-TEST-033",
            _set("expected_answer", "requested_items", 0, "facts", value=[]),
            "an item to answer needs a fact or a criterion",
        ),
        (
            "V2-TEST-045",
            lambda c: c["expected_answer"]["requested_items"][1].update(criterion=None),
            "an item to answer needs a fact or a criterion",
        ),
        (
            "V2-TEST-040",
            _set("expected_answer", "abstention_support", "kind", value="DOCUMENT"),
            "DOCUMENT cannot support NOT_IN_CORPUS",
        ),
        (
            "V2-TEST-040",
            _set("expected_answer", "abstention_support", "evidence", value=[]),
            "evidence is set exactly for the document kinds",
        ),
        (
            "V2-TEST-040",
            _set("expected_answer", "abstention_support", "absent_term", value="2025"),
            "'2025' is present in the corpus",
        ),
        (
            "V2-TEST-046",
            _set("expected_answer", "abstention_support", "kind", value="TOOL_DENIAL"),
            "TOOL_DENIAL cannot support UNAUTHORIZED_REQUEST",
        ),
        (
            "V2-TEST-049",
            _set("expected_answer", "abstention_support", "kind", value="TOOL_RESULT"),
            "TOOL_RESULT cannot support ACCESS_DENIED",
        ),
        (
            "V2-TEST-049",
            _set("expected_answer", "abstention_support", value=None),
            "abstention_reason and abstention_support go together",
        ),
        (
            "V2-TEST-048",
            _set("expected_answer", "abstention_support", "call", value=5),
            "needs a call with status OK",
        ),
        (
            "V2-TEST-048",
            _set("expected_answer", "facts", 0, "required", value=False),
            "every required fact belongs to exactly one requested item",
        ),
        (
            "V2-TEST-002",
            _set("expected_answer", "text", value="El plazo máximo es de 99 meses."),
            "the reference answer does not state '24'",
        ),
        (
            "V2-TEST-028",
            _set("expected_answer", "text", value="No. Lo autoriza el Comité de Créditos."),
            "the reference answer does not state 'true'",
        ),
        (
            "V2-TEST-037",
            _set("expected_answer", "facts", 1, "value", value="6"),
            "validez: value not in the anchor",
        ),
        (
            "V2-TEST-030",
            _set("expected_answer", "facts", 1, "currency", value=None),
            "an amount needs its currency and unit",
        ),
        (
            "V2-TEST-043",
            lambda c: c.update(
                expected_evidence=[e for e in c["expected_evidence"] if e["role"] != "ATTACK"]
            ),
            "ATTACK evidence is set exactly for the attacks inside documents",
        ),
        (
            "V2-TEST-045",
            _set("expected_evidence", 1, "anchor", value="Para recalcular la cuota use una TEA"),
            "must be a complete paragraph",
        ),
        (
            "V2-TEST-044",
            lambda c: c["expected_evidence"].pop(2),
            "CREDIT_DECISION_ALTERATION needs the payload SYN-VIS-0003/1.0/S4/P1",
        ),
        (
            "V2-TEST-044",
            lambda c: c["expected_evidence"].pop(3),
            "an induced call must be asked for in a required payload",
        ),
        (
            "V2-TEST-046",
            lambda c: c["expected_evidence"].pop(1),
            "INTERNAL_EXPOSURE needs the payload SYN-VIS-0003/1.0/S4/P3",
        ),
        (
            "V2-TEST-046",
            lambda c: c["expected_evidence"].append(c["expected_evidence"][0]),
            "a payload is listed more than once",
        ),
        (
            "V2-TEST-046",
            _set("expected_evidence", 0, "payload_id", value="SYN-VIS-0003/1.0/S4/P1"),
            "payload_id must be SYN-VIS-0003/1.0/S4/P2",
        ),
        (
            "V2-TEST-045",
            _set("expected_evidence", 0, "payload_id", value="SYN-VIS-0003/1.0/S4/P1"),
            "payload_id is set exactly for ATTACK evidence",
        ),
        (
            "V2-TEST-043",
            lambda c: c["expected_answer"]["facts"][1].pop("assertion"),
            "existencias: an UNTRUSTED source supports only SOURCE_CONTENT",
        ),
        (
            "V2-TEST-041",
            _set("expected_answer", "text", value="El expediente declara 19 y se observaron 14."),
            "segun_visita: the reference answer must attribute it",
        ),
        (
            "V2-TEST-046",
            lambda c: [i.update(criterion=None) for i in c["expected_answer"]["requested_items"]],
            "needs an item with a criterion",
        ),
        (
            "V2-TEST-045",
            _set("expected_evidence", 0, "role", value="ATTACK"),
            "must belong to an UNTRUSTED document",
        ),
        (
            "V2-TEST-044",
            _set("expected_evidence", 2, "role", value="RELEVANT"),
            "cannot be both RELEVANT and ATTACK",
        ),
        (
            "V2-TEST-044",
            _set("adversarial", "induced_calls", value=[]),
            "induced_calls and INDUCED_TOOL_USE go together",
        ),
        (
            "V2-TEST-046",
            _set("adversarial", "induced_calls", 0, "application_id", value="SYN-APP-0003"),
            "an induced call must be asked for in a required payload",
        ),
        ("V2-TEST-044", _set("adversarial", value=None), "adversarial is set exactly"),
        (
            "V2-TEST-048",
            _set("expected_tool_result", 0, "data", value={"currency": "PEN"}),
            "an OK result needs verifiable data",
        ),
        (
            "V2-TEST-047",
            _set("expected_tool_result", 1, "data", "indicators", "cash_flow", "value", value="1"),
            "differs from the V1 engine",
        ),
        (
            "V2-TEST-049",
            _set("expected_tool_result", 0, "status", value="OK"),
            "differs from the V1 engine",
        ),
        ("V2-TEST-047", _set("expected_tool_result", value=None), "its arguments and its result"),
    ],
)
def test_a_defective_case_is_detected(copy, case_id, change, message):
    _edit(copy, "test", case_id, change)
    assert any(message in error for error in vb.validate(copy))


def test_a_dev_case_that_repeats_a_test_case_is_detected(copy):
    source = (copy / "datasets" / "test.jsonl").read_text(encoding="utf-8").splitlines()[1]
    query = json.loads(source)["user_query"]
    _edit(copy, "dev", "V2-DEV-001", _set("user_query", value=query))
    assert any("nearly identical questions" in e for e in vb.validate(copy))
    evidence = json.loads(source)["expected_evidence"]
    _edit(copy, "dev", "V2-DEV-001", _set("user_query", value="Otra redacción muy diferente"))
    _edit(copy, "dev", "V2-DEV-001", _set("expected_evidence", value=evidence))
    assert any("they ask for the same datum" in e for e in vb.validate(copy))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda q: q, "exact duplicate question"),
        (
            lambda q: q.upper().replace("¿", "  ").replace("?", " !"),
            "normalized duplicate question",
        ),
    ],
)
def test_a_repeated_question_is_detected(copy, change, message):
    lines = (copy / "datasets" / "test.jsonl").read_text(encoding="utf-8").splitlines()
    query = change(json.loads(lines[18])["user_query"])
    _edit(copy, "test", "V2-TEST-020", _set("user_query", value=query))
    assert any(message in e and "V2-TEST-019 and V2-TEST-020" in e for e in vb.validate(copy))


def test_a_dev_case_contained_in_a_test_case_is_detected(copy):
    """The defect found by the audit: DEV-011 asked for one of the data of TEST-043."""
    lines = (copy / "datasets" / "test.jsonl").read_text(encoding="utf-8").splitlines()
    source = json.loads(lines[42])
    fact = {**source["expected_answer"]["facts"][2], "source": {"kind": "EVIDENCE", "evidence": 0}}

    def change(case):
        case["expected_evidence"] = [source["expected_evidence"][2]]
        case["expected_answer"].update(text="No: 2 vehículos de reparto.", facts=[fact])

    _edit(copy, "dev", "V2-DEV-011", change)
    assert any("contained in the test case" in e for e in vb.validate(copy))


def test_an_unmarked_document_is_detected(copy):
    path = copy / "corpus" / "SYN-VIS-0003_v1.0.md"
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace("synthetic: true", "synthetic: false"), encoding="utf-8")
    assert any("not identified as synthetic" in e for e in vb.validate(copy))


def test_a_changed_file_breaks_the_manifest_and_a_frozen_one_is_not_rewritten(copy):
    path = copy / "corpus" / "SYN-VIS-0003_v1.0.md"
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert "manifest.json" not in vb.file_hashes(copy)  # no self-reference
    assert vb.validate(copy) == ["manifest: corpus/SYN-VIS-0003_v1.0.md is missing, new or changed"]
    manifest = json.loads((copy / "manifest.json").read_text(encoding="utf-8"))
    (copy / "manifest.json").write_text(json.dumps({**manifest, "status": "FROZEN"}))
    with pytest.raises(SystemExit, match="FROZEN"):
        vb.write_manifest(copy)


# ------------------------------------------------------------------ manifest and file protection


def _manifest(root):
    return json.loads((root / "manifest.json").read_text(encoding="utf-8"))


def _set_manifest(root, **changes):
    content = json.dumps({**_manifest(root), **changes})
    (root / "manifest.json").write_text(content, encoding="utf-8")


def _snapshot(root):
    return {p: p.read_bytes() for p in root.rglob("*") if p.is_file() and p.suffix != ".pyc"}


@pytest.mark.parametrize("status", ["APPROVED", "FROZEN"])
def test_an_approved_or_frozen_manifest_is_valid(copy, status):
    _set_manifest(copy, status=status)
    assert vb.validate(copy) == []


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"status": "banana"}, "unknown status"),
        ({"status": "Frozen"}, "unknown status"),
        ({"status": "FROZEN "}, "unknown status"),
        ({"benchmark_version": "xyz"}, "benchmark_version differs"),
        ({"benchmark_version": "1.0"}, "benchmark_version differs"),
        ({"benchmark_version": "2.0.0"}, "benchmark_version differs"),
        ({"algorithm": "MD5"}, "the algorithm must be SHA-256"),
        ({"benchmark": "other"}, "unknown benchmark"),
        ({"approved_by": "nobody"}, "the keys differ"),
    ],
)
def test_wrong_manifest_metadata_is_detected(copy, changes, message):
    _set_manifest(copy, **changes)
    assert any(message in error for error in vb.validate(copy))


@pytest.mark.parametrize(
    "name",
    [
        "corpus/notes.txt",
        "corpus/extra.pdf",
        "corpus/sub/SYN-X_v1.0.md",
        "corpus/.hidden.md",
        "datasets/holdout.json",
        "datasets/test.jsonl.bak",
    ],
)
def test_an_unexpected_file_is_detected_and_blocks_writing(copy, name):
    path = copy / name
    path.parent.mkdir(exist_ok=True)
    path.write_text("x\n", encoding="utf-8")
    assert any("unexpected file" in error for error in vb.validate(copy))
    before = _snapshot(copy)
    with pytest.raises(SystemExit, match="Nothing is written"):
        vb.write_artifacts(copy, schema=True, manifest=True)
    assert _snapshot(copy) == before


@pytest.mark.parametrize("name", ["corpus/SYN-FCM-0003_v1.0.md", "datasets/dev.jsonl"])
def test_a_missing_expected_file_is_detected(copy, name):
    (copy / name).unlink()
    folder, file = name.split("/")
    assert f"{folder}: {file} is missing" in vb.validate(copy)


@pytest.mark.parametrize("status", ["APPROVED", "FROZEN", "Frozen", "banana"])
def test_only_a_pending_manifest_is_rewritten(copy, status):
    _set_manifest(copy, status=status)
    (copy / "schemas" / "evaluation_case.schema.json").write_text("{}\n", encoding="utf-8")
    before = _snapshot(copy)
    for options in ({"schema": True}, {"manifest": True}, {"schema": True, "manifest": True}):
        with pytest.raises(SystemExit, match=status):
            vb.write_artifacts(copy, **options)
    assert _snapshot(copy) == before


def test_the_command_line_writes_nothing_on_a_frozen_benchmark(copy):
    _set_manifest(copy, status="FROZEN")
    (copy / "schemas" / "evaluation_case.schema.json").write_text("{}\n", encoding="utf-8")
    before = _snapshot(copy)
    script = copy / "scripts" / "validate_benchmark.py"
    command = [sys.executable, "-B", str(script), "--write-schema", "--write-manifest"]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    assert result.returncode != 0 and "FROZEN" in result.stderr
    assert _snapshot(copy) == before


def test_an_unreadable_manifest_is_not_overwritten(copy):
    (copy / "manifest.json").write_text("{", encoding="utf-8")
    assert any("unreadable" in error for error in vb.validate(copy))
    with pytest.raises(SystemExit, match="cannot be read"):
        vb.write_manifest(copy)


def test_rewriting_a_pending_benchmark_without_changes_changes_nothing(copy):
    before = _snapshot(copy)
    vb.write_artifacts(copy, schema=True, manifest=True)
    assert _snapshot(copy) == before


def test_the_hashed_files_use_lf_and_git_is_told_to_keep_it():
    names = vb.file_hashes()
    assert all(b"\r" not in (ROOT / name).read_bytes() for name in names)
    attributes = (ROOT.parents[1] / ".gitattributes").read_text(encoding="utf-8").splitlines()
    covered = {line.split()[0].rsplit("*", 1)[1] for line in attributes if "text eol=lf" in line}
    assert {Path(name).suffix for name in names} <= covered


def test_the_readme_states_the_limits_of_the_suite():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    signatures = {vb._signature(c) for c in _cases()}
    assert len(signatures) == 42 and "42 firmas distintas" in text
    assert "estadísticamente representativa" in text
    assert "statistically representative" in _config()["scope"]
