"""``regulatory_demo.main`` fails in a controlled way when it cannot show its result.

No database or network: the connection, the retriever and the graph are replaced by doubles. The
happy path against PostgreSQL is covered by ``tests/integration/test_postgres_effective_date.py``.
"""

from types import SimpleNamespace

import pytest

from financial_ai_copilot import regulatory_demo


class _Retriever:
    def __init__(self, results):
        self._results = results

    def search(self, query):
        return SimpleNamespace(results=self._results)


def _state(response):
    return {"request": "consulta", "trace": [], "response": response}


@pytest.fixture
def run_demo(monkeypatch, capsys):
    def run(*, retrieved, response):
        monkeypatch.setattr(regulatory_demo, "conninfo_from_env", lambda: "double")
        monkeypatch.setattr(
            regulatory_demo,
            "_database_state",
            lambda conninfo: {
                "version": 170012,
                "documents": 5,
                "chunks": 23,
                "eligible": 14,
                "applications": 4,
            },
        )
        monkeypatch.setattr(
            regulatory_demo, "PostgresRegulatoryRetriever", lambda conninfo: _Retriever(retrieved)
        )
        monkeypatch.setattr(regulatory_demo, "PostgresApplicationRepository", lambda conninfo: None)
        monkeypatch.setattr(regulatory_demo, "CreditTools", lambda repository: None)
        monkeypatch.setattr(regulatory_demo, "build_agent_graph", lambda *a, **k: object())
        monkeypatch.setattr(regulatory_demo, "run_agent", lambda *a, **k: _state(response))
        code = regulatory_demo.main()
        return code, capsys.readouterr()

    return run


ABSTENTION = {
    "status": "INSUFFICIENT_EVIDENCE",
    "reason": "NO_MATCHING_PROVISIONS",
    "message": "Sin evidencia.",
}
WITH_CITATION = {
    "status": "REGULATORY_EVIDENCE",
    "evidence": [],
    "message": "Con evidencia.",
    "citations": [{"source_id": "SRC-SYN-ALPHA", "provision_id": "PRV-SYN-E01", "form": "x"}],
}


def test_an_empty_search_fails_with_a_message_and_a_non_zero_exit_code(run_demo):
    code, captured = run_demo(retrieved=[], response=WITH_CITATION)

    assert code == 3
    assert "No se pudo completar la demostración" in captured.err
    assert "Traceback" not in captured.err


def test_a_response_without_citations_fails_with_a_message(run_demo):
    code, captured = run_demo(retrieved=[object()], response=ABSTENTION)

    assert code == 3
    assert "no devolvió citas validadas" in captured.err


def test_a_citation_without_the_expected_fields_fails_with_a_message(run_demo):
    response = {**WITH_CITATION, "citations": [{"provision_id": "PRV-SYN-E01"}]}

    code, captured = run_demo(retrieved=[object()], response=response)

    assert code == 3
    assert "no tiene la forma esperada" in captured.err


def test_a_citation_that_is_not_a_mapping_fails_with_a_message(run_demo):
    response = {**WITH_CITATION, "citations": ["PRV-SYN-E01"]}

    code, captured = run_demo(retrieved=[object()], response=response)

    assert code == 3
    assert "no tiene la forma esperada" in captured.err
