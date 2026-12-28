"""Integrity of the evaluated corpus, fingerprint of an experiment and protection of TEST."""

import copy
import shutil
import subprocess

import pytest

from financial_ai_copilot.retrieval import __main__ as cli
from financial_ai_copilot.retrieval import calibration, corpus, evaluation, fingerprint
from v2_retrieval_support import config


@pytest.fixture(scope="module")
def expected():
    documents, problems = corpus.expected_corpus(config(), evaluation.verify_benchmark())
    assert problems == []
    return documents


def test_the_expected_corpus_comes_from_the_frozen_files(expected):
    manifest = evaluation.verify_benchmark()

    assert len(expected) == 8
    assert sum(len(d["units"]) for d in expected.values()) == 50
    assert {d["source_sha256"] for d in expected.values()} == {
        digest for name, digest in manifest["files"].items() if name.startswith("corpus/")
    }
    assert corpus.differences(expected, copy.deepcopy(expected)) == []


@pytest.mark.parametrize(
    "field, value",
    [
        ("source_sha256", "0" * 64),
        ("content_sha256", "0" * 64),
        ("elements_sha256", "0" * 64),
        ("ingestion_status", "NEEDS_REVIEW"),
        ("ingestion_status", "BLOCKED"),
        ("effective_to", "2027-01-01"),
        ("application_id", "SYN-APP-0004"),
        ("trust_level", "UNTRUSTED"),
        ("units", {}),
    ],
)
def test_any_change_of_a_stored_document_is_reported(expected, field, value):
    stored = copy.deepcopy(expected)
    stored["SYN-POL-CRED/1.0"][field] = value

    assert corpus.differences(expected, stored) == [f"SYN-POL-CRED/1.0: {field} differs"]


def test_missing_and_additional_documents_are_reported(expected):
    stored = copy.deepcopy(expected)
    stored["SYN-EXP-0004/1.0"] = stored.pop("SYN-ESF-0003/1.0")

    assert corpus.differences(expected, stored) == [
        "SYN-ESF-0003/1.0: expected document is missing",
        "SYN-EXP-0004/1.0: document outside the frozen corpus (INGESTED)",
    ]


def test_the_digest_of_the_code_changes_with_any_file_of_the_package(tmp_path):
    shutil.copytree(
        fingerprint.ROOT / "src", tmp_path / "src", ignore=shutil.ignore_patterns("__pycache__")
    )
    for name in ("pyproject.toml", "uv.lock"):
        shutil.copy(fingerprint.ROOT / name, tmp_path / name)
    before = fingerprint.code_sha256(tmp_path)
    assert before == fingerprint.code_sha256(tmp_path)

    package = tmp_path / "src" / "financial_ai_copilot" / "retrieval"
    for name in ("normalize.py", "migrations/006_retrieval_units.sql"):
        path = package / name
        original = path.read_bytes()
        path.write_bytes(original + b"\n-- changed" if name.endswith("sql") else original + b"#x")
        assert fingerprint.code_sha256(tmp_path) != before
        path.write_bytes(original)
    (tmp_path / "uv.lock").write_text("changed")
    assert fingerprint.code_sha256(tmp_path) != before


def test_the_working_tree_is_clean_only_when_git_says_so(tmp_path):
    assert fingerprint.git_state(tmp_path) == {"commit": None, "clean": False, "changed": []}

    def git(*arguments):
        subprocess.run(["git", "-C", str(tmp_path), *arguments], check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / "a.py").write_text("a = 1\n")
    git("add", "a.py")
    git("-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "a")
    state = fingerprint.git_state(tmp_path)
    assert state["clean"] and len(state["commit"]) == 40

    (tmp_path / "b.py").write_text("b = 1\n")
    assert fingerprint.git_state(tmp_path)["changed"] == ["?? b.py"]


def dev_report(**changes) -> dict:
    strategy = {
        "corpus_verified": True,
        "simulated_provider": False,
        "run": {"execution_error_count": 0},
    }
    report = {"strategies": {label: dict(strategy) for label in "ABCD"}}
    report["strategies"]["C"].update(changes)
    return report


def test_only_a_complete_real_dev_evaluation_opens_test():
    assert cli._qualifies_for_test(dev_report())
    assert not cli._qualifies_for_test(dev_report(simulated_provider=True))
    assert not cli._qualifies_for_test(dev_report(corpus_verified=False))
    assert not cli._qualifies_for_test(dev_report(run={"execution_error_count": 1}))
    partial = dev_report()
    del partial["strategies"]["D"]
    assert not cli._qualifies_for_test(partial)
    assert not cli._qualifies_for_test({})


def measured(probes=8, first=5, recall=0.8, name="x") -> dict:
    return {"probes_at_5": probes, "probes_at_1": first, "recall_at_5": recall, "name": name}


def test_the_calibration_keeps_the_incumbent_unless_it_is_clearly_beaten():
    incumbent = measured(name="incumbent")

    for tie in (measured(), measured(recall=0.8 + 1 / 11), measured(probes=7, recall=1.0)):
        assert calibration.select([incumbent, tie])["name"] == "incumbent"
    for better in (measured(probes=9, recall=0.5), measured(first=6), measured(recall=0.99)):
        assert calibration.select([incumbent, better | {"name": "new"}])["name"] == "new"


def test_the_calibration_sweeps_without_reading_test():
    incumbent = config().lexical
    grid = list(calibration.candidates(incumbent))

    assert grid[0] == incumbent and len(grid) == len({g.model_dump_json() for g in grid})
    assert {g.query_mode for g in grid} == {"any_term", "websearch"}
