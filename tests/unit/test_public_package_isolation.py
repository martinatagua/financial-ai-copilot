"""This public version must not depend on, load or reference any real regulatory register."""

import ast
import re
import subprocess
import sys
from pathlib import Path

import pytest

from financial_ai_copilot import effective_date, regulatory_demo
from financial_ai_copilot.domain import typification
from financial_ai_copilot.evidence import ABSTENTION_MESSAGES, ABSTENTION_NOTE, EVIDENCE_NOTE
from synthetic_support import REAL_WORLD, SNAPSHOT

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "financial_ai_copilot"
# A real-looking regulatory identifier (anything that is not the synthetic prefix).
REAL_ID = re.compile(r"\b(?:PRV|SRC)-(?!SYN-)[A-Z0-9][A-Z0-9.\-]*")
REAL_PATH = re.compile(
    r"docs/regulatory/|(?<!SYNTHETIC_)PROVISION_USE_SUITABILITY\.csv|artifacts/evaluation|"
    r"sources_cache"
)
ALLOWED_TO_HOLD_THE_DENY_LIST = {"test_public_package_isolation.py", "synthetic_support.py"}


def _python_files(root: Path):
    return [p for p in sorted(root.rglob("*.py")) if "__pycache__" not in p.parts]


def test_no_source_file_contains_a_real_regulatory_identifier():
    offenders = {
        str(p.relative_to(ROOT)): REAL_ID.findall(p.read_text(encoding="utf-8"))
        for p in _python_files(SRC)
        if REAL_ID.search(p.read_text(encoding="utf-8"))
    }
    assert offenders == {}


def test_no_source_file_points_to_a_real_register_path():
    offenders = [
        str(p.relative_to(ROOT))
        for p in [*_python_files(SRC), SRC / "schema.sql"]
        if REAL_PATH.search(p.read_text(encoding="utf-8"))
    ]
    assert offenders == []


def test_no_test_names_a_real_regulator_or_regulation():
    offenders = [
        str(p.relative_to(ROOT))
        for p in _python_files(ROOT / "tests")
        if p.name not in ALLOWED_TO_HOLD_THE_DENY_LIST
        and REAL_WORLD.search(p.read_text(encoding="utf-8"))
    ]
    assert offenders == []


# The only two mentions in the code, both reviewed: neither refers to a corpus or a norm.
REVIEWED_MENTIONS = {
    "agent.py": "routing keyword of the simulated intent classifier (names the regulator)",
    "metrics.py": "disclaimer: the project's indicators are not a regulator's metric",
}


def test_no_source_file_names_a_real_regulator_or_regulation_beyond_the_reviewed_mentions():
    found = {}
    for p in _python_files(SRC):
        hits = [
            line.strip()
            for line in p.read_text(encoding="utf-8").splitlines()
            if REAL_WORLD.search(line)
        ]
        if hits:
            found[p.name] = hits
    assert set(found) == set(REVIEWED_MENTIONS)
    assert all(len(hits) == 1 for hits in found.values()), found
    assert found["agent.py"] == ['"sbs",']
    assert "is a SBS metric or obligation" in found["metrics.py"][0]


def test_the_user_facing_messages_do_not_claim_an_official_or_real_basis():
    texts = [
        EVIDENCE_NOTE,
        ABSTENTION_NOTE,
        effective_date.LIMITS_NOTICE,
        *ABSTENTION_MESSAGES.values(),
    ]
    for text in texts:
        assert "texto oficial" not in text.lower() and "normativa fija" not in text.lower(), text
    assert "SINTÉTICO" in EVIDENCE_NOTE and "no es una afirmación sobre ninguna norma real" in (
        effective_date.LIMITS_NOTICE
    )


def test_the_typification_provenance_is_synthetic():
    assert all(p.startswith("PRV-SYN-") for p in typification.TYPIFICATION_PROVISIONS)
    assert {c.provision_id for c in SNAPSHOT.chunks} >= set(typification.TYPIFICATION_PROVISIONS)


def test_the_demo_constants_use_synthetic_provisions_with_the_intended_roles():
    chunks = {c.provision_id: c for c in SNAPSHOT.chunks}
    source_id, provision_id = regulatory_demo.EXCLUDED_PROVISION
    assert chunks[provision_id].source_id == source_id
    assert not chunks[provision_id].grounding_eligible  # exists, but excluded
    invented_source, invented = regulatory_demo.INVENTED_PROVISION
    assert invented not in chunks and invented_source.startswith("SRC-SYN-")


def test_the_integration_guard_accepts_only_synthetic_identifiers():
    from dataclasses import replace

    import pg_isolation

    pg_isolation.assert_synthetic_snapshot(SNAPSHOT)
    foreign_source = replace(SNAPSHOT.sources[0], source_id="SRC-OTHER-001")
    with pytest.raises(pg_isolation.IsolationError):
        pg_isolation.assert_synthetic_snapshot(replace(SNAPSHOT, sources=(foreign_source,)))
    foreign_chunk = replace(SNAPSHOT.chunks[0], provision_id="PRV-OTHER-001")
    with pytest.raises(pg_isolation.IsolationError):
        pg_isolation.assert_synthetic_snapshot(replace(SNAPSHOT, chunks=(foreign_chunk,)))


def test_the_registry_loaders_only_read_files_of_the_synthetic_corpus():
    """Audit every file opened while the registers and the gate load (in a clean process)."""
    code = (
        "import sys\n"
        "opened = []\n"
        "sys.addaudithook(lambda e, a: opened.append(str(a[0])) if e == 'open' and a else None)\n"
        "from financial_ai_copilot import agent, evidence, effective_date, ingest_regulatory\n"
        "from financial_ai_copilot import regulatory_demo, regulatory_retrieval  # noqa: F401\n"
        "at_import = [p for p in opened if '/docs/' in p]\n"
        "from financial_ai_copilot.regulatory_registry import load_registers\n"
        "from financial_ai_copilot.grounding_policy import default_classification\n"
        "load_registers(); default_classification()\n"
        "after = sorted({p.rsplit('/docs/', 1)[1] for p in opened if '/docs/' in p})\n"
        "print(repr(at_import)); print(repr(after))\n"
    )
    env = {"PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1", "PATH": ""}
    done = subprocess.run(
        [sys.executable, "-B", "-c", code], capture_output=True, text=True, env=env, check=True
    )
    at_import, after = (ast.literal_eval(line) for line in done.stdout.strip().splitlines())
    assert at_import == []  # nothing is read at import time
    assert after == [
        "governance/SYNTHETIC_PROVISION_USE_SUITABILITY.csv",
        "regulatory_synthetic/PROVISION_REGISTER.csv",
        "regulatory_synthetic/SOURCE_REGISTER.csv",
    ]


@pytest.mark.parametrize(
    "text",
    ["Res. 12345-2001", "norma 123-2000", "98765-2010", "la SBS", "una COOPAC", "Ley 12345"],
)
def test_the_deny_list_detects_regulator_names_and_the_structure_of_a_regulation_number(text):
    assert REAL_WORLD.search(text)


@pytest.mark.parametrize(
    "text",
    ["PRV-SYN-E01", "SRC-SYN-ALPHA", "SYN-APP-0001", "2026-12-18", "2026-07-01", "S/ 5 000 000"],
)
def test_the_deny_list_has_no_false_positive_on_synthetic_identifiers_and_dates(text):
    assert not REAL_WORLD.search(text)
