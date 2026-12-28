"""An indexed version is checked against its canonical source in the V2.1 catalogue."""

import shutil

import pytest

from financial_ai_copilot.ingestion import catalog as catalogue
from financial_ai_copilot.retrieval.integrity import CanonicalSources
from v2_ingestion_support import canonical_entry, copy_root, edit_entry, edit_source

KEY = ("SYN-POL-CRED", "2.0")
NAME = "SYN-POL-CRED/2.0"


@pytest.fixture
def stored():
    return {KEY: canonical_entry(*KEY).source_sha256}


@pytest.fixture
def root(tmp_path):
    return copy_root(tmp_path)


def sources(root) -> CanonicalSources:
    return CanonicalSources(root / "catalog.json", root)


def test_an_unmodified_document_passes(root, stored):
    assert sources(root).mismatches(stored) == set()
    assert CanonicalSources().mismatches(stored) == set()


@pytest.mark.parametrize("pin", [False, True])
def test_a_modified_source_is_a_mismatch_whether_or_not_the_catalogue_follows(root, stored, pin):
    edit_source(root, NAME, "| 24 | meses |", "| 36 | meses |", pin=pin)

    assert sources(root).mismatches(stored) == {KEY}


def test_a_version_the_catalogue_no_longer_holds_cannot_be_verified(root, stored):
    edit_entry(root, NAME, document_version="2.1")

    assert sources(root).mismatches(stored) == {KEY}


def test_a_missing_source_file_is_a_mismatch(root, stored):
    shutil.rmtree(root / "evals")

    assert sources(root).mismatches(stored) == {KEY}


def test_an_unreadable_catalogue_is_an_error_not_a_verdict(root, stored):
    (root / "catalog.json").write_text("{", encoding="utf-8")

    with pytest.raises(catalogue.CatalogError):
        sources(root).mismatches(stored)
