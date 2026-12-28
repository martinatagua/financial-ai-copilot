"""Helpers of the V2 ingestion tests: temporary roots with their own catalogue (synthetic data)."""

import hashlib
import json
import shutil
from pathlib import Path

from financial_ai_copilot.ingestion import catalog as catalogue
from financial_ai_copilot.ingestion.pdf_models import PDF_MODELS

ROOT = catalogue.ROOT
CORPUS = "evals/v2/corpus"


def canonical_entry(document_id: str, version: str = "1.0") -> catalogue.CatalogEntry:
    documents = catalogue.load_catalog().documents
    return next(d for d in documents if d.key == f"{document_id}/{version}")


def copy_root(target: Path) -> Path:
    """A private copy of the canonical sources and catalogue, free to be modified."""
    shutil.copytree(ROOT / CORPUS, target / CORPUS)
    (target / "catalog.json").write_bytes(catalogue.DEFAULT_CATALOG.read_bytes())
    return target


def entry_data(root: Path, key: str) -> dict:
    documents = json.loads((root / "catalog.json").read_text(encoding="utf-8"))["documents"]
    return next(d for d in documents if f"{d['document_id']}/{d['document_version']}" == key)


def edit_entry(root: Path, key: str, **changes) -> None:
    path = root / "catalog.json"
    content = json.loads(path.read_text(encoding="utf-8"))
    for d in content["documents"]:
        if f"{d['document_id']}/{d['document_version']}" == key:
            d.update(changes)
    path.write_text(json.dumps(content, ensure_ascii=False), encoding="utf-8")


def edit_source(root: Path, key: str, old: str, new: str, *, pin: bool = True) -> None:
    """Change a source. With ``pin`` the catalogue accepts it under the same version."""
    path = root / entry_data(root, key)["source_path"]
    text = path.read_text(encoding="utf-8")
    assert old in text
    path.write_text(text.replace(old, new, 1), encoding="utf-8", newline="\n")
    if pin:
        edit_entry(root, key, source_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def load(root: Path) -> catalogue.Catalog:
    return catalogue.load_catalog(root / "catalog.json")


def markdown_entry(data: bytes, **changes) -> catalogue.CatalogEntry:
    """A catalogue entry for an in-memory synthetic Markdown source."""
    values = {
        "document_id": "SYN-TST-0001",
        "document_version": "1.0",
        "source_path": "tests/none.md",
        "source_sha256": hashlib.sha256(data).hexdigest(),
        "source_format": "MARKDOWN",
        "document_type": "FIELD_VISIT_REPORT",
        "document_scope": "APPLICATION",
        "application_id": "SYN-APP-0003",
        "published_at": None,
        "effective_from": None,
        "effective_to": None,
    }
    return catalogue.CatalogEntry.model_validate({**values, **changes})


def pdf_entry(data: bytes, **changes) -> catalogue.CatalogEntry:
    """A catalogue entry for a synthetic PDF fixture (unclassified: UNTRUSTED)."""
    values = {
        "source_path": "tests/none.pdf",
        "source_format": "PDF",
        "document_id": "SYN-PDF-0001",
    }
    return markdown_entry(data, **{**values, **changes})


def pdf_models_available() -> bool:
    """Whether Docling's layout and table models are already in the Hugging Face cache."""
    from huggingface_hub.constants import HF_HUB_CACHE

    return all(
        Path(HF_HUB_CACHE, f"models--{name.replace('/', '--')}", "snapshots", revision).is_dir()
        for name, revision in PDF_MODELS.items()
    )
