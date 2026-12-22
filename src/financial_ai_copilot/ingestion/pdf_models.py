"""Docling's PDF models, pinned to immutable Hugging Face commits.

Left to itself, Docling asks for the layout model at ``main`` and for the table model at the tag
``v2.3.0``: both are names that can be moved. These are the commits those names resolved to when
the pipeline was verified. Changing one is a code change, to be verified again.
"""

import tempfile
from functools import cache
from importlib.metadata import version
from pathlib import Path
from typing import Any

PDF_MODELS = {
    "docling-project/docling-layout-heron": "8f39ad3c0b4c58e9c2d2c84a38465abf757272d8",
    "docling-project/docling-models": "fc0f2d45e2218ea24bce5045f58a389aed16dc23",
}


def model_record() -> dict[str, Any]:
    """What an ingestion run records about the models it uses for PDF."""
    return {"docling-ibm-models": version("docling-ibm-models"), "revisions": dict(PDF_MODELS)}


@cache
def _artifacts() -> tempfile.TemporaryDirectory:
    """A directory in Docling's ``artifacts_path`` layout that links to the pinned snapshots."""
    from huggingface_hub import snapshot_download

    holder = tempfile.TemporaryDirectory(prefix="fac-v2-models-")  # only links, removed at exit
    for repository, revision in PDF_MODELS.items():
        snapshot = snapshot_download(repo_id=repository, revision=revision)  # cached: no download
        link = Path(holder.name, repository.replace("/", "--"))
        link.symlink_to(snapshot, target_is_directory=True)
    return holder


def artifacts_path() -> Path:
    return Path(_artifacts().name)
