"""What identifies an experiment, so that a TEST result cannot pass for one obtained otherwise.

The digest covers the configuration, the index, the normaliser and serialiser, the frozen files,
the temporal plan, the stored corpus, the models, the stored vectors, the code itself (by content,
so that committing it does not change the digest) and the database and library versions. The commit
and the state of the working tree are recorded next to it.
"""

import hashlib
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path
from typing import Any

import psycopg

from financial_ai_copilot.ingestion.catalog import DEFAULT_CATALOG, ROOT
from financial_ai_copilot.ingestion.store import pgvector_version
from financial_ai_copilot.retrieval import NORMALIZER_VERSION, SERIALIZER_VERSION
from financial_ai_copilot.retrieval.config import RetrievalConfig, _digest

PACKAGES = ("cohere", "docling-core", "docling-slim", "psycopg", "pydantic", "pyyaml")


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_sha256(root: Path = ROOT) -> str:
    """Of the package, its SQL and the locked dependencies, as they are on disk."""
    package = root / "src" / "financial_ai_copilot"
    files = sorted(p for p in package.rglob("*") if p.suffix in (".py", ".sql"))
    files += [root / "pyproject.toml", root / "uv.lock"]
    return _digest({p.relative_to(root).as_posix(): _file_sha256(p) for p in files})


def git_state(root: Path = ROOT) -> dict[str, Any]:
    """Commit and uncommitted paths. Without git nothing is claimed to be clean."""

    def run(*arguments: str) -> str:
        return subprocess.run(
            ["git", "-C", str(root), *arguments], capture_output=True, text=True, check=True
        ).stdout

    try:
        commit = run("rev-parse", "HEAD").strip()
        changed = run("status", "--porcelain", "--untracked-files=all").splitlines()
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "clean": False, "changed": []}
    return {"commit": commit, "clean": not changed, "changed": changed}


def environment(conn: psycopg.Connection) -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "postgresql": conn.execute("SHOW server_version").fetchone()[0],
        "pgvector": pgvector_version(conn),
        "packages": {name: version(name) for name in PACKAGES},
    }


def experiment(
    conn: psycopg.Connection,
    config: RetrievalConfig,
    *,
    models: dict[str, Any],
    manifest: dict[str, Any],
    temporal_plan: dict[str, Any],
    corpus_sha256: str,
    vectors: dict[str, Any] | None,
) -> dict[str, Any]:
    """``vectors``: ``VectorReport.fingerprint`` of the verified index; None: no strategy uses
    them."""
    identity = {
        "config": config.model_dump(),
        "config_sha256": config.sha256,
        "index_id": config.chunking.index_id,
        "normalizer_version": NORMALIZER_VERSION,
        "serializer_version": SERIALIZER_VERSION,
        "benchmark_version": manifest["benchmark_version"],
        "benchmark_files": manifest["files"],
        "catalog_sha256": _file_sha256(DEFAULT_CATALOG),
        "temporal_plan": temporal_plan,
        "corpus_sha256": corpus_sha256,
        "models": models,
        "vectors": vectors,
        "code_sha256": code_sha256(),
        "environment": environment(conn),
    }
    return {"digest": _digest(identity), "identity": identity, "working_tree": git_state()}
