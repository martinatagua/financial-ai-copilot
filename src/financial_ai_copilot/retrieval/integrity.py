"""Whether an indexed document still is the canonical source that V2.1 catalogues.

The canonical source of a version is its entry in the V2.1 source catalogue: the file named there,
with the catalogued SHA-256. A stored document that no longer matches it is not used as a policy.
Nothing here writes, converts or ingests again.
"""

from dataclasses import dataclass
from pathlib import Path

from financial_ai_copilot.ingestion import catalog as catalogue


@dataclass(frozen=True)
class CanonicalSources:
    """The catalogue and root that the server ingested from. Both are server settings."""

    catalog_path: Path = catalogue.DEFAULT_CATALOG
    root: Path = catalogue.ROOT

    def policy_ids(self) -> frozenset[str]:
        """The identifiers of the catalogued policies. An unreadable catalogue raises
        ``CatalogError``."""
        return frozenset(
            e.document_id
            for e in catalogue.load_catalog(self.catalog_path).documents
            if e.document_type == "INTERNAL_POLICY"
        )

    def mismatches(self, stored: dict[tuple[str, str], str]) -> set[tuple[str, str]]:
        """The (document, version) whose stored source hash is not the canonical one. A version
        that is not catalogued, or whose file is missing or altered, cannot be verified and counts
        as a mismatch. An unreadable catalogue raises ``CatalogError``."""
        entries = {
            (e.document_id, e.document_version): e
            for e in catalogue.load_catalog(self.catalog_path).documents
        }
        wrong = set()
        for key, source_sha256 in stored.items():
            entry = entries.get(key)
            if entry is None or entry.source_sha256 != source_sha256:
                wrong.add(key)
                continue
            try:
                catalogue.read_source(entry, self.root)  # the file has the catalogued hash
            except catalogue.CatalogError:
                wrong.add(key)
        return wrong
