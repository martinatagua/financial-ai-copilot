"""V2.1 document ingestion: Docling conversion, provenance and PostgreSQL persistence.

Independent of V1: nothing here is imported by the V1 assistant, and V1 tables are never touched.
Submodules are imported explicitly, so that importing this package does not load Docling.
"""

# Bump it when the extraction rules change the elements produced for the same source.
PIPELINE_VERSION = "2"
