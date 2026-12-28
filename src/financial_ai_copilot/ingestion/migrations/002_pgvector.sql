-- Enables pgvector. No vector column or index yet: the embedding model, and so the dimension,
-- is not chosen. A later table can reference v2_ingestion.elements (element_id).
-- The runner applies it only where the extension is installed on the server.
CREATE EXTENSION IF NOT EXISTS vector;
