-- V2.2 embeddings. Needs the vector extension (migration 002).
--
-- Content-addressed: the key is the hash of the embedded text, the model and the input type. The
-- same text with the same model is never paid twice, a changed text has another key, and vectors
-- of another model are never read. Access control is not here: it applies to the units, which are
-- joined to these rows after being filtered.

CREATE TABLE v2_ingestion.retrieval_embeddings (
    content_sha256  text         NOT NULL,
    model           text         NOT NULL,  -- name and version, e.g. embed-v5.0-pro
    input_type      text         NOT NULL,
    provider        text         NOT NULL,
    embedding_space text         NOT NULL,
    dimension       integer      NOT NULL,
    embedding       vector(1536) NOT NULL,
    run_id          uuid         NOT NULL,
    created_at      timestamptz  NOT NULL DEFAULT now(),
    CONSTRAINT retrieval_embeddings_pkey PRIMARY KEY (content_sha256, model, input_type),
    CONSTRAINT retrieval_embeddings_run_fkey
        FOREIGN KEY (run_id) REFERENCES v2_ingestion.retrieval_runs (run_id),
    CONSTRAINT retrieval_embeddings_hash_format CHECK (content_sha256 ~ '^[0-9a-f]{64}$'),
    CONSTRAINT retrieval_embeddings_input_type_known CHECK (input_type = 'search_document'),
    CONSTRAINT retrieval_embeddings_dimension_fixed CHECK (dimension = 1536)
);
-- No HNSW or IVFFlat: the search is exact while nothing shows an index would help.
