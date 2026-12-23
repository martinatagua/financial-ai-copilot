-- V2.2 vector integrity. Each embedding carries the SHA-256 of its exact bytes and of its origin.
-- Needs the vector extension and migration 007.
--
-- The hash covers vector_send(). pgvector 1.0.0 is the version tested and pinned by CI; another one
-- is accepted only if it writes the same bytes, which is checked here before anything changes.

DO $$
BEGIN
    IF vector_send('[1,-2.5,0]'::vector) <> '\x000300003f800000c020000000000000'::bytea THEN
        RAISE EXCEPTION 'unsupported pgvector binary format: vector integrity cannot be applied';
    END IF;
END $$;

ALTER TABLE v2_ingestion.retrieval_embeddings
    ADD COLUMN parameters_sha256 text,
    ADD COLUMN embedding_sha256  text;

-- NOT VALID: every new or updated row must be sealed, and the older ones stay without being
-- declared good. They are found as UNSEALED when read; their hashes are never filled in.
ALTER TABLE v2_ingestion.retrieval_embeddings
    ADD CONSTRAINT retrieval_embeddings_sealed CHECK (
        parameters_sha256 IS NOT NULL
        AND embedding_sha256 IS NOT NULL
        AND embedding_sha256 = encode(sha256(
            convert_to(
                'fac-embedding/1' || E'\n' || content_sha256 || E'\n' || provider || E'\n'
                || model || E'\n' || embedding_space || E'\n' || input_type || E'\n'
                || dimension::text || E'\n' || parameters_sha256 || E'\n', 'UTF8')
            || vector_send(embedding)), 'hex')
    ) NOT VALID;
