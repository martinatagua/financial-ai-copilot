-- V2.2 retrieval units. Same schema as the ingestion: units cannot exist without their
-- documents and elements, and V1 tables are not touched.

-- One chunking + serialisation + normalisation configuration. Strategies are compared by
-- section_id, so several indexes can coexist.
CREATE TABLE v2_ingestion.retrieval_indexes (
    index_id            text        NOT NULL,
    chunking            jsonb       NOT NULL,
    serializer_version  text        NOT NULL,
    normalizer_version  text        NOT NULL,
    created_at          timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT retrieval_indexes_pkey PRIMARY KEY (index_id),
    CONSTRAINT retrieval_indexes_chunking_is_object CHECK (jsonb_typeof(chunking) = 'object')
);

-- Every execution: build, embed, search and evaluation.
CREATE TABLE v2_ingestion.retrieval_runs (
    run_id      uuid        NOT NULL,
    run_type    text        NOT NULL,
    status      text        NOT NULL,
    started_at  timestamptz NOT NULL DEFAULT now(),
    finished_at timestamptz,
    index_id    text,
    config      jsonb       NOT NULL,
    outcome     jsonb       NOT NULL DEFAULT '{}'::jsonb,
    CONSTRAINT retrieval_runs_pkey PRIMARY KEY (run_id),
    CONSTRAINT retrieval_runs_type_known
        CHECK (run_type IN ('BUILD', 'EMBED', 'SEARCH', 'EVALUATE')),
    CONSTRAINT retrieval_runs_status_known CHECK (status IN ('RUNNING', 'SUCCEEDED', 'FAILED')),
    CONSTRAINT retrieval_runs_finished_unless_running
        CHECK ((status = 'RUNNING') = (finished_at IS NULL)),
    CONSTRAINT retrieval_runs_config_is_object CHECK (jsonb_typeof(config) = 'object')
);
CREATE INDEX retrieval_runs_type_idx ON v2_ingestion.retrieval_runs (run_type, started_at);

CREATE TABLE v2_ingestion.retrieval_units (
    index_id                text        NOT NULL,
    retrieval_unit_id       text        NOT NULL,
    document_id             text        NOT NULL,
    document_version        text        NOT NULL,
    source_sha256           text        NOT NULL,
    application_id          text,
    application_key         text        GENERATED ALWAYS AS (COALESCE(application_id, '')) STORED,
    document_scope          text        NOT NULL,
    trust_level             text        NOT NULL,
    verification_status     text        NOT NULL,
    ingestion_status        text        NOT NULL,
    section_id              text        NOT NULL,
    section_path            text[]      NOT NULL,
    unit_kind               text        NOT NULL,
    chunk_index             integer     NOT NULL,
    position                integer     NOT NULL,
    content                 text        NOT NULL,
    content_sha256          text        NOT NULL,
    structure               jsonb,
    -- Extraction the unit comes from (parser and pipeline versions are in documents).
    document_content_sha256 text        NOT NULL,
    heading_search          text        NOT NULL,
    body_search             text        NOT NULL,
    exact_terms             text[]      NOT NULL,
    search_vector           tsvector    NOT NULL GENERATED ALWAYS AS (
        setweight(to_tsvector('spanish'::regconfig, heading_search), 'A')
        || setweight(to_tsvector('spanish'::regconfig, body_search), 'B')) STORED,
    run_id                  uuid        NOT NULL,
    created_at              timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT retrieval_units_pkey PRIMARY KEY (index_id, retrieval_unit_id),
    CONSTRAINT retrieval_units_document_key
        UNIQUE (index_id, retrieval_unit_id, document_id, document_version),
    CONSTRAINT retrieval_units_chunk_key
        UNIQUE (index_id, document_id, document_version, section_id, chunk_index),
    CONSTRAINT retrieval_units_index_fkey
        FOREIGN KEY (index_id) REFERENCES v2_ingestion.retrieval_indexes (index_id),
    CONSTRAINT retrieval_units_run_fkey
        FOREIGN KEY (run_id) REFERENCES v2_ingestion.retrieval_runs (run_id),
    -- A unit cannot differ from its document in source, scope, file, trust or verification.
    CONSTRAINT retrieval_units_document_fkey FOREIGN KEY (
        document_id, document_version, source_sha256, document_scope, trust_level,
        application_key, verification_status)
        REFERENCES v2_ingestion.documents (
            document_id, document_version, source_sha256, document_scope, trust_level,
            application_key, verification_status),
    -- It follows the document if that one is later sent to review.
    CONSTRAINT retrieval_units_status_fkey
        FOREIGN KEY (document_id, document_version, ingestion_status)
        REFERENCES v2_ingestion.documents (document_id, document_version, ingestion_status)
        ON UPDATE CASCADE,
    CONSTRAINT retrieval_units_kind_known CHECK (unit_kind IN ('TEXT', 'TABLE')),
    CONSTRAINT retrieval_units_content_not_blank CHECK (btrim(content) <> ''),
    CONSTRAINT retrieval_units_content_hash CHECK (
        content_sha256 = encode(sha256(convert_to(content, 'UTF8')), 'hex')),
    CONSTRAINT retrieval_units_structure_is_object CHECK (jsonb_typeof(structure) = 'object')
);
-- Serves the authorization filter, which runs before any ranking.
CREATE INDEX retrieval_units_authorization_idx
    ON v2_ingestion.retrieval_units (index_id, application_key, document_scope);
CREATE INDEX retrieval_units_search_idx
    ON v2_ingestion.retrieval_units USING gin (search_vector);
CREATE INDEX retrieval_units_terms_idx
    ON v2_ingestion.retrieval_units USING gin (exact_terms);
CREATE INDEX retrieval_units_content_idx ON v2_ingestion.retrieval_units (content_sha256);

CREATE TABLE v2_ingestion.retrieval_unit_elements (
    index_id          text    NOT NULL,
    retrieval_unit_id text    NOT NULL,
    document_id       text    NOT NULL,
    document_version  text    NOT NULL,
    element_id        text    NOT NULL,
    ordinal           integer NOT NULL,
    CONSTRAINT retrieval_unit_elements_pkey
        PRIMARY KEY (index_id, retrieval_unit_id, element_id),
    -- Both keys carry the document: a unit cannot link an element of another one.
    CONSTRAINT retrieval_unit_elements_unit_fkey
        FOREIGN KEY (index_id, retrieval_unit_id, document_id, document_version)
        REFERENCES v2_ingestion.retrieval_units (
            index_id, retrieval_unit_id, document_id, document_version) ON DELETE CASCADE,
    CONSTRAINT retrieval_unit_elements_element_fkey
        FOREIGN KEY (document_id, document_version, element_id)
        REFERENCES v2_ingestion.elements (document_id, document_version, element_id)
);

COMMENT ON TABLE v2_ingestion.retrieval_units IS
    'Chunks to retrieve. Searches filter by the live document row before ranking.';
