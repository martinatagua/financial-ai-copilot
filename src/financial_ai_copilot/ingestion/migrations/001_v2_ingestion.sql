-- V2.1 document ingestion. Everything lives in its own schema: V1 tables are not touched.
-- Applied once and recorded in v2_ingestion.schema_migrations (the runner creates the schema).

CREATE TABLE v2_ingestion.ingestion_runs (
    run_id              uuid        NOT NULL,
    started_at          timestamptz NOT NULL DEFAULT now(),
    finished_at         timestamptz,
    status              text        NOT NULL,
    pipeline_version    text        NOT NULL,
    schema_version      text        NOT NULL,
    docling_version     text        NOT NULL,
    docling_core_version text       NOT NULL,
    input_hashes        jsonb       NOT NULL,
    documents_processed integer     NOT NULL DEFAULT 0,
    documents_skipped   integer     NOT NULL DEFAULT 0,
    documents_rejected  integer     NOT NULL DEFAULT 0,
    elements_extracted  integer     NOT NULL DEFAULT 0,
    results             jsonb       NOT NULL DEFAULT '[]'::jsonb,
    errors              jsonb       NOT NULL DEFAULT '[]'::jsonb,
    CONSTRAINT ingestion_runs_pkey PRIMARY KEY (run_id),
    CONSTRAINT ingestion_runs_status_known
        CHECK (status IN ('RUNNING', 'SUCCEEDED', 'COMPLETED_WITH_REJECTIONS', 'FAILED')),
    CONSTRAINT ingestion_runs_finished_unless_running
        CHECK ((status = 'RUNNING') = (finished_at IS NULL))
);

-- One row per immutable document version. A row exists only if its elements were all stored
-- in the same transaction.
CREATE TABLE v2_ingestion.documents (
    document_id         text        NOT NULL,
    document_version    text        NOT NULL,
    source_path         text        NOT NULL,
    source_sha256       text        NOT NULL,
    source_format       text        NOT NULL,
    document_scope      text        NOT NULL,
    application_id      text,
    application_key     text        GENERATED ALWAYS AS (COALESCE(application_id, '')) STORED,
    trust_level         text        NOT NULL DEFAULT 'UNTRUSTED',
    origin              text        NOT NULL,
    verification_status text        NOT NULL,
    published_at        date,
    effective_from      date,
    effective_to        date,
    parser_name         text        NOT NULL,
    parser_version      text        NOT NULL,
    pipeline_version    text        NOT NULL,
    ingestion_status    text        NOT NULL,
    element_count       integer     NOT NULL,
    table_count         integer     NOT NULL,
    cell_count          integer     NOT NULL,
    content_sha256      text        NOT NULL,
    run_id              uuid        NOT NULL,
    ingested_at         timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT documents_pkey PRIMARY KEY (document_id, document_version),
    -- Target of the elements' foreign key: an element cannot differ from its document.
    CONSTRAINT documents_inherited_key UNIQUE (
        document_id, document_version, source_sha256, document_scope, trust_level,
        application_key),
    CONSTRAINT documents_run_fkey
        FOREIGN KEY (run_id) REFERENCES v2_ingestion.ingestion_runs (run_id),
    CONSTRAINT documents_source_sha256_format CHECK (source_sha256 ~ '^[0-9a-f]{64}$'),
    CONSTRAINT documents_content_sha256_format CHECK (content_sha256 ~ '^[0-9a-f]{64}$'),
    CONSTRAINT documents_source_format_known CHECK (source_format IN ('MARKDOWN', 'PDF')),
    CONSTRAINT documents_scope_known CHECK (document_scope IN ('APPLICATION', 'SHARED')),
    CONSTRAINT documents_application_id_format
        CHECK (application_id ~ '^SYN-APP-[0-9]{4}$'),
    CONSTRAINT documents_scope_matches_application
        CHECK ((document_scope = 'APPLICATION') = (application_id IS NOT NULL)),
    CONSTRAINT documents_trust_level_known CHECK (trust_level IN ('TRUSTED', 'UNTRUSTED')),
    CONSTRAINT documents_trusted_needs_controlled_origin CHECK (
        trust_level <> 'TRUSTED'
        OR origin IN ('INTERNAL_POLICY', 'INTERNAL_CREDIT_FILE', 'APPLICANT_SUBMITTED')),
    CONSTRAINT documents_validity_order CHECK (effective_to >= effective_from),
    CONSTRAINT documents_ingestion_status_known CHECK (ingestion_status = 'INGESTED'),
    CONSTRAINT documents_has_elements CHECK (element_count > 0)
);

CREATE TABLE v2_ingestion.elements (
    element_id          text        NOT NULL,
    document_id         text        NOT NULL,
    document_version    text        NOT NULL,
    source_sha256       text        NOT NULL,
    application_id      text,
    application_key     text        GENERATED ALWAYS AS (COALESCE(application_id, '')) STORED,
    document_scope      text        NOT NULL,
    trust_level         text        NOT NULL,
    element_type        text        NOT NULL,
    sequence_no         integer     NOT NULL,
    parent_element_id   text,
    section_id          text,
    section_path        text[]      NOT NULL,
    text                text        NOT NULL,
    table_id            text,
    row_id              text,
    column_id           text,
    row_idx             integer,
    col_idx             integer,
    row_span            integer,
    col_span            integer,
    is_column_header    boolean,
    is_row_header       boolean,
    n_rows              integer,
    n_cols              integer,
    unit                text,
    page_no             integer,
    bbox                jsonb,
    source_line_start   integer,
    source_line_end     integer,
    provenance          jsonb       NOT NULL,
    CONSTRAINT elements_pkey PRIMARY KEY (element_id),
    CONSTRAINT elements_in_document_key UNIQUE (document_id, document_version, element_id),
    CONSTRAINT elements_sequence_key UNIQUE (document_id, document_version, sequence_no),
    CONSTRAINT elements_document_fkey FOREIGN KEY (
        document_id, document_version, source_sha256, document_scope, trust_level,
        application_key)
        REFERENCES v2_ingestion.documents (
            document_id, document_version, source_sha256, document_scope, trust_level,
            application_key),
    CONSTRAINT elements_parent_fkey
        FOREIGN KEY (document_id, document_version, parent_element_id)
        REFERENCES v2_ingestion.elements (document_id, document_version, element_id),
    CONSTRAINT elements_type_known CHECK (element_type IN
        ('HEADING', 'PARAGRAPH', 'LIST', 'LIST_ITEM', 'CODE', 'TABLE', 'CELL')),
    CONSTRAINT elements_sequence_positive CHECK (sequence_no > 0),
    CONSTRAINT elements_table_shape CHECK (
        element_type <> 'TABLE'
        OR (table_id IS NOT NULL AND n_rows IS NOT NULL AND n_cols IS NOT NULL)),
    CONSTRAINT elements_cell_position CHECK (
        element_type <> 'CELL'
        OR (table_id IS NOT NULL AND parent_element_id IS NOT NULL
            AND row_idx IS NOT NULL AND col_idx IS NOT NULL
            AND row_idx >= 0 AND row_idx < n_rows AND col_idx >= 0 AND col_idx < n_cols)),
    CONSTRAINT elements_page_positive CHECK (page_no > 0),
    CONSTRAINT elements_lines_order CHECK (source_line_end >= source_line_start),
    CONSTRAINT elements_bbox_is_object CHECK (jsonb_typeof(bbox) = 'object'),
    CONSTRAINT elements_provenance_is_object CHECK (jsonb_typeof(provenance) = 'object')
);

CREATE UNIQUE INDEX elements_cell_key
    ON v2_ingestion.elements (document_id, document_version, table_id, row_idx, col_idx)
    WHERE element_type = 'CELL';
CREATE INDEX elements_section_idx
    ON v2_ingestion.elements (document_id, document_version, section_id);
-- A future retriever must filter by file BEFORE ranking; this serves that filter.
CREATE INDEX elements_authorization_idx
    ON v2_ingestion.elements (application_key, document_scope);

COMMENT ON TABLE v2_ingestion.documents IS
    'Catalogued synthetic document versions. Metadata comes from the source catalogue only.';
COMMENT ON COLUMN v2_ingestion.documents.trust_level IS
    'Confidence in the provenance. Never permission to follow instructions found in the text.';
COMMENT ON TABLE v2_ingestion.elements IS
    'Extracted elements with provenance. element_id is stable: future embeddings reference it.';
