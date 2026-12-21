-- Financial AI Copilot: expedientes sintéticos (Incremento 5) y registros normativos
-- (Incremento 6). Idempotente: se puede ejecutar varias veces sin efectos adicionales. No
-- inserta, borra ni modifica datos. La tabla applications no cambia. request_traces no existe
-- todavía y pgvector no se habilita: la búsqueda es de texto completo con el diccionario
-- nativo 'spanish'.

CREATE TABLE IF NOT EXISTS applications (
    application_id      text        NOT NULL,
    assigned_analyst_id text        NOT NULL,
    record_data         jsonb       NOT NULL,
    created_at          timestamptz NOT NULL DEFAULT now(),
    updated_at          timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT applications_pkey PRIMARY KEY (application_id),
    -- ASCII digits only: PostgreSQL's [0-9] does not match non-ASCII digits.
    CONSTRAINT applications_application_id_format
        CHECK (application_id ~ '^SYN-APP-[0-9]{4}$'),
    CONSTRAINT applications_assigned_analyst_id_not_blank
        CHECK (btrim(assigned_analyst_id) <> ''),
    CONSTRAINT applications_record_data_is_object
        CHECK (jsonb_typeof(record_data) = 'object'),
    -- The record carries its own identifier; it must be present and match the key
    -- (a plain "=" would accept a missing identifier, because a NULL check passes).
    CONSTRAINT applications_record_data_id_matches
        CHECK ((record_data ->> 'application_id') IS NOT DISTINCT FROM application_id),
    -- The assignment is repository metadata, never part of the record.
    CONSTRAINT applications_record_data_without_assignment
        CHECK (NOT (record_data ? 'assigned_analyst_id')),
    CONSTRAINT applications_updated_after_created
        CHECK (updated_at >= created_at)
);

COMMENT ON TABLE applications IS
    'Synthetic application records (ApplicationRecord as JSON) and their analyst assignment.';
COMMENT ON COLUMN applications.assigned_analyst_id IS
    'Analyst authorised to read the record. Not part of record_data.';
COMMENT ON COLUMN applications.record_data IS
    'ApplicationRecord serialised in JSON mode: decimals as strings, unknown values as null.';

-- One row per source of docs/regulatory_synthetic/SOURCE_REGISTER.csv, loaded only by ingest_regulatory.
-- Dates are kept exactly as the register writes them (ISO date, PENDING or empty).
CREATE TABLE IF NOT EXISTS documents (
    source_id              text        NOT NULL,
    short_name             text        NOT NULL,
    official_title         text        NOT NULL,
    issuer                 text        NOT NULL,
    number                 text        NOT NULL,
    resolution_date        text        NOT NULL,
    publication_date       text        NOT NULL,
    effective_from         text        NOT NULL,
    effective_to           text        NOT NULL,
    mvp_applicability      text        NOT NULL,
    url_primary            text,
    verification_status    text        NOT NULL,
    used_as_grounding      boolean     NOT NULL,
    source_controls_passed boolean     NOT NULL,
    register_row           jsonb       NOT NULL,
    content_sha256         text        NOT NULL,
    register_sha256        text        NOT NULL,
    ingested_at            timestamptz NOT NULL DEFAULT now(),
    updated_at             timestamptz NOT NULL DEFAULT now(),
    CONSTRAINT documents_pkey PRIMARY KEY (source_id),
    CONSTRAINT documents_source_id_format CHECK (source_id ~ '^SRC-[A-Z0-9.-]+$'),
    CONSTRAINT documents_verification_status_known CHECK (verification_status IN
        ('VERIFIED', 'VERIFIED_INDIRECT', 'PARTIAL', 'PENDING_VERIFICATION')),
    -- A source passes the controls only if the register marks it as grounding and verified.
    CONSTRAINT documents_controls_require_grounding_and_verification CHECK (
        NOT source_controls_passed
        OR (used_as_grounding AND verification_status IN ('VERIFIED', 'VERIFIED_INDIRECT'))),
    CONSTRAINT documents_url_primary_https CHECK (url_primary IS NULL OR url_primary ~ '^https://'),
    CONSTRAINT documents_register_row_is_object CHECK (jsonb_typeof(register_row) = 'object'),
    CONSTRAINT documents_register_row_id_matches
        CHECK ((register_row ->> 'source_id') IS NOT DISTINCT FROM source_id),
    CONSTRAINT documents_content_sha256_format CHECK (content_sha256 ~ '^[0-9a-f]{64}$'),
    CONSTRAINT documents_register_sha256_format CHECK (register_sha256 ~ '^[0-9a-f]{64}$'),
    CONSTRAINT documents_updated_after_ingested CHECK (updated_at >= ingested_at)
);

-- One row per provision of docs/regulatory_synthetic/PROVISION_REGISTER.csv: no arbitrary chunking.
-- content is the register's normative_content, a summary (registry_summary), not a literal
-- transcription. Excluded provisions are kept for audit with their reasons, but only rows with
-- grounding_eligible = true may be retrieved as evidence.
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id             text        NOT NULL,
    provision_id         text        NOT NULL,
    source_id            text        NOT NULL,
    provision_ref        text        NOT NULL,
    content              text        NOT NULL,
    content_type         text        NOT NULL,
    regulatory_role      text        NOT NULL,
    subject_scope        text        NOT NULL,
    text_verification    text        NOT NULL,
    status_at_cutoff     text        NOT NULL,
    mvp_applicability    text        NOT NULL,
    effective_from       text        NOT NULL,
    effective_to         text        NOT NULL,
    effective_date_basis text        NOT NULL,
    effective_from_date  date,
    effective_to_date    date,
    source_integrity     text        NOT NULL,
    evidence_url         text,
    evidence_location    text        NOT NULL,
    used_as_grounding    boolean     NOT NULL,
    reference_date       date        NOT NULL,
    grounding_eligible   boolean     NOT NULL,
    exclusion_reasons    text[]      NOT NULL,
    register_row         jsonb       NOT NULL,
    content_sha256       text        NOT NULL,
    register_sha256      text        NOT NULL,
    ingested_at          timestamptz NOT NULL DEFAULT now(),
    updated_at           timestamptz NOT NULL DEFAULT now(),
    search_vector        tsvector    GENERATED ALWAYS AS (
        setweight(to_tsvector('spanish'::regconfig, provision_ref), 'A')
        || setweight(to_tsvector('spanish'::regconfig, content), 'B')) STORED,
    CONSTRAINT chunks_pkey PRIMARY KEY (chunk_id),
    CONSTRAINT chunks_provision_id_key UNIQUE (provision_id),
    CONSTRAINT chunks_source_id_fkey FOREIGN KEY (source_id) REFERENCES documents (source_id),
    CONSTRAINT chunks_provision_id_format CHECK (provision_id ~ '^PRV-[A-Z0-9.-]+$'),
    CONSTRAINT chunks_chunk_id_derived CHECK (chunk_id = 'CHK-' || provision_id),
    CONSTRAINT chunks_content_not_blank CHECK (btrim(content) <> ''),
    CONSTRAINT chunks_content_type_known
        CHECK (content_type IN ('registry_summary', 'verified_literal')),
    CONSTRAINT chunks_status_at_cutoff_known CHECK (status_at_cutoff IN ('IN_FORCE',
        'VIGENCIA_PENDIENTE', 'SCHEDULED', 'REPEALED', 'PENDING_VERIFICATION',
        'RECITAL_EVIDENCE')),
    CONSTRAINT chunks_evidence_url_https CHECK (evidence_url IS NULL OR evidence_url ~ '^https://'),
    CONSTRAINT chunks_exclusion_reasons_known CHECK (exclusion_reasons <@ ARRAY[
        'PROVISION_NOT_GROUNDING', 'SOURCE_NOT_GROUNDING', 'SOURCE_NOT_VERIFIED',
        'PROVISION_TEXT_NOT_VERIFIED', 'APPLICABILITY_BLOCKED', 'STATUS_NOT_IN_FORCE',
        'EFFECTIVE_FROM_NOT_VERIFIABLE', 'NOT_YET_EFFECTIVE', 'EFFECTIVE_TO_NOT_VERIFIABLE',
        'NO_LONGER_EFFECTIVE', 'NOT_IN_CURRENT_REGISTER']::text[]),
    CONSTRAINT chunks_eligible_iff_no_exclusion_reason
        CHECK (grounding_eligible = (cardinality(exclusion_reasons) = 0)),
    -- Defence in depth: an eligible row must be grounding, in force and dated at reference_date.
    CONSTRAINT chunks_eligible_requires_validity CHECK (
        NOT grounding_eligible
        OR (used_as_grounding
            AND status_at_cutoff = 'IN_FORCE'
            AND text_verification IN ('VERIFIED_TEXT', 'VERIFIED_INDIRECT')
            AND mvp_applicability <> 'BLOCKED'
            AND effective_from_date IS NOT NULL
            AND effective_from_date <= reference_date
            AND (effective_to_date IS NULL OR effective_to_date >= reference_date))),
    CONSTRAINT chunks_register_row_is_object CHECK (jsonb_typeof(register_row) = 'object'),
    CONSTRAINT chunks_register_row_id_matches
        CHECK ((register_row ->> 'provision_id') IS NOT DISTINCT FROM provision_id),
    CONSTRAINT chunks_content_sha256_format CHECK (content_sha256 ~ '^[0-9a-f]{64}$'),
    CONSTRAINT chunks_register_sha256_format CHECK (register_sha256 ~ '^[0-9a-f]{64}$'),
    CONSTRAINT chunks_updated_after_ingested CHECK (updated_at >= ingested_at)
);

-- Lookup of the chunks of a source (also serves the foreign key).
CREATE INDEX IF NOT EXISTS chunks_source_id_idx ON chunks (source_id);
-- Full-text search over provision_ref and content with the native 'spanish' configuration.
CREATE INDEX IF NOT EXISTS chunks_search_vector_idx ON chunks USING gin (search_vector);
-- Only eligible rows: the set every retrieval is restricted to.
CREATE INDEX IF NOT EXISTS chunks_grounding_eligible_idx
    ON chunks (provision_id) WHERE grounding_eligible;

COMMENT ON TABLE documents IS
    'Sources of the synthetic SOURCE_REGISTER.csv (register values copied verbatim). Loaded by ingest_regulatory.';
COMMENT ON COLUMN documents.source_controls_passed IS
    'used_as_grounding = true and verification_status VERIFIED or VERIFIED_INDIRECT.';
COMMENT ON TABLE chunks IS
    'One row per provision of the synthetic PROVISION_REGISTER.csv. Excluded rows are kept only for audit.';
COMMENT ON COLUMN chunks.content IS
    'normative_content of the register: a summary (registry_summary), not a literal quote.';
COMMENT ON COLUMN chunks.grounding_eligible IS
    'True only when exclusion_reasons is empty at reference_date (the fixed 2026-12-18).';
