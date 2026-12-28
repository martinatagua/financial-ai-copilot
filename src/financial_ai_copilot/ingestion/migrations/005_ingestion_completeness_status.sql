-- Completeness of an ingestion: a document with content that was not read is never INGESTED.
--
--   INGESTED      processed within the supported capabilities, no sign of loss
--   NEEDS_REVIEW  elements stored, but something was not read or cannot be judged
--   BLOCKED       not safely processable: the record and its warnings, no elements
--
-- The warnings that justify a state are rows of their own, and the database itself refuses a
-- state that contradicts them.

-- ------------------------------------------------------------------------------- documents
ALTER TABLE v2_ingestion.documents
    DROP CONSTRAINT documents_ingestion_status_known,
    DROP CONSTRAINT documents_has_elements,
    ADD CONSTRAINT documents_ingestion_status_known
        CHECK (ingestion_status IN ('INGESTED', 'NEEDS_REVIEW', 'BLOCKED')),
    ADD CONSTRAINT documents_elements_match_status CHECK (
        (ingestion_status = 'BLOCKED') = (element_count = 0)
        AND (ingestion_status <> 'BLOCKED' OR (table_count = 0 AND cell_count = 0))),
    -- Target of the elements' status foreign key.
    ADD CONSTRAINT documents_status_key
        UNIQUE (document_id, document_version, ingestion_status);

-- -------------------------------------------------------------------------------- elements
-- Every element shows the state of its document. The foreign key keeps them equal, and as
-- BLOCKED is not allowed here, a BLOCKED document cannot hold any element.
ALTER TABLE v2_ingestion.elements
    ADD COLUMN ingestion_status text NOT NULL DEFAULT 'INGESTED';

ALTER TABLE v2_ingestion.elements
    ALTER COLUMN ingestion_status DROP DEFAULT,  -- from now on it is always explicit
    DROP CONSTRAINT elements_type_known,
    ADD CONSTRAINT elements_type_known CHECK (element_type IN
        ('HEADING', 'PARAGRAPH', 'LIST', 'LIST_ITEM', 'CODE', 'TABLE', 'CELL', 'FIGURE',
         'UNREAD_TABLE')),
    ADD CONSTRAINT elements_ingestion_status_readable
        CHECK (ingestion_status IN ('INGESTED', 'NEEDS_REVIEW')),
    -- A graphic or an unreadable table is by definition content that was not read.
    ADD CONSTRAINT elements_unread_needs_review CHECK (
        element_type NOT IN ('FIGURE', 'UNREAD_TABLE') OR ingestion_status = 'NEEDS_REVIEW'),
    ADD CONSTRAINT elements_status_fkey
        FOREIGN KEY (document_id, document_version, ingestion_status)
        REFERENCES v2_ingestion.documents (document_id, document_version, ingestion_status)
        ON UPDATE CASCADE;

-- -------------------------------------------------------------------------------- warnings
CREATE TABLE v2_ingestion.document_warnings (
    warning_id          bigint      GENERATED ALWAYS AS IDENTITY,
    document_id         text        NOT NULL,
    document_version    text        NOT NULL,
    warning_code        text        NOT NULL,
    category            text        NOT NULL GENERATED ALWAYS AS (CASE
        WHEN warning_code IN ('SCANNED_PAGE', 'PAGE_WITHOUT_TEXT', 'UNSUPPORTED_CONTENT')
            THEN 'BLOCKING'
        WHEN warning_code IN ('UNREAD_IMAGE', 'EMPTY_TABLE', 'GRAPHIC_CONTENT')
            THEN 'UNREAD_ELEMENT'
        ELSE 'COMPLETENESS'
    END) STORED,
    object_type         text        NOT NULL,
    reason              text        NOT NULL,
    page_no             integer,
    element_id          text,
    image_coverage      numeric(5, 4),  -- share of the page covered by images
    details             jsonb       NOT NULL DEFAULT '{}'::jsonb,
    run_id              uuid,  -- run that first recorded it; NULL if this migration did
    created_at          timestamptz NOT NULL DEFAULT now(),
    resolution_status   text        NOT NULL DEFAULT 'PENDING',
    CONSTRAINT document_warnings_pkey PRIMARY KEY (warning_id),
    CONSTRAINT document_warnings_once UNIQUE NULLS NOT DISTINCT
        (document_id, document_version, warning_code, page_no, element_id, reason, details),
    CONSTRAINT document_warnings_document_fkey FOREIGN KEY (document_id, document_version)
        REFERENCES v2_ingestion.documents (document_id, document_version),
    CONSTRAINT document_warnings_element_fkey
        FOREIGN KEY (document_id, document_version, element_id)
        REFERENCES v2_ingestion.elements (document_id, document_version, element_id),
    CONSTRAINT document_warnings_run_fkey
        FOREIGN KEY (run_id) REFERENCES v2_ingestion.ingestion_runs (run_id),
    CONSTRAINT document_warnings_code_known CHECK (warning_code IN (
        'SCANNED_PAGE', 'PAGE_WITHOUT_TEXT', 'UNSUPPORTED_CONTENT', 'UNREAD_IMAGE',
        'EMPTY_TABLE', 'GRAPHIC_CONTENT', 'UNEXTRACTED_TEXT', 'UNSTORED_LINK',
        'EXTRACTION_CHANGED', 'LEGACY_WARNING')),
    CONSTRAINT document_warnings_object_known CHECK (object_type IN
        ('DOCUMENT', 'PAGE', 'IMAGE', 'TABLE', 'PICTURE', 'CHART', 'TEXT', 'LINK')),
    CONSTRAINT document_warnings_has_reason CHECK (reason <> ''),
    CONSTRAINT document_warnings_page_positive CHECK (page_no > 0),
    CONSTRAINT document_warnings_coverage_share CHECK (image_coverage BETWEEN 0 AND 1),
    CONSTRAINT document_warnings_details_object CHECK (jsonb_typeof(details) = 'object'),
    -- There is no review mechanism yet: nothing can resolve a warning.
    CONSTRAINT document_warnings_resolution_known CHECK (resolution_status = 'PENDING')
);

-- ------------------------------------------------------------------------------------ runs
ALTER TABLE v2_ingestion.ingestion_runs
    ADD COLUMN documents_needs_review integer NOT NULL DEFAULT 0,
    ADD COLUMN documents_blocked integer NOT NULL DEFAULT 0,
    ADD COLUMN documents_failed integer NOT NULL DEFAULT 0,
    DROP CONSTRAINT ingestion_runs_status_known,
    -- COMPLETED_WITH_REJECTIONS stays only for the runs recorded before this migration.
    ADD CONSTRAINT ingestion_runs_status_known CHECK (status IN (
        'RUNNING', 'SUCCEEDED', 'COMPLETED_WITH_WARNINGS', 'PARTIAL', 'FAILED',
        'COMPLETED_WITH_REJECTIONS')),
    ADD CONSTRAINT ingestion_runs_status_matches_counts CHECK (CASE status
        WHEN 'SUCCEEDED' THEN
            documents_needs_review + documents_blocked + documents_rejected
                + documents_failed = 0
        WHEN 'COMPLETED_WITH_WARNINGS' THEN
            documents_needs_review > 0
            AND documents_blocked + documents_rejected + documents_failed = 0
        WHEN 'PARTIAL' THEN documents_blocked + documents_rejected + documents_failed > 0
        ELSE true
    END);

-- ------------------------------------------------------- documents stored before this one
-- Only on evidence; a document without it keeps INGESTED.
-- Evidence 1: a warning that an earlier run recorded about the same source.
INSERT INTO v2_ingestion.document_warnings (
    document_id, document_version, warning_code, object_type, reason, page_no, image_coverage,
    details)
SELECT DISTINCT
       d.document_id, d.document_version, 'LEGACY_WARNING',
       CASE WHEN w.message ~ '^page [0-9]+: images' THEN 'IMAGE' ELSE 'DOCUMENT' END,
       w.message,
       substring(w.message FROM '^page ([0-9]+):')::integer,
       round(substring(w.message FROM 'covering ([0-9.]+)% of the page')::numeric / 100, 4),
       '{"origin": "ingestion_runs.results"}'::jsonb
  FROM v2_ingestion.ingestion_runs r
 CROSS JOIN LATERAL jsonb_array_elements(r.results) AS result
 CROSS JOIN LATERAL jsonb_array_elements(
           COALESCE(result -> 'warnings', '[]'::jsonb)) AS warning
 CROSS JOIN LATERAL (SELECT warning #>> '{}' AS message) AS w
  JOIN v2_ingestion.documents d
    ON d.document_id || '/' || d.document_version = result ->> 'document'
   AND r.input_hashes ->> (result ->> 'document') = d.source_sha256
 WHERE result ->> 'outcome' IN ('PROCESSED', 'SKIPPED')
   AND jsonb_typeof(warning) = 'string';

-- Evidence 2: a stored PDF table without any content.
INSERT INTO v2_ingestion.document_warnings (
    document_id, document_version, warning_code, object_type, reason, page_no, element_id,
    details)
SELECT t.document_id, t.document_version, 'EMPTY_TABLE', 'TABLE',
       'a stored table has no content', t.page_no, t.element_id,
       '{"origin": "stored elements"}'::jsonb
  FROM v2_ingestion.elements t
  JOIN v2_ingestion.documents d
    ON d.document_id = t.document_id AND d.document_version = t.document_version
 WHERE d.source_format = 'PDF'
   AND t.element_type = 'TABLE'
   AND NOT EXISTS (
       SELECT 1 FROM v2_ingestion.elements c
        WHERE c.document_id = t.document_id AND c.document_version = t.document_version
          AND c.parent_element_id = t.element_id AND c.element_type = 'CELL'
          AND btrim(c.text) <> '');

UPDATE v2_ingestion.documents d
   SET ingestion_status = 'NEEDS_REVIEW'
 WHERE EXISTS (
       SELECT 1 FROM v2_ingestion.document_warnings w
        WHERE w.document_id = d.document_id AND w.document_version = d.document_version);

-- A table without rows or columns is not an empty financial table: it is UNREAD_TABLE. NOT VALID
-- because the rows reclassified above are kept as they were stored.
ALTER TABLE v2_ingestion.elements
    ADD CONSTRAINT elements_table_not_empty
        CHECK (element_type <> 'TABLE' OR (n_rows > 0 AND n_cols > 0)) NOT VALID;

-- ------------------------------------------------------------------- what may change, and how
CREATE FUNCTION v2_ingestion.refuse_status_change() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF NEW.ingestion_status IS DISTINCT FROM OLD.ingestion_status
       AND NOT (OLD.ingestion_status = 'INGESTED' AND NEW.ingestion_status = 'NEEDS_REVIEW') THEN
        RAISE EXCEPTION USING ERRCODE = 'check_violation', MESSAGE = format(
            'document %s/%s cannot go from %s to %s', OLD.document_id, OLD.document_version,
            OLD.ingestion_status, NEW.ingestion_status);
    END IF;
    RETURN NEW;
END $$;

CREATE TRIGGER documents_status_transition
    BEFORE UPDATE OF ingestion_status ON v2_ingestion.documents
    FOR EACH ROW EXECUTE FUNCTION v2_ingestion.refuse_status_change();

-- Checked at commit, when the document, its elements and its warnings are all in.
CREATE FUNCTION v2_ingestion.check_completeness() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    status text;
    warnings integer;
    blocking integer;
BEGIN
    SELECT ingestion_status INTO status FROM v2_ingestion.documents
     WHERE document_id = NEW.document_id AND document_version = NEW.document_version;
    IF status IS NULL THEN
        RETURN NULL;  -- removed in the same transaction
    END IF;
    SELECT count(*), count(*) FILTER (WHERE category = 'BLOCKING') INTO warnings, blocking
      FROM v2_ingestion.document_warnings
     WHERE document_id = NEW.document_id AND document_version = NEW.document_version;
    IF (status = 'INGESTED' AND warnings > 0)
       OR (status = 'NEEDS_REVIEW' AND warnings = 0)
       OR (status = 'BLOCKED' AND blocking = 0) THEN
        RAISE EXCEPTION USING ERRCODE = 'check_violation', MESSAGE = format(
            'document %s/%s cannot be %s with %s warnings, %s of them blocking',
            NEW.document_id, NEW.document_version, status, warnings, blocking);
    END IF;
    RETURN NULL;
END $$;

CREATE CONSTRAINT TRIGGER documents_completeness
    AFTER INSERT OR UPDATE ON v2_ingestion.documents
    DEFERRABLE INITIALLY DEFERRED
    FOR EACH ROW EXECUTE FUNCTION v2_ingestion.check_completeness();

CREATE CONSTRAINT TRIGGER document_warnings_completeness
    AFTER INSERT ON v2_ingestion.document_warnings
    DEFERRABLE INITIALLY DEFERRED
    FOR EACH ROW EXECUTE FUNCTION v2_ingestion.check_completeness();

CREATE FUNCTION v2_ingestion.refuse_warning_change() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION USING
        ERRCODE = 'check_violation', MESSAGE = 'warnings are never modified or deleted';
END $$;

CREATE TRIGGER document_warnings_append_only
    BEFORE UPDATE OR DELETE ON v2_ingestion.document_warnings
    FOR EACH ROW EXECUTE FUNCTION v2_ingestion.refuse_warning_change();

-- A run starts RUNNING, ends once, and cannot claim more than the documents show.
CREATE FUNCTION v2_ingestion.check_run_transition() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    accepted text[];
BEGIN
    IF TG_OP = 'INSERT' THEN
        IF NEW.status <> 'RUNNING' THEN
            RAISE EXCEPTION USING
                ERRCODE = 'check_violation', MESSAGE = 'a run starts as RUNNING';
        END IF;
        RETURN NEW;
    END IF;
    IF OLD.status <> 'RUNNING' OR NEW.status = 'COMPLETED_WITH_REJECTIONS' THEN
        RAISE EXCEPTION USING ERRCODE = 'check_violation', MESSAGE = format(
            'a run cannot go from %s to %s', OLD.status, NEW.status);
    END IF;
    accepted := CASE NEW.status
        WHEN 'SUCCEEDED' THEN ARRAY['INGESTED']
        WHEN 'COMPLETED_WITH_WARNINGS' THEN ARRAY['INGESTED', 'NEEDS_REVIEW']
    END;
    IF accepted IS NOT NULL AND EXISTS (
        SELECT 1
          FROM jsonb_each_text(NEW.input_hashes) AS i
          LEFT JOIN v2_ingestion.documents d
            ON d.document_id || '/' || d.document_version = i.key
           AND d.source_sha256 = i.value
         WHERE d.ingestion_status IS NULL OR d.ingestion_status <> ALL (accepted)) THEN
        RAISE EXCEPTION USING ERRCODE = 'check_violation', MESSAGE = format(
            'a run cannot be %s: some of its documents are not in that state', NEW.status);
    END IF;
    RETURN NEW;
END $$;

CREATE TRIGGER ingestion_runs_transition
    BEFORE INSERT OR UPDATE ON v2_ingestion.ingestion_runs
    FOR EACH ROW EXECUTE FUNCTION v2_ingestion.check_run_transition();

COMMENT ON TABLE v2_ingestion.document_warnings IS
    'Why a document is not INGESTED. A retriever must only use INGESTED documents.';
COMMENT ON COLUMN v2_ingestion.elements.ingestion_status IS
    'State of the document. NEEDS_REVIEW elements are not part of a fully processed source.';
