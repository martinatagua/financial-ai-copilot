-- H4: origin, document type and verification status are constrained, and every element carries
-- the verification status of its document.

ALTER TABLE v2_ingestion.documents ADD COLUMN document_type text;

-- Rows stored before this migration take their type from the server catalogue, which the runner
-- passes in this setting, and only if version AND source hash match. Nothing is guessed.
UPDATE v2_ingestion.documents d
   SET document_type = c.value ->> 'document_type'
  FROM jsonb_each(
           COALESCE(NULLIF(current_setting('v2_ingestion.catalog', true), ''), '{}')::jsonb) AS c
 WHERE c.key = d.document_id || '/' || d.document_version
   AND c.value ->> 'source_sha256' = d.source_sha256;

-- There is no VERIFIED status: nothing verifies financial content yet.
CREATE FUNCTION v2_ingestion.classification_is_valid(
    document_type text, document_scope text, origin text, verification_status text)
RETURNS boolean LANGUAGE sql IMMUTABLE AS $$
    SELECT COALESCE(CASE
        WHEN document_type = 'INTERNAL_POLICY' THEN
            document_scope = 'SHARED' AND origin = 'INTERNAL_POLICY'
            AND verification_status = 'NOT_APPLICABLE'
        ELSE
            document_scope = 'APPLICATION' AND verification_status = 'NOT_VERIFIED'
            AND CASE
                WHEN document_type = 'CREDIT_FILE' THEN origin = 'INTERNAL_CREDIT_FILE'
                WHEN document_type IN
                    ('BALANCE_SHEET', 'INCOME_STATEMENT', 'CASH_FLOW', 'DEBT_SCHEDULE')
                    THEN origin IN ('APPLICANT_SUBMITTED', 'EXTERNAL_PROVIDER', 'UNCLASSIFIED')
                WHEN document_type = 'FIELD_VISIT_REPORT'
                    THEN origin IN ('EXTERNAL_PROVIDER', 'INTERNAL_CREDIT_FILE', 'UNCLASSIFIED')
                ELSE false
            END
    END, false)
$$;

-- Existing data is checked first, so that a failure names the documents.
DO $$
DECLARE
    offenders text;
BEGIN
    SELECT string_agg(
               format('%s/%s (type %s, origin %s, %s)', document_id, document_version,
                      COALESCE(document_type, 'unknown: not in the catalogue'), origin,
                      verification_status),
               '; ' ORDER BY document_id, document_version)
      INTO offenders
      FROM v2_ingestion.documents
     WHERE NOT v2_ingestion.classification_is_valid(
               document_type, document_scope, origin, verification_status);
    IF offenders IS NOT NULL THEN
        RAISE EXCEPTION USING
            ERRCODE = 'check_violation',
            MESSAGE = 'stored documents with an invalid classification: ' || offenders;
    END IF;
END $$;

ALTER TABLE v2_ingestion.documents
    ALTER COLUMN document_type SET NOT NULL,
    ADD CONSTRAINT documents_document_type_known CHECK (document_type IN (
        'INTERNAL_POLICY', 'CREDIT_FILE', 'BALANCE_SHEET', 'INCOME_STATEMENT', 'CASH_FLOW',
        'DEBT_SCHEDULE', 'FIELD_VISIT_REPORT')),
    ADD CONSTRAINT documents_origin_known CHECK (origin IN (
        'INTERNAL_POLICY', 'INTERNAL_CREDIT_FILE', 'APPLICANT_SUBMITTED', 'EXTERNAL_PROVIDER',
        'UNCLASSIFIED')),
    ADD CONSTRAINT documents_verification_status_known
        CHECK (verification_status IN ('NOT_VERIFIED', 'NOT_APPLICABLE')),
    ADD CONSTRAINT documents_classification_valid
        CHECK (v2_ingestion.classification_is_valid(
            document_type, document_scope, origin, verification_status));

-- Propagated like trust_level, with the same guarantee: the composite foreign key makes it
-- impossible for an element to differ from its document.
ALTER TABLE v2_ingestion.elements ADD COLUMN verification_status text;

UPDATE v2_ingestion.elements e
   SET verification_status = d.verification_status
  FROM v2_ingestion.documents d
 WHERE d.document_id = e.document_id AND d.document_version = e.document_version;

ALTER TABLE v2_ingestion.elements
    ALTER COLUMN verification_status SET NOT NULL,
    DROP CONSTRAINT elements_document_fkey;

ALTER TABLE v2_ingestion.documents
    DROP CONSTRAINT documents_inherited_key,
    ADD CONSTRAINT documents_inherited_key UNIQUE (
        document_id, document_version, source_sha256, document_scope, trust_level,
        application_key, verification_status);

ALTER TABLE v2_ingestion.elements
    ADD CONSTRAINT elements_document_fkey FOREIGN KEY (
        document_id, document_version, source_sha256, document_scope, trust_level,
        application_key, verification_status)
        REFERENCES v2_ingestion.documents (
            document_id, document_version, source_sha256, document_scope, trust_level,
            application_key, verification_status);

COMMENT ON COLUMN v2_ingestion.elements.verification_status IS
    'Whether the content was verified. NOT_VERIFIED figures must be presented as such.';
