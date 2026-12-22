-- The models a run used for PDF: library version and Hugging Face commit of each repository.
-- Empty for a run without PDF sources.
ALTER TABLE v2_ingestion.ingestion_runs
    ADD COLUMN pdf_models jsonb NOT NULL DEFAULT '{}'::jsonb,
    ADD CONSTRAINT ingestion_runs_pdf_models_is_object
        CHECK (jsonb_typeof(pdf_models) = 'object');
