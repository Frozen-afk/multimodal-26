-- Topic and concept summaries for the Topics page (SPEC §6.4). One row per topic or concept of a taxonomy version:
-- a short overview written by the tutor pipeline (retrieval scoped to that node, brief mode, claim verification and
-- the enrichment check), so course sentences carry citations and general knowledge is fact-checked and labelled.
-- `summary` is the Answer as the client receives it; `answer_id` its stored provenance. Written by `summarize_topics`.
ALTER TABLE jobs DROP CONSTRAINT jobs_kind_check;
ALTER TABLE jobs ADD CONSTRAINT jobs_kind_check
    CHECK (kind IN ('ingest_source', 'crosslink', 'build_taxonomy', 'activate_taxonomy', 'fill_bank', 'transcribe_voice',
                    'generate_questions', 'summarize_topics'));

CREATE TABLE concept_summaries (
    concept_id   int PRIMARY KEY REFERENCES concepts ON DELETE CASCADE,
    status       text NOT NULL CHECK (status IN ('ready', 'failed')),
    summary      jsonb,                 -- Answer (claims, citations, lesson); NULL when failed
    answer_id    int REFERENCES answers ON DELETE SET NULL,
    error        text,
    created_at   timestamptz NOT NULL DEFAULT now(),
    CHECK ((status = 'ready') = (summary IS NOT NULL))
);
