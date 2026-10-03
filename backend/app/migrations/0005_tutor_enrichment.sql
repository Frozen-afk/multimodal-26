-- Tutor enrichment (SPEC §7.1, §8.1): the query category and the evidence it was decided from, the final category
-- of the answer, and the section heading a claim was written under. All NULL / '' for strict (course-only) runs.

ALTER TABLE retrievals
    ADD COLUMN category text CHECK (category IN ('course_supported', 'course_mentioned', 'course_related', 'off_topic')),
    ADD COLUMN evidence jsonb;      -- {concept_ids, strong_unit_ids, sources, locations, modalities, coverage, related}

-- May differ from the retrieval's category: an answer with no supported course claim is at most course_related.
ALTER TABLE answers
    ADD COLUMN category text CHECK (category IN ('course_supported', 'course_mentioned', 'course_related', 'off_topic'));

ALTER TABLE answer_claims ADD COLUMN section text NOT NULL DEFAULT '';
