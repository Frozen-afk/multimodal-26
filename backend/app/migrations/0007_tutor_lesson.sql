-- Tutor lessons (SPEC §8.2): an enriched answer is a typed lesson whose parts point at shown claims.

-- lesson: the shown structure as the API returns it (parts, runs of claims, typed math blocks with their KaTeX status,
-- diagram walkthroughs). NULL for strict and refused answers. Claims stay the unit of verification in answer_claims.
-- repair_run_id: the `repair_lesson` run that reworded the parts left incomplete by rejected claims.
ALTER TABLE answers
    ADD COLUMN lesson jsonb,
    ADD COLUMN repair_run_id bigint REFERENCES model_runs;

-- shown_text: the claim as reworded by that run and checked again; NULL = `text` is shown as generated.
-- `text` always keeps what the generator wrote. A dropped claim is never reworded.
ALTER TABLE answer_claims
    ADD COLUMN shown_text text,
    ADD CONSTRAINT answer_claims_shown_text_check CHECK (shown_text IS NULL OR disposition <> 'dropped');
