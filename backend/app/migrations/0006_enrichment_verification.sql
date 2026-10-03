-- Enriched-claim verification (SPEC §8.1): a general-knowledge claim of an enriched tutor answer is shown only when a
-- separate verifier run judged it factually supported. The run, its level and the verdict are stored per claim.

ALTER TABLE verifications
    DROP CONSTRAINT verifications_target_kind_check,
    ADD CONSTRAINT verifications_target_kind_check
        CHECK (target_kind IN ('question', 'answer_claims', 'prereq_edges', 'enriched_claims'));

-- enrichment_verdict: NULL = the claim was never sent to the enrichment check (course claims, strict answers).
-- enrichment_verification_id: the batch's verifications row (its `level` is the claim's verification level);
-- NULL with a verdict = the verifier's output was unusable and the claim failed closed.
ALTER TABLE answer_claims
    ADD COLUMN enrichment_verdict text CHECK (enrichment_verdict IN ('supported', 'unsupported', 'contradicted')),
    ADD COLUMN enrichment_verification_id int REFERENCES verifications,
    -- A checked claim that was not found supported is never shown.
    ADD CONSTRAINT answer_claims_enrichment_check
        CHECK (enrichment_verdict IS NULL OR enrichment_verdict = 'supported' OR disposition = 'dropped'),
    ADD CONSTRAINT answer_claims_enrichment_run_check
        CHECK (enrichment_verification_id IS NULL OR enrichment_verdict IS NOT NULL);
