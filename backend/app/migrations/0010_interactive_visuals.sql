-- Interactive visuals (SPEC §8.3): an optional typed visual attached to a tutor answer after the answer is shown.
-- It is built from the answer's shown, verified claims and checked by a separate verifier run. Nothing here is read by
-- the learner model, grading, assessments, question generation or retrieval.

ALTER TABLE verifications
    DROP CONSTRAINT verifications_target_kind_check,
    ADD CONSTRAINT verifications_target_kind_check
        CHECK (target_kind IN ('question', 'answer_claims', 'prereq_edges', 'enriched_claims', 'interactive_visual'));

-- One row per answer, written once. status: ready = `spec` is the validated visual; none = the generator judged that no
-- visual helps; static_fallback = only the static image path can show it; failed = the draft was rejected by code or
-- not found supported by the verifier (`reason`). The generator's raw output is model_runs.output.
CREATE TABLE answer_visuals (
    answer_id        int PRIMARY KEY REFERENCES answers ON DELETE CASCADE,
    status           text NOT NULL CHECK (status IN ('ready', 'none', 'static_fallback', 'failed')),
    reason           text,
    spec             jsonb,
    generator_run_id bigint NOT NULL REFERENCES model_runs,
    verification_id  int REFERENCES verifications,
    created_at       timestamptz NOT NULL DEFAULT now(),
    CHECK ((status = 'ready') = (spec IS NOT NULL)),
    -- A shown visual always has its verification.
    CHECK (status <> 'ready' OR verification_id IS NOT NULL)
);
CREATE TRIGGER answer_visuals_append_only BEFORE UPDATE ON answer_visuals
    FOR EACH ROW EXECUTE FUNCTION forbid_update();
