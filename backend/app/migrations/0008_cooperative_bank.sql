-- A bank-fill job may yield after one cell so a newly queued upload can run.
ALTER TABLE job_attempts DROP CONSTRAINT job_attempts_outcome_check;
ALTER TABLE job_attempts ADD CONSTRAINT job_attempts_outcome_check
    CHECK (outcome IN ('succeeded', 'failed', 'lease_expired', 'cancelled', 'yielded'));

-- An empty course can be reused after its last source is removed.
INSERT INTO course_state_transitions (from_state, to_state) VALUES ('ready', 'created');
INSERT INTO course_state_transitions (from_state, to_state) VALUES ('failed', 'created');
INSERT INTO course_state_transitions (from_state, to_state) VALUES ('ingesting', 'created');

-- Restoring a failed PDF must rerun ingestion; restoring a ready PDF can reuse its retained units.
ALTER TABLE sources ADD COLUMN retired_from_state text
    CONSTRAINT sources_retired_from_state_check CHECK (retired_from_state IN ('ready', 'failed', 'queued'));
