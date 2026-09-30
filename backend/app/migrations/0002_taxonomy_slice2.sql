-- 0002_taxonomy_slice2: storage rules the versioned taxonomy pipeline relies on (SPEC §6).
-- Forward-only. Adds constraints and seed data only; no table is rewritten.

-- 1. A prerequisite candidate with no evidence units is rejected without an LLM call (SPEC §6.2 step 5),
--    so it has no verification. Allowed only as 'rejected' with a stated reason.
ALTER TABLE concept_edges DROP CONSTRAINT concept_edges_check1;
ALTER TABLE concept_edges ADD CONSTRAINT concept_edges_verdict_check CHECK (
    status = 'candidate' OR verification_id IS NOT NULL
    OR (status = 'rejected' AND reason IS NOT NULL AND confidence IS NULL));

CREATE INDEX concept_edges_dst ON concept_edges (dst) WHERE status = 'accepted';
CREATE INDEX concept_edges_src ON concept_edges (src) WHERE status = 'accepted';

-- 2. At most one version per course is being built or waiting for activation.
--    Two concurrent rebuilds cannot both write a candidate.
CREATE UNIQUE INDEX taxonomy_one_pending ON taxonomy_versions (course_id)
    WHERE status IN ('building', 'candidate');

-- 3. Migration weights: for one old concept, the weights of its mapped rows sum to 1.
--    Deferred, so all rows of one activation can be inserted first; checked at commit.
CREATE FUNCTION check_migration_weights() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE total double precision;
BEGIN
    IF NEW.from_concept_id IS NULL OR NEW.to_concept_id IS NULL THEN
        RETURN NULL;
    END IF;
    SELECT sum(weight) INTO total FROM concept_migrations
    WHERE from_version_id = NEW.from_version_id AND to_version_id = NEW.to_version_id
          AND from_concept_id = NEW.from_concept_id AND to_concept_id IS NOT NULL;
    IF abs(total - 1) > 0.0001 THEN
        RAISE EXCEPTION 'migration weights of concept % sum to %, not 1', NEW.from_concept_id, total
            USING ERRCODE = 'check_violation';
    END IF;
    RETURN NULL;
END $$;
CREATE CONSTRAINT TRIGGER concept_migrations_weights AFTER INSERT ON concept_migrations
    DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION check_migration_weights();

-- 4. A misconception is carried into a new version at most once per source row.
ALTER TABLE misconceptions ADD CONSTRAINT misconceptions_carry_once UNIQUE (concept_id, migrated_from_id);

-- 5. Learner-model constants, version 1 (SPEC §9). Migration events reference this row.
--    The values are data only; the update rules that use them arrive with slice 3.
INSERT INTO learner_params (version, params, sha256)
SELECT 1, p, encode(sha256(convert_to(p::text, 'UTF8')), 'hex')
FROM (SELECT '{"var0": 1.0, "var_min": 0.05, "q_per_day": 0.02, "delta_theta_max": 0.6, "lambda": 1.0,
                "h0": 2.0, "h_min": 1.0, "h_max": 60.0, "a_up": 0.6, "a_down": 0.3, "r_first": 0.5,
                "s_mcq_numeric": 1.0, "s_short": 0.8, "var_b0": 1.0, "var_b_min": 0.05}'::jsonb AS p) v;
