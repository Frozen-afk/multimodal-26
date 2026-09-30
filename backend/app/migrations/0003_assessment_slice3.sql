-- 0003_assessment_slice3: storage rules the learner model, question bank and assessments rely on (SPEC §9, §10).
-- Forward-only. Column types change in place (no data rewrite beyond the cast); no data is dropped.

-- 1. Learner state and item difficulty are doubles. The projection must equal a replay of learner_events
--    exactly, and the events hold Python floats (float8); a float4 column would round them.
ALTER TABLE student_concepts
    ALTER COLUMN theta TYPE double precision,
    ALTER COLUMN theta_var TYPE double precision,
    ALTER COLUMN half_life_days TYPE double precision;
ALTER TABLE questions
    ALTER COLUMN b TYPE double precision,
    ALTER COLUMN b_var TYPE double precision;
ALTER TABLE learner_events
    ALTER COLUMN evidence_weight TYPE double precision;
ALTER TABLE attempts
    ALTER COLUMN predicted_p TYPE double precision,
    ALTER COLUMN score TYPE double precision;

-- 2. Why and how a question was stored or rejected (SPEC §10.1 steps 2-5), and the dedup threshold it used (§2.3).
ALTER TABLE questions
    ADD COLUMN reason text,
    ADD COLUMN dedup_threshold_id int REFERENCES thresholds;
ALTER TABLE questions ADD CONSTRAINT questions_rejected_reason CHECK (status <> 'rejected' OR reason IS NOT NULL);

-- 3. What selection decided for an attempt: the concept asked about, and whether it stands in for a weak
--    concept's prerequisite ("prerequisite check"). The adaptive diagnostic derives its next step from this.
ALTER TABLE attempts ADD COLUMN selection jsonb NOT NULL DEFAULT '{}';

-- 4. One answer per attempt, and the lookup paths selection and reports use.
CREATE INDEX attempts_student ON attempts (student_id, question_id);
CREATE INDEX attempts_assessment ON attempts (assessment_id, id);
CREATE INDEX questions_course_status ON questions (course_id, status);
CREATE INDEX question_concepts_concept ON question_concepts (concept_id);
