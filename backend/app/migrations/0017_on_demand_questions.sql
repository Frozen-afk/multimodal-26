-- On-demand practice questions (SPEC §10.1, §10.4). Uploading material no longer fills the whole question bank: the
-- first taxonomy activation moves the course straight to `ready`, a small low-priority warm-up (`fill_bank`) writes a
-- few single-correct questions per file, and a quiz asks for an exact number of questions per type. What the verified
-- bank cannot supply is written by a `generate_questions` job for that assessment; every question it makes stays in
-- the bank, so later quizzes reuse it.

-- msq: multiple-select question, options like mcq ([{text, correct, misconception_id}]) with two or more correct.
ALTER TABLE questions DROP CONSTRAINT questions_type_check;
ALTER TABLE questions ADD CONSTRAINT questions_type_check CHECK (type IN ('mcq', 'msq', 'short', 'numeric'));

ALTER TABLE jobs DROP CONSTRAINT jobs_kind_check;
ALTER TABLE jobs ADD CONSTRAINT jobs_kind_check
    CHECK (kind IN ('ingest_source', 'crosslink', 'build_taxonomy', 'activate_taxonomy', 'fill_bank', 'transcribe_voice',
                    'generate_questions'));

-- The job writing this assessment's missing questions. NULL = every question was chosen from the bank at creation.
ALTER TABLE assessments ADD COLUMN generation_job_id bigint REFERENCES jobs ON DELETE SET NULL;

-- First build: the bank is no longer a stage, so building_taxonomy ends in ready. filling_bank stays in the enum and
-- the transition table for history; no code moves a course into it any more.
INSERT INTO course_state_transitions (from_state, to_state) VALUES ('building_taxonomy', 'ready');
INSERT INTO course_events (course_id, from_state, to_state, reason)
    SELECT id, 'filling_bank', 'ready', 'on_demand_questions' FROM courses WHERE state = 'filling_bank' ORDER BY id;
