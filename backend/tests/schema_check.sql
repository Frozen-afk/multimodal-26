-- Constraint self-check for migrations. Run against an EMPTY database after
-- applying backend/app/migrations/*.sql:
--   psql -v ON_ERROR_STOP=1 -f backend/tests/schema_check.sql
-- Everything runs in one transaction and is rolled back.
BEGIN;

CREATE FUNCTION pg_temp.expect_error(stmt text, needle text) RETURNS void LANGUAGE plpgsql AS $$
BEGIN
    EXECUTE stmt;
    RAISE EXCEPTION 'expected failure did not happen: %', stmt;
EXCEPTION WHEN others THEN
    IF SQLERRM LIKE 'expected failure%' OR position(needle IN SQLERRM) = 0 THEN
        RAISE EXCEPTION 'wrong outcome for [%]: %', stmt, SQLERRM;
    END IF;
END $$;

-- Course lifecycle
INSERT INTO courses (id, name) VALUES (1, 'c');
SELECT pg_temp.expect_error($$UPDATE courses SET state = 'ready' WHERE id = 1$$, 'only by inserting');
INSERT INTO course_events (course_id, from_state, to_state, reason) VALUES (1, 'created', 'ingesting', 'upload');
SELECT pg_temp.expect_error($$INSERT INTO course_events (course_id, from_state, to_state, reason) VALUES (1, 'ingesting', 'ready', 'x')$$, 'illegal course transition');
SELECT pg_temp.expect_error($$INSERT INTO course_events (course_id, from_state, to_state, reason) VALUES (1, 'created', 'ingesting', 'x')$$, 'stale course transition');
INSERT INTO course_events (course_id, from_state, to_state, reason) VALUES (1, 'ingesting', 'building_taxonomy', 'x');
SELECT pg_temp.expect_error($$INSERT INTO course_events (course_id, from_state, to_state, reason) VALUES (1, 'building_taxonomy', 'filling_bank', 'x')$$, 'courses_check');
INSERT INTO taxonomy_versions (id, course_id, version, status, config, activated_at) VALUES (1, 1, 1, 'activated', '{}', now());
UPDATE courses SET active_taxonomy_version_id = 1 WHERE id = 1;
INSERT INTO course_events (course_id, from_state, to_state, reason) VALUES (1, 'building_taxonomy', 'filling_bank', 'x');

-- Verification levels are computed from models and families
INSERT INTO model_configs (id, kind, name, family, version) VALUES
    (1, 'llm', 'qwen-14b', 'qwen', '1'), (2, 'llm', 'qwen-7b', 'qwen', '1'),
    (3, 'llm', 'gemma-12b', 'gemma', '1'), (4, 'parser', 'docling', 'docling', '2');
INSERT INTO prompts (id, name, version, sha256, template) VALUES (1, 'p', 1, 'h', 't');
INSERT INTO model_runs (id, model_id, role, prompt_id, input_sha256, status) VALUES
    (1, 1, 'gen', 1, 'a', 'ok'), (2, 1, 'verify', 1, 'b', 'ok'), (3, 2, 'verify', 1, 'c', 'ok'), (4, 3, 'verify', 1, 'd', 'ok');
INSERT INTO model_runs (id, model_id, role, input_sha256, status) VALUES (5, 4, 'parse', 'e', 'ok');
INSERT INTO verifications (id, target_kind, generator_run_id, generator_model_id, generator_family,
                           verifier_run_id, verifier_model_id, verifier_family, passed) VALUES
    (1, 'question', 1, 1, 'qwen', 2, 1, 'qwen', true),
    (2, 'question', 1, 1, 'qwen', 3, 2, 'qwen', true),
    (3, 'question', 1, 1, 'qwen', 4, 3, 'gemma', true);
DO $$ BEGIN
    IF (SELECT array_agg(level ORDER BY id) FROM verifications) <> '{1,2,3}' THEN
        RAISE EXCEPTION 'verification levels wrong';
    END IF;
END $$;
SELECT pg_temp.expect_error($$INSERT INTO verifications (id, target_kind, generator_run_id, generator_model_id, generator_family, verifier_run_id, verifier_model_id, verifier_family, passed) VALUES (99, 'question', 1, 1, 'llama', 4, 3, 'gemma', true)$$, 'foreign key');
SELECT pg_temp.expect_error($$INSERT INTO verifications (id, target_kind, generator_run_id, generator_model_id, generator_family, verifier_run_id, verifier_model_id, verifier_family, passed) VALUES (99, 'question', 1, 1, 'qwen', 1, 1, 'qwen', true)$$, 'verifications_check');
SELECT pg_temp.expect_error($$UPDATE verifications SET passed = false WHERE id = 1$$, 'append-only');
SELECT pg_temp.expect_error($$UPDATE model_runs SET output = '{}' WHERE id = 1$$, 'append-only');

-- Content origin: location and provenance
INSERT INTO sources (id, course_id, kind, filename, path, sha256, bytes) VALUES (1, 1, 'pdf', 'a.pdf', 'p', 'h', 10);
INSERT INTO content_units (id, course_id, origin, modality, source_id, text, content_sha256, page, bbox, order_idx, ingest_key, extraction_run_id)
    VALUES (1, 1, 'source', 'text', 1, 'hello', 'h', 1, '{0,0,1,1}', 1, 'p1b1', 5);
INSERT INTO content_units (id, course_id, origin, modality, text, content_sha256, model_run_id)
    VALUES (2, 1, 'generated', 'note', 'note', 'h', 1);
SELECT pg_temp.expect_error($$INSERT INTO content_units (id, course_id, origin, modality, source_id, text, content_sha256, page, order_idx, ingest_key, extraction_run_id) VALUES (99, 1, 'source', 'text', 1, 'x', 'h', 1, 2, 'p1b2', 5)$$, 'check constraint');
SELECT pg_temp.expect_error($$INSERT INTO content_units (id, course_id, origin, modality, source_id, text, content_sha256, page, bbox, order_idx, ingest_key) VALUES (99, 1, 'derived', 'figure', 1, 'x', 'h', 1, '{0,0,1,1}', 2, 'p1f1')$$, 'check constraint');
SELECT pg_temp.expect_error($$INSERT INTO content_units (id, course_id, origin, modality, text, content_sha256, model_run_id, page) VALUES (99, 1, 'generated', 'note', 'n', 'h', 1, 3)$$, 'check constraint');

-- Generated units cannot be evidence
INSERT INTO questions (id, course_id, taxonomy_version_id, type, stem, explanation, difficulty_label, b, b_var, signature, generator_run_id)
    VALUES (1, 1, 1, 'short', 's', 'e', 'easy', -1, 1, 'sig', 1);
SELECT pg_temp.expect_error($$INSERT INTO question_sources VALUES (1, 2, 'generated')$$, 'check constraint');
SELECT pg_temp.expect_error($$INSERT INTO question_sources VALUES (1, 2, 'source')$$, 'foreign key');
INSERT INTO question_sources VALUES (1, 1, 'source');

-- Accepted prerequisite edges stay acyclic
INSERT INTO concepts (id, taxonomy_version_id, kind, name, syllabus_order) VALUES
    (1, 1, 'concept', 'A', 1), (2, 1, 'concept', 'B', 2), (3, 1, 'concept', 'C', 3);
INSERT INTO thresholds (id, name, model_id, value, method) VALUES (1, 'edge_confidence', 3, 0.7, 'provisional');
INSERT INTO concept_edges (taxonomy_version_id, src, dst, status, candidate_sources, confidence, verification_id, threshold_id) VALUES
    (1, 1, 2, 'accepted', '{structural}', 0.9, 3, 1), (1, 2, 3, 'accepted', '{llm,semantic}', 0.9, 3, 1);
SELECT pg_temp.expect_error($$INSERT INTO concept_edges (taxonomy_version_id, src, dst, status, candidate_sources, confidence, verification_id, threshold_id) VALUES (1, 3, 1, 'accepted', '{llm}', 0.9, 3, 1)$$, 'prerequisite cycle');
INSERT INTO concept_edges (taxonomy_version_id, src, dst, status, candidate_sources, confidence, verification_id) VALUES (1, 3, 1, 'rejected', '{llm}', 0.2, 3);
SELECT pg_temp.expect_error($$UPDATE concept_edges SET status = 'accepted', threshold_id = 1 WHERE src = 3$$, 'prerequisite cycle');

-- Migration 0002: edge verdict rules, one pending version, migration weights, carried misconceptions
INSERT INTO concept_edges (taxonomy_version_id, src, dst, status, candidate_sources, reason) VALUES (1, 1, 3, 'rejected', '{semantic}', 'no_evidence_units');
SELECT pg_temp.expect_error($$INSERT INTO concept_edges (taxonomy_version_id, src, dst, status, candidate_sources) VALUES (1, 3, 2, 'rejected', '{semantic}')$$, 'concept_edges_verdict_check');
SELECT pg_temp.expect_error($$INSERT INTO concept_edges (taxonomy_version_id, src, dst, status, candidate_sources, reason, confidence) VALUES (1, 3, 2, 'rejected', '{semantic}', 'r', 0.5)$$, 'concept_edges_verdict_check');
INSERT INTO concepts (id, taxonomy_version_id, kind, name, syllabus_order) VALUES (4, 1, 'concept', 'D', 4);
SELECT pg_temp.expect_error($$INSERT INTO concept_edges (taxonomy_version_id, src, dst, status, candidate_sources, reason, confidence, threshold_id) VALUES (1, 4, 1, 'accepted', '{semantic}', 'r', 0.9, 1)$$, 'concept_edges_verdict_check');
INSERT INTO taxonomy_versions (id, course_id, version, status, parent_version_id, config) VALUES (2, 1, 2, 'building', 1, '{}');
SELECT pg_temp.expect_error($$INSERT INTO taxonomy_versions (id, course_id, version, status, config) VALUES (3, 1, 3, 'candidate', '{}')$$, 'taxonomy_one_pending');
INSERT INTO concepts (id, taxonomy_version_id, kind, name, syllabus_order) VALUES (11, 2, 'concept', 'A2', 1), (12, 2, 'concept', 'B2', 2);
SET CONSTRAINTS concept_migrations_weights IMMEDIATE;
SELECT pg_temp.expect_error($$INSERT INTO concept_migrations (from_version_id, to_version_id, from_concept_id, to_concept_id, kind, weight, evidence) VALUES (1, 2, 1, 11, 'split', 0.5, '{}')$$, 'sum to');
SET CONSTRAINTS concept_migrations_weights DEFERRED;
INSERT INTO concept_migrations (from_version_id, to_version_id, from_concept_id, to_concept_id, kind, weight, evidence) VALUES
    (1, 2, 1, 11, 'split', 0.5, '{}'), (1, 2, 1, 12, 'split', 0.5, '{}'), (1, 2, 2, NULL, 'dropped', 1, '{}');
SET CONSTRAINTS concept_migrations_weights IMMEDIATE;
SET CONSTRAINTS concept_migrations_weights DEFERRED;
INSERT INTO misconceptions (id, concept_id, description) VALUES (1, 1, 'm');
INSERT INTO misconceptions (id, concept_id, description, migrated_from_id) VALUES (2, 11, 'm', 1);
SELECT pg_temp.expect_error($$INSERT INTO misconceptions (id, concept_id, description, migrated_from_id) VALUES (3, 11, 'm', 1)$$, 'misconceptions_carry_once');
DO $$ BEGIN
    IF NOT EXISTS (SELECT 1 FROM learner_params WHERE version = 1) THEN RAISE EXCEPTION 'learner_params v1 is not seeded'; END IF;
END $$;

-- Migration 0003: exact learner values, question rejection reason, attempt selection record
INSERT INTO students (id, name) VALUES (50, 's');
INSERT INTO student_concepts (student_id, concept_id, theta, theta_var, half_life_days) VALUES (50, 1, 0.1000000000000001, 0.3, 2);
DO $$ BEGIN
    IF (SELECT theta FROM student_concepts WHERE student_id = 50 AND concept_id = 1) <> 0.1000000000000001::float8 THEN
        RAISE EXCEPTION 'theta is not stored as a double';
    END IF;
END $$;
SELECT pg_temp.expect_error($$INSERT INTO questions (id, course_id, taxonomy_version_id, type, stem, explanation, difficulty_label, b, b_var, signature, generator_run_id, verification_id, status) VALUES (50, 1, 1, 'short', 's', 'e', 'easy', -1, 1, 'sig50', 1, 3, 'rejected')$$, 'questions_rejected_reason');
INSERT INTO questions (id, course_id, taxonomy_version_id, type, stem, explanation, difficulty_label, b, b_var, signature, generator_run_id, verification_id, status, reason)
    VALUES (50, 1, 1, 'short', 's', 'e', 'easy', -1, 1, 'sig50', 1, 3, 'rejected', 'duplicate signature');
INSERT INTO assessments (id, student_id, course_id, taxonomy_version_id, kind, scope, selection_params) VALUES (50, 50, 1, 1, 'quiz', '{}', '{}');
INSERT INTO attempts (id, assessment_id, student_id, question_id, rendered_stem) VALUES (50, 50, 50, 1, 's');
DO $$ BEGIN
    IF (SELECT selection FROM attempts WHERE id = 50) <> '{}'::jsonb THEN RAISE EXCEPTION 'attempts.selection should default to {}'; END IF;
END $$;
SELECT pg_temp.expect_error($$INSERT INTO learner_events (student_id, concept_id, kind, after, params_version) VALUES (50, 1, 'observation', '{}', 1)$$, 'check constraint');
INSERT INTO learner_events (id, student_id, concept_id, kind, attempt_id, evidence_weight, after, params_version) VALUES (50, 50, 1, 'observation', 50, 1, '{}', 1);
SELECT pg_temp.expect_error($$UPDATE learner_events SET kind = 'prior' WHERE id = 50$$, 'append-only');

-- Jobs: one active job per dedupe key; running requires a lease
INSERT INTO jobs (id, kind, course_id, taxonomy_version_id, dedupe_key) VALUES (1, 'fill_bank', 1, 1, 'k');
SELECT pg_temp.expect_error($$INSERT INTO jobs (id, kind, course_id, taxonomy_version_id, dedupe_key) VALUES (99, 'fill_bank', 1, 1, 'k')$$, 'jobs_dedupe_active');
SELECT pg_temp.expect_error($$UPDATE jobs SET status = 'running' WHERE id = 1$$, 'jobs_check');

-- Migration 0004: media artifacts and cross-modal links
INSERT INTO sources (id, course_id, kind, filename, path, sha256, bytes) VALUES (2, 1, 'video', 'v.mp4', 'v', 'hv', 10);
INSERT INTO content_units (id, course_id, origin, modality, source_id, text, content_sha256, t_start, t_end, order_idx, ingest_key, model_run_id)
    VALUES (10, 1, 'derived', 'figure', 2, 'frame', 'h', 0, 5, 1, 'k0', 1);
INSERT INTO courses (id, name) VALUES (2, 'other');
INSERT INTO sources (id, course_id, kind, filename, path, sha256, bytes) VALUES (3, 2, 'pdf', 'b.pdf', 'q', 'hb', 10);
INSERT INTO content_units (id, course_id, origin, modality, source_id, text, content_sha256, page, bbox, order_idx, ingest_key, extraction_run_id)
    VALUES (11, 2, 'source', 'text', 3, 'other course', 'h', 1, '{0,0,1,1}', 1, 'p1b1', 5);
INSERT INTO thresholds (id, name, model_id, value, method) VALUES (90, 'crosslink_cosine', 4, 0.8, 'provisional');
SELECT pg_temp.expect_error($$INSERT INTO unit_links (unit_a, unit_b, score, embedding_model_id, threshold_id) VALUES (10, 11, 1, 4, 90)$$, 'different courses');
SELECT pg_temp.expect_error($$INSERT INTO unit_links (unit_a, unit_b, score, embedding_model_id, threshold_id) VALUES (1, 10, 1, 4, 90)$$, 'unit_a must be a derived keyframe');
SELECT pg_temp.expect_error($$INSERT INTO unit_links (unit_a, unit_b, score, embedding_model_id, threshold_id) VALUES (10, 2, 1, 4, 90)$$, 'unit_b must be a page or slide');
SELECT pg_temp.expect_error($$INSERT INTO unit_links (unit_a, unit_b, score, embedding_model_id, threshold_id) VALUES (10, 10, 1, 4, 90)$$, 'unit_b must be a page or slide');
INSERT INTO unit_links (unit_a, unit_b, score, embedding_model_id, threshold_id) VALUES (10, 1, 0.9, 4, 90);
INSERT INTO source_artifacts (source_id, kind, ingest_key, path, sha256, bytes, unit_id) VALUES (2, 'keyframe', 'k0', '1/2/derived/keyframe/k0.png', 'h', 5, 10);
SELECT pg_temp.expect_error($$INSERT INTO source_artifacts (source_id, kind, ingest_key, path, sha256, bytes, unit_id) VALUES (2, 'keyframe', 'k0', 'other.png', 'h', 5, 10)$$, 'source_artifacts_source_id_kind_ingest_key_key');
SELECT pg_temp.expect_error($$INSERT INTO source_artifacts (source_id, kind, ingest_key, path, sha256, bytes, unit_id) VALUES (2, 'keyframe', 'k9', '1/2/derived/keyframe/k0.png', 'h', 5, 10)$$, 'source_artifacts_path_key');
SELECT pg_temp.expect_error($$INSERT INTO source_artifacts (source_id, kind, ingest_key, path, sha256, bytes) VALUES (2, 'figure', 'f0', 'x.png', 'h', 5)$$, 'check constraint');
SELECT pg_temp.expect_error($$INSERT INTO source_artifacts (source_id, kind, ingest_key, path, sha256, bytes, unit_id) VALUES (2, 'converted_pdf', 'converted', 'c.pdf', 'h', 5, 10)$$, 'check constraint');
SELECT pg_temp.expect_error($$INSERT INTO source_artifacts (source_id, kind, ingest_key, path, sha256, bytes) VALUES (2, 'converted_pdf', 'converted', 'c.pdf', 'h', 0)$$, 'check constraint');
INSERT INTO source_artifacts (source_id, kind, ingest_key, path, sha256, bytes) VALUES (2, 'converted_pdf', 'converted', 'c.pdf', 'h', 5);

-- Tutor enrichment (0005): only the four categories are storable
DO $$ BEGIN
    BEGIN
        UPDATE answers SET category = 'anything' WHERE id = (SELECT min(id) FROM answers);
        INSERT INTO retrievals (course_id, query, scope, mode, embedding_model_id, sufficient, category)
            SELECT id, 'q', '{}', 'vector', (SELECT min(id) FROM model_configs), false, 'supported' FROM courses LIMIT 1;
        RAISE EXCEPTION 'unknown category accepted';
    EXCEPTION WHEN check_violation THEN NULL;
    END;
END $$;

-- Enrichment verification (0006): a general-knowledge claim that was checked and not found supported is never shown,
-- an enrichment run needs a verdict, and only the three verdicts are storable
DO $$
DECLARE a int;
BEGIN
    INSERT INTO retrievals (course_id, query, scope, mode, embedding_model_id, sufficient)
        SELECT id, 'q', '{}', 'vector', (SELECT min(id) FROM model_configs), true FROM courses LIMIT 1;
    INSERT INTO answers (retrieval_id, outside_knowledge_enabled, refused, category)
        VALUES (currval('retrievals_id_seq'), true, false, 'course_mentioned') RETURNING id INTO a;
    INSERT INTO answer_claims (answer_id, idx, text, proposed_kind, disposition, enrichment_verdict) VALUES
        (a, 900, 'ok', 'outside', 'outside', 'supported'), (a, 901, 'no', 'outside', 'dropped', 'contradicted');
    BEGIN
        INSERT INTO answer_claims (answer_id, idx, text, proposed_kind, disposition, enrichment_verdict)
            VALUES (a, 902, 'x', 'outside', 'outside', 'unsupported');
        RAISE EXCEPTION 'unverified enrichment shown';
    EXCEPTION WHEN check_violation THEN NULL;
    END;
    BEGIN
        INSERT INTO answer_claims (answer_id, idx, text, proposed_kind, disposition, enrichment_verdict)
            VALUES (a, 903, 'x', 'outside', 'dropped', 'partial');
        RAISE EXCEPTION 'unknown enrichment verdict accepted';
    EXCEPTION WHEN check_violation THEN NULL;
    END;
    BEGIN
        INSERT INTO answer_claims (answer_id, idx, text, proposed_kind, disposition, enrichment_verification_id)
            VALUES (a, 904, 'x', 'outside', 'outside', (SELECT min(id) FROM verifications));
        RAISE EXCEPTION 'enrichment run without a verdict accepted';
    EXCEPTION WHEN check_violation THEN NULL;
    END;
END $$;
-- Tutor lessons (0007): a dropped claim has no reworded text; a shown one may
INSERT INTO answer_claims (answer_id, idx, text, proposed_kind, disposition, enrichment_verdict, shown_text)
    SELECT max(id), 905, 'as written', 'outside', 'outside', 'supported', 'as reworded' FROM answers;
SELECT pg_temp.expect_error($$INSERT INTO answer_claims (answer_id, idx, text, proposed_kind, disposition, shown_text)
    SELECT max(id), 906, 'x', 'outside', 'dropped', 'y' FROM answers$$, 'check constraint');
UPDATE answers SET lesson = '{"sections": []}', repair_run_id = (SELECT min(id) FROM model_runs) WHERE id = (SELECT max(id) FROM answers);
INSERT INTO verifications (id, target_kind, verifier_run_id, verifier_model_id, verifier_family, passed)
    SELECT 900, 'enriched_claims', verifier_run_id, verifier_model_id, verifier_family, true FROM verifications ORDER BY id LIMIT 1;
SELECT pg_temp.expect_error($$INSERT INTO verifications (id, target_kind, verifier_run_id, verifier_model_id, verifier_family, passed)
    SELECT 901, 'enriched', verifier_run_id, verifier_model_id, verifier_family, true FROM verifications ORDER BY id LIMIT 1$$, 'check constraint');

-- Deleting a course cascades through append-only tables
INSERT INTO model_runs (id, model_id, role, input_sha256, status, job_id) VALUES (6, 4, 'parse', 'f', 'ok', 1);
DELETE FROM courses WHERE id = 1;
DELETE FROM courses WHERE id = 2;
DO $$ BEGIN
    IF EXISTS (SELECT 1 FROM content_units) OR EXISTS (SELECT 1 FROM source_artifacts) OR EXISTS (SELECT 1 FROM unit_links) OR EXISTS (SELECT 1 FROM model_runs WHERE job_id IS NOT NULL) THEN
        RAISE EXCEPTION 'course delete did not cascade';
    END IF;
END $$;

SELECT 'schema_check passed' AS result;
ROLLBACK;
