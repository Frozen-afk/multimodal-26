-- REFERENCE SNAPSHOT ONLY. Do not apply, do not edit by hand.
-- The schema is defined by backend/app/migrations/*.sql, applied in order by db.py.
-- Regenerate after adding a migration (SPEC §3.1):
--   pg_dump --schema-only --no-owner --no-privileges  (migrated empty DB)
--   pg_dump --data-only --inserts -t course_state_transitions
-- then drop '--' comment lines, SET lines and repeated blank lines.
-- Design comments live in the migration files.

CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public;

COMMENT ON EXTENSION vector IS 'vector data type and ivfflat and hnsw access methods';

CREATE TYPE public.course_state AS ENUM (
    'created',
    'ingesting',
    'building_taxonomy',
    'filling_bank',
    'ready',
    'updating',
    'failed',
    'archived'
);

CREATE FUNCTION public.apply_course_event() RETURNS trigger
    LANGUAGE plpgsql
    AS $$
DECLARE cur course_state;
BEGIN
    SELECT state INTO cur FROM courses WHERE id = NEW.course_id FOR UPDATE;
    IF cur IS DISTINCT FROM NEW.from_state THEN
        RAISE EXCEPTION 'stale course transition: course % is %, not %',
            NEW.course_id, cur, NEW.from_state USING ERRCODE = 'serialization_failure';
    END IF;
    IF NOT EXISTS (SELECT 1 FROM course_state_transitions
                   WHERE from_state = NEW.from_state AND to_state = NEW.to_state) THEN
        RAISE EXCEPTION 'illegal course transition % -> %', NEW.from_state, NEW.to_state
            USING ERRCODE = 'check_violation';
    END IF;
    UPDATE courses SET state = NEW.to_state, state_changed_at = now() WHERE id = NEW.course_id;
    RETURN NEW;
END $$;

CREATE FUNCTION public.check_migration_weights() RETURNS trigger
    LANGUAGE plpgsql
    AS $$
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

CREATE FUNCTION public.forbid_model_run_update() RETURNS trigger
    LANGUAGE plpgsql
    AS $$
BEGIN
    IF (to_jsonb(NEW) - 'job_id') IS DISTINCT FROM (to_jsonb(OLD) - 'job_id') THEN
        RAISE EXCEPTION 'model_runs is append-only';
    END IF;
    RETURN NEW;
END $$;

CREATE FUNCTION public.forbid_prereq_cycle() RETURNS trigger
    LANGUAGE plpgsql
    AS $$
BEGIN
    IF NEW.status <> 'accepted' THEN
        RETURN NEW;
    END IF;
    PERFORM pg_advisory_xact_lock(hashtext('concept_edges'), NEW.taxonomy_version_id);
    IF EXISTS (
        WITH RECURSIVE reach(id) AS (
            SELECT dst FROM concept_edges WHERE src = NEW.dst AND status = 'accepted'
            UNION
            SELECT e.dst FROM concept_edges e JOIN reach r ON e.src = r.id WHERE e.status = 'accepted')
        SELECT 1 FROM reach WHERE id = NEW.src) THEN
        RAISE EXCEPTION 'prerequisite cycle: % -> % closes a loop', NEW.src, NEW.dst
            USING ERRCODE = 'check_violation';
    END IF;
    RETURN NEW;
END $$;

CREATE FUNCTION public.forbid_update() RETURNS trigger
    LANGUAGE plpgsql
    AS $$
BEGIN
    RAISE EXCEPTION '% is append-only', TG_TABLE_NAME;
END $$;

CREATE FUNCTION public.guard_course_state() RETURNS trigger
    LANGUAGE plpgsql
    AS $$
BEGIN
    IF TG_OP = 'INSERT' AND NEW.state <> 'created' THEN
        RAISE EXCEPTION 'new courses start in state created';
    END IF;
    -- Depth 1 = direct UPDATE by a client; depth 2 = from apply_course_event.
    IF TG_OP = 'UPDATE' AND NEW.state IS DISTINCT FROM OLD.state AND pg_trigger_depth() < 2 THEN
        RAISE EXCEPTION 'change courses.state only by inserting into course_events';
    END IF;
    RETURN NEW;
END $$;

CREATE FUNCTION public.guard_unit_link() RETURNS trigger
    LANGUAGE plpgsql
    AS $$
DECLARE a record; b record;
BEGIN
    SELECT course_id, origin, t_start INTO a FROM content_units WHERE id = NEW.unit_a;
    SELECT course_id, origin, page INTO b FROM content_units WHERE id = NEW.unit_b;
    IF a.course_id <> b.course_id THEN
        RAISE EXCEPTION 'unit_links: units belong to different courses' USING ERRCODE = 'check_violation';
    END IF;
    IF a.origin <> 'derived' OR a.t_start IS NULL THEN
        RAISE EXCEPTION 'unit_links: unit_a must be a derived keyframe unit' USING ERRCODE = 'check_violation';
    END IF;
    IF b.origin = 'generated' OR b.page IS NULL THEN
        RAISE EXCEPTION 'unit_links: unit_b must be a page or slide unit' USING ERRCODE = 'check_violation';
    END IF;
    RETURN NEW;
END $$;

CREATE TABLE public.answer_claims (
    answer_id integer NOT NULL,
    idx integer NOT NULL,
    text text NOT NULL,
    proposed_kind text NOT NULL,
    verdict text,
    disposition text NOT NULL,
    section text DEFAULT ''::text NOT NULL,
    enrichment_verdict text,
    enrichment_verification_id integer,
    shown_text text,
    CONSTRAINT answer_claims_check CHECK (((disposition <> 'source'::text) OR (verdict = 'supported'::text))),
    CONSTRAINT answer_claims_disposition_check CHECK ((disposition = ANY (ARRAY['source'::text, 'outside'::text, 'dropped'::text]))),
    CONSTRAINT answer_claims_enrichment_check CHECK (((enrichment_verdict IS NULL) OR (enrichment_verdict = 'supported'::text) OR (disposition = 'dropped'::text))),
    CONSTRAINT answer_claims_enrichment_run_check CHECK (((enrichment_verification_id IS NULL) OR (enrichment_verdict IS NOT NULL))),
    CONSTRAINT answer_claims_enrichment_verdict_check CHECK ((enrichment_verdict = ANY (ARRAY['supported'::text, 'unsupported'::text, 'contradicted'::text]))),
    CONSTRAINT answer_claims_proposed_kind_check CHECK ((proposed_kind = ANY (ARRAY['source'::text, 'outside'::text]))),
    CONSTRAINT answer_claims_shown_text_check CHECK (((shown_text IS NULL) OR (disposition <> 'dropped'::text))),
    CONSTRAINT answer_claims_verdict_check CHECK ((verdict = ANY (ARRAY['supported'::text, 'partial'::text, 'unsupported'::text, 'contradicted'::text])))
);

CREATE TABLE public.answer_visuals (
    answer_id integer NOT NULL,
    status text NOT NULL,
    reason text,
    spec jsonb,
    generator_run_id bigint NOT NULL,
    verification_id integer,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT answer_visuals_check CHECK (((status = 'ready'::text) = (spec IS NOT NULL))),
    CONSTRAINT answer_visuals_check1 CHECK (((status <> 'ready'::text) OR (verification_id IS NOT NULL))),
    CONSTRAINT answer_visuals_status_check CHECK ((status = ANY (ARRAY['ready'::text, 'none'::text, 'static_fallback'::text, 'failed'::text])))
);

CREATE TABLE public.answers (
    id integer NOT NULL,
    retrieval_id bigint NOT NULL,
    generator_run_id bigint,
    verification_id integer,
    outside_knowledge_enabled boolean NOT NULL,
    refused boolean NOT NULL,
    refusal_reason text,
    translation_run_id bigint,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    category text,
    lesson jsonb,
    repair_run_id bigint,
    latency_ms integer,
    CONSTRAINT answers_category_check CHECK ((category = ANY (ARRAY['course_supported'::text, 'course_mentioned'::text, 'course_related'::text, 'off_topic'::text]))),
    CONSTRAINT answers_check CHECK ((refused = (refusal_reason IS NOT NULL))),
    CONSTRAINT answers_check1 CHECK (((generator_run_id IS NULL) OR (refusal_reason IS DISTINCT FROM 'insufficient_evidence'::text))),
    CONSTRAINT answers_latency_ms_check CHECK ((latency_ms >= 0)),
    CONSTRAINT answers_refusal_reason_check CHECK ((refusal_reason = ANY (ARRAY['insufficient_evidence'::text, 'no_supported_claims'::text])))
);

CREATE SEQUENCE public.answers_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;

ALTER SEQUENCE public.answers_id_seq OWNED BY public.answers.id;

CREATE TABLE public.assessments (
    id integer NOT NULL,
    student_id integer NOT NULL,
    course_id integer NOT NULL,
    taxonomy_version_id integer NOT NULL,
    kind text NOT NULL,
    scope jsonb NOT NULL,
    selection_params jsonb NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    finished_at timestamp with time zone,
    generation_job_id bigint,
    CONSTRAINT assessments_kind_check CHECK ((kind = ANY (ARRAY['quiz'::text, 'exam'::text, 'diagnostic'::text, 'microcheck'::text])))
);

CREATE SEQUENCE public.assessments_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;

ALTER SEQUENCE public.assessments_id_seq OWNED BY public.assessments.id;

CREATE TABLE public.attempts (
    id integer NOT NULL,
    assessment_id integer NOT NULL,
    student_id integer NOT NULL,
    question_id integer NOT NULL,
    params jsonb,
    rendered_stem text NOT NULL,
    predicted_p double precision,
    response jsonb,
    score double precision,
    misconception_id integer,
    grading_run_id bigint,
    feedback jsonb,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    answered_at timestamp with time zone,
    selection jsonb DEFAULT '{}'::jsonb NOT NULL,
    CONSTRAINT attempts_check CHECK (((score IS NULL) = (answered_at IS NULL))),
    CONSTRAINT attempts_score_check CHECK (((score >= (0)::double precision) AND (score <= (1)::double precision)))
);

CREATE SEQUENCE public.attempts_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;

ALTER SEQUENCE public.attempts_id_seq OWNED BY public.attempts.id;

CREATE TABLE public.chat_messages (
    id integer NOT NULL,
    student_id integer NOT NULL,
    course_id integer NOT NULL,
    role text NOT NULL,
    text text,
    answer_id integer,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    voice_transcription_id integer,
    response_mode text,
    source_ids integer[] DEFAULT '{}'::integer[] NOT NULL,
    question_id integer,
    answer jsonb,
    cleared_at timestamp with time zone,
    error text,
    CONSTRAINT chat_messages_answer_check CHECK ((((question_id IS NULL) AND (answer IS NULL)) OR (role = 'assistant'::text))),
    CONSTRAINT chat_messages_check CHECK (((role = 'user'::text) = ((text IS NOT NULL) AND (answer_id IS NULL)))),
    CONSTRAINT chat_messages_check1 CHECK (((role = 'assistant'::text) = ((answer_id IS NOT NULL) AND (text IS NULL)))),
    CONSTRAINT chat_messages_response_mode_check CHECK ((response_mode = ANY (ARRAY['brief'::text, 'deep'::text]))),
    CONSTRAINT chat_messages_role_check CHECK ((role = ANY (ARRAY['user'::text, 'assistant'::text]))),
    CONSTRAINT chat_messages_turn_check CHECK ((((response_mode IS NULL) AND (source_ids = '{}'::integer[]) AND (error IS NULL)) OR (role = 'user'::text))),
    CONSTRAINT chat_messages_voice_check CHECK (((voice_transcription_id IS NULL) OR (role = 'user'::text)))
);

CREATE SEQUENCE public.chat_messages_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;

ALTER SEQUENCE public.chat_messages_id_seq OWNED BY public.chat_messages.id;

CREATE TABLE public.claim_citations (
    answer_id integer NOT NULL,
    claim_idx integer NOT NULL,
    unit_id integer NOT NULL,
    unit_origin text NOT NULL,
    supported boolean NOT NULL,
    CONSTRAINT claim_citations_unit_origin_check CHECK ((unit_origin = ANY (ARRAY['source'::text, 'derived'::text])))
);

CREATE TABLE public.concept_edge_evidence (
    src integer NOT NULL,
    dst integer NOT NULL,
    unit_id integer NOT NULL
);

CREATE TABLE public.concept_edges (
    taxonomy_version_id integer NOT NULL,
    src integer NOT NULL,
    dst integer NOT NULL,
    status text DEFAULT 'candidate'::text NOT NULL,
    candidate_sources text[] NOT NULL,
    confidence real,
    verification_id integer,
    threshold_id integer,
    reason text,
    CONSTRAINT concept_edges_candidate_sources_check CHECK (((cardinality(candidate_sources) > 0) AND (candidate_sources <@ ARRAY['semantic'::text, 'structural'::text, 'llm'::text]))),
    CONSTRAINT concept_edges_check CHECK ((src <> dst)),
    CONSTRAINT concept_edges_check2 CHECK (((status <> 'accepted'::text) OR ((confidence IS NOT NULL) AND (threshold_id IS NOT NULL)))),
    CONSTRAINT concept_edges_confidence_check CHECK (((confidence >= (0)::double precision) AND (confidence <= (1)::double precision))),
    CONSTRAINT concept_edges_status_check CHECK ((status = ANY (ARRAY['candidate'::text, 'accepted'::text, 'rejected'::text, 'rejected_cycle'::text]))),
    CONSTRAINT concept_edges_verdict_check CHECK (((status = 'candidate'::text) OR (verification_id IS NOT NULL) OR ((status = 'rejected'::text) AND (reason IS NOT NULL) AND (confidence IS NULL))))
);

CREATE TABLE public.concept_migrations (
    id integer NOT NULL,
    from_version_id integer NOT NULL,
    to_version_id integer NOT NULL,
    from_concept_id integer,
    to_concept_id integer,
    kind text NOT NULL,
    weight real DEFAULT 1 NOT NULL,
    evidence jsonb NOT NULL,
    CONSTRAINT concept_migrations_check CHECK ((from_version_id <> to_version_id)),
    CONSTRAINT concept_migrations_check1 CHECK (
CASE kind
    WHEN 'dropped'::text THEN ((from_concept_id IS NOT NULL) AND (to_concept_id IS NULL))
    WHEN 'new'::text THEN ((from_concept_id IS NULL) AND (to_concept_id IS NOT NULL))
    ELSE ((from_concept_id IS NOT NULL) AND (to_concept_id IS NOT NULL))
END),
    CONSTRAINT concept_migrations_kind_check CHECK ((kind = ANY (ARRAY['same'::text, 'renamed'::text, 'merged'::text, 'split'::text, 'dropped'::text, 'new'::text]))),
    CONSTRAINT concept_migrations_weight_check CHECK (((weight > (0)::double precision) AND (weight <= (1)::double precision)))
);

CREATE SEQUENCE public.concept_migrations_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;

ALTER SEQUENCE public.concept_migrations_id_seq OWNED BY public.concept_migrations.id;

CREATE TABLE public.concept_summaries (
    concept_id integer NOT NULL,
    status text NOT NULL,
    summary jsonb,
    answer_id integer,
    error text,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT concept_summaries_check CHECK (((status = 'ready'::text) = (summary IS NOT NULL))),
    CONSTRAINT concept_summaries_status_check CHECK ((status = ANY (ARRAY['ready'::text, 'failed'::text])))
);

CREATE TABLE public.concepts (
    id integer NOT NULL,
    taxonomy_version_id integer NOT NULL,
    kind text NOT NULL,
    name text NOT NULL,
    definition text DEFAULT ''::text NOT NULL,
    aliases text[] DEFAULT '{}'::text[] NOT NULL,
    parent_id integer,
    syllabus_order integer NOT NULL,
    embedding public.vector(1024),
    embedding_model_id integer,
    created_by_run_id bigint,
    CONSTRAINT concepts_check CHECK (((kind = 'concept'::text) OR (parent_id IS NULL))),
    CONSTRAINT concepts_check1 CHECK (((embedding IS NULL) = (embedding_model_id IS NULL))),
    CONSTRAINT concepts_kind_check CHECK ((kind = ANY (ARRAY['topic'::text, 'concept'::text])))
);

CREATE SEQUENCE public.concepts_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;

ALTER SEQUENCE public.concepts_id_seq OWNED BY public.concepts.id;

CREATE TABLE public.content_units (
    id integer NOT NULL,
    course_id integer NOT NULL,
    origin text NOT NULL,
    modality text NOT NULL,
    source_id integer,
    text text NOT NULL,
    content_sha256 text NOT NULL,
    page integer,
    bbox real[],
    t_start real,
    t_end real,
    order_idx integer,
    ingest_key text,
    parent_unit_id integer,
    extraction_run_id bigint,
    model_run_id bigint,
    embedding public.vector(1024),
    embedding_model_id integer,
    tsv tsvector GENERATED ALWAYS AS (to_tsvector('simple'::regconfig, text)) STORED,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    retired_at timestamp with time zone,
    CONSTRAINT content_units_bbox_check CHECK (((bbox IS NULL) OR (array_length(bbox, 1) = 4))),
    CONSTRAINT content_units_check CHECK (((embedding IS NULL) = (embedding_model_id IS NULL))),
    CONSTRAINT content_units_check1 CHECK (((origin = 'generated'::text) OR ((source_id IS NOT NULL) AND (order_idx IS NOT NULL) AND (((page IS NOT NULL) AND (bbox IS NOT NULL) AND (t_start IS NULL) AND (t_end IS NULL)) OR ((t_start IS NOT NULL) AND (t_end > t_start) AND (page IS NULL) AND (bbox IS NULL))) AND (ingest_key IS NOT NULL)))),
    CONSTRAINT content_units_check2 CHECK (((origin <> 'generated'::text) OR ((page IS NULL) AND (bbox IS NULL) AND (t_start IS NULL) AND (t_end IS NULL)))),
    CONSTRAINT content_units_check3 CHECK (((origin <> 'source'::text) OR ((extraction_run_id IS NOT NULL) AND (model_run_id IS NULL) AND (modality = ANY (ARRAY['text'::text, 'table'::text, 'transcript'::text]))))),
    CONSTRAINT content_units_check4 CHECK (((origin <> 'derived'::text) OR ((model_run_id IS NOT NULL) AND (modality = ANY (ARRAY['figure'::text, 'text'::text]))))),
    CONSTRAINT content_units_check5 CHECK (((origin <> 'generated'::text) OR ((model_run_id IS NOT NULL) AND (modality = 'note'::text)))),
    CONSTRAINT content_units_modality_check CHECK ((modality = ANY (ARRAY['text'::text, 'table'::text, 'figure'::text, 'transcript'::text, 'note'::text]))),
    CONSTRAINT content_units_origin_check CHECK ((origin = ANY (ARRAY['source'::text, 'derived'::text, 'generated'::text]))),
    CONSTRAINT content_units_page_check CHECK ((page >= 1)),
    CONSTRAINT content_units_t_start_check CHECK ((t_start >= (0)::double precision))
);

CREATE SEQUENCE public.content_units_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;

ALTER SEQUENCE public.content_units_id_seq OWNED BY public.content_units.id;

CREATE TABLE public.course_events (
    id bigint NOT NULL,
    course_id integer NOT NULL,
    from_state public.course_state NOT NULL,
    to_state public.course_state NOT NULL,
    reason text NOT NULL,
    job_id bigint,
    created_at timestamp with time zone DEFAULT now() NOT NULL
);

CREATE SEQUENCE public.course_events_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;

ALTER SEQUENCE public.course_events_id_seq OWNED BY public.course_events.id;

CREATE TABLE public.course_state_transitions (
    from_state public.course_state NOT NULL,
    to_state public.course_state NOT NULL
);

CREATE TABLE public.courses (
    id integer NOT NULL,
    name text NOT NULL,
    state public.course_state DEFAULT 'created'::public.course_state NOT NULL,
    active_taxonomy_version_id integer,
    state_changed_at timestamp with time zone DEFAULT now() NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    owner_user_id integer,
    CONSTRAINT courses_check CHECK (((state <> ALL (ARRAY['filling_bank'::public.course_state, 'ready'::public.course_state, 'updating'::public.course_state])) OR (active_taxonomy_version_id IS NOT NULL)))
);

CREATE SEQUENCE public.courses_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;

ALTER SEQUENCE public.courses_id_seq OWNED BY public.courses.id;

CREATE TABLE public.evaluation_items (
    id integer NOT NULL,
    session_id integer NOT NULL,
    answer_id integer NOT NULL,
    snapshot jsonb,
    expected text,
    category text,
    reference_answer text,
    gold jsonb DEFAULT '[]'::jsonb NOT NULL,
    human_reviewed boolean DEFAULT false NOT NULL,
    reviewed_by text,
    reviewed_at timestamp with time zone,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT evaluation_items_category_check CHECK ((category = ANY (ARRAY['direct'::text, 'multi_source'::text, 'diagram'::text, 'prerequisite'::text, 'numerical'::text, 'ambiguous'::text, 'off_material'::text]))),
    CONSTRAINT evaluation_items_check CHECK (((expected = 'off_material'::text) = (category = 'off_material'::text))),
    CONSTRAINT evaluation_items_check1 CHECK (((NOT human_reviewed) OR ((reviewed_by IS NOT NULL) AND (reviewed_by <> ''::text) AND (reviewed_at IS NOT NULL)))),
    CONSTRAINT evaluation_items_expected_check CHECK ((expected = ANY (ARRAY['answerable'::text, 'off_material'::text])))
);

CREATE SEQUENCE public.evaluation_items_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;

ALTER SEQUENCE public.evaluation_items_id_seq OWNED BY public.evaluation_items.id;

CREATE TABLE public.evaluation_reports (
    id integer NOT NULL,
    session_id integer NOT NULL,
    mode text NOT NULL,
    include_personalization boolean DEFAULT false NOT NULL,
    status text DEFAULT 'running'::text NOT NULL,
    progress real DEFAULT 0 NOT NULL,
    error text,
    run_dir text,
    final boolean,
    summary jsonb,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    finished_at timestamp with time zone,
    CONSTRAINT evaluation_reports_check CHECK (((status = 'done'::text) = ((final IS NOT NULL) AND (summary IS NOT NULL) AND (run_dir IS NOT NULL)))),
    CONSTRAINT evaluation_reports_mode_check CHECK ((mode = ANY (ARRAY['diagnostic'::text, 'formal'::text]))),
    CONSTRAINT evaluation_reports_progress_check CHECK (((progress >= (0)::double precision) AND (progress <= (1)::double precision))),
    CONSTRAINT evaluation_reports_status_check CHECK ((status = ANY (ARRAY['running'::text, 'done'::text, 'failed'::text])))
);

CREATE SEQUENCE public.evaluation_reports_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;

ALTER SEQUENCE public.evaluation_reports_id_seq OWNED BY public.evaluation_reports.id;

CREATE TABLE public.evaluation_sessions (
    id integer NOT NULL,
    course_id integer NOT NULL,
    user_id integer NOT NULL,
    name text NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    frozen_at timestamp with time zone,
    dataset_sha256 text,
    CONSTRAINT evaluation_sessions_check CHECK (((frozen_at IS NULL) = (dataset_sha256 IS NULL))),
    CONSTRAINT evaluation_sessions_name_check CHECK ((name <> ''::text))
);

CREATE SEQUENCE public.evaluation_sessions_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;

ALTER SEQUENCE public.evaluation_sessions_id_seq OWNED BY public.evaluation_sessions.id;

CREATE TABLE public.job_attempts (
    job_id bigint NOT NULL,
    attempt integer NOT NULL,
    lease_token uuid NOT NULL,
    worker text NOT NULL,
    started_at timestamp with time zone NOT NULL,
    ended_at timestamp with time zone,
    outcome text,
    error text,
    CONSTRAINT job_attempts_outcome_check CHECK ((outcome = ANY (ARRAY['succeeded'::text, 'failed'::text, 'lease_expired'::text, 'cancelled'::text, 'yielded'::text])))
);

CREATE TABLE public.jobs (
    id bigint NOT NULL,
    kind text NOT NULL,
    course_id integer NOT NULL,
    source_id integer,
    taxonomy_version_id integer,
    payload jsonb DEFAULT '{}'::jsonb NOT NULL,
    dedupe_key text NOT NULL,
    status text DEFAULT 'queued'::text NOT NULL,
    priority integer DEFAULT 0 NOT NULL,
    attempts integer DEFAULT 0 NOT NULL,
    max_attempts integer DEFAULT 5 NOT NULL,
    run_after timestamp with time zone DEFAULT now() NOT NULL,
    lease_token uuid,
    lease_owner text,
    lease_expires_at timestamp with time zone,
    heartbeat_at timestamp with time zone,
    progress real DEFAULT 0 NOT NULL,
    checkpoint jsonb,
    last_error text,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    started_at timestamp with time zone,
    finished_at timestamp with time zone,
    CONSTRAINT jobs_check CHECK (((status = 'running'::text) = ((lease_token IS NOT NULL) AND (lease_expires_at IS NOT NULL)))),
    CONSTRAINT jobs_check1 CHECK ((attempts <= max_attempts)),
    CONSTRAINT jobs_check2 CHECK (((kind <> 'ingest_source'::text) OR (source_id IS NOT NULL))),
    CONSTRAINT jobs_check3 CHECK (((kind <> ALL (ARRAY['activate_taxonomy'::text, 'fill_bank'::text])) OR (taxonomy_version_id IS NOT NULL))),
    CONSTRAINT jobs_kind_check CHECK ((kind = ANY (ARRAY['ingest_source'::text, 'crosslink'::text, 'build_taxonomy'::text, 'activate_taxonomy'::text, 'fill_bank'::text, 'transcribe_voice'::text, 'generate_questions'::text, 'summarize_topics'::text]))),
    CONSTRAINT jobs_max_attempts_check CHECK ((max_attempts > 0)),
    CONSTRAINT jobs_progress_check CHECK (((progress >= (0)::double precision) AND (progress <= (1)::double precision))),
    CONSTRAINT jobs_status_check CHECK ((status = ANY (ARRAY['queued'::text, 'running'::text, 'succeeded'::text, 'dead'::text, 'cancelled'::text])))
);

CREATE SEQUENCE public.jobs_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;

ALTER SEQUENCE public.jobs_id_seq OWNED BY public.jobs.id;

CREATE TABLE public.learner_events (
    id bigint NOT NULL,
    student_id integer NOT NULL,
    concept_id integer NOT NULL,
    kind text NOT NULL,
    attempt_id integer,
    answer_id integer,
    concept_migration_id integer,
    evidence_weight double precision,
    before jsonb,
    after jsonb NOT NULL,
    params_version integer NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT learner_events_check CHECK (((kind <> 'observation'::text) OR ((attempt_id IS NOT NULL) AND (evidence_weight IS NOT NULL)))),
    CONSTRAINT learner_events_check1 CHECK (((kind <> 'passive'::text) OR (answer_id IS NOT NULL))),
    CONSTRAINT learner_events_check2 CHECK (((kind <> 'migration'::text) OR (concept_migration_id IS NOT NULL))),
    CONSTRAINT learner_events_evidence_weight_check CHECK (((evidence_weight >= (0)::double precision) AND (evidence_weight <= (1)::double precision))),
    CONSTRAINT learner_events_kind_check CHECK ((kind = ANY (ARRAY['observation'::text, 'passive'::text, 'prior'::text, 'self_rating'::text, 'migration'::text])))
);

CREATE SEQUENCE public.learner_events_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;

ALTER SEQUENCE public.learner_events_id_seq OWNED BY public.learner_events.id;

CREATE TABLE public.learner_params (
    version integer NOT NULL,
    params jsonb NOT NULL,
    sha256 text NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL
);

CREATE TABLE public.misconceptions (
    id integer NOT NULL,
    concept_id integer NOT NULL,
    description text NOT NULL,
    created_by_run_id bigint,
    migrated_from_id integer
);

CREATE SEQUENCE public.misconceptions_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;

ALTER SEQUENCE public.misconceptions_id_seq OWNED BY public.misconceptions.id;

CREATE TABLE public.model_configs (
    id integer NOT NULL,
    kind text NOT NULL,
    name text NOT NULL,
    family text NOT NULL,
    version text NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT model_configs_family_check CHECK ((family <> ''::text)),
    CONSTRAINT model_configs_kind_check CHECK ((kind = ANY (ARRAY['llm'::text, 'vlm'::text, 'embedder'::text, 'reranker'::text, 'asr'::text, 'parser'::text]))),
    CONSTRAINT model_configs_name_check CHECK ((name <> ''::text)),
    CONSTRAINT model_configs_version_check CHECK ((version <> ''::text))
);

CREATE SEQUENCE public.model_configs_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;

ALTER SEQUENCE public.model_configs_id_seq OWNED BY public.model_configs.id;

CREATE TABLE public.model_runs (
    id bigint NOT NULL,
    model_id integer NOT NULL,
    role text NOT NULL,
    prompt_id integer,
    params jsonb DEFAULT '{}'::jsonb NOT NULL,
    input_sha256 text NOT NULL,
    output jsonb,
    status text NOT NULL,
    error text,
    tokens_in integer,
    tokens_out integer,
    latency_ms integer,
    job_id bigint,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT model_runs_check CHECK (((role = ANY (ARRAY['gen'::text, 'verify'::text, 'vlm'::text, 'judge'::text])) = (prompt_id IS NOT NULL))),
    CONSTRAINT model_runs_role_check CHECK ((role = ANY (ARRAY['gen'::text, 'verify'::text, 'vlm'::text, 'judge'::text, 'embed'::text, 'rerank'::text, 'asr'::text, 'parse'::text]))),
    CONSTRAINT model_runs_status_check CHECK ((status = ANY (ARRAY['ok'::text, 'invalid_output'::text, 'error'::text])))
);

CREATE SEQUENCE public.model_runs_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;

ALTER SEQUENCE public.model_runs_id_seq OWNED BY public.model_runs.id;

CREATE VIEW public.prerequisites AS
 SELECT taxonomy_version_id,
    src,
    dst,
    confidence
   FROM public.concept_edges
  WHERE (status = 'accepted'::text);

CREATE TABLE public.prompts (
    id integer NOT NULL,
    name text NOT NULL,
    version integer NOT NULL,
    sha256 text NOT NULL,
    template text NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT prompts_version_check CHECK ((version > 0))
);

CREATE SEQUENCE public.prompts_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;

ALTER SEQUENCE public.prompts_id_seq OWNED BY public.prompts.id;

CREATE TABLE public.question_concepts (
    question_id integer NOT NULL,
    concept_id integer NOT NULL,
    weight real NOT NULL,
    CONSTRAINT question_concepts_weight_check CHECK (((weight > (0)::double precision) AND (weight <= (1)::double precision)))
);

CREATE TABLE public.question_sources (
    question_id integer NOT NULL,
    unit_id integer NOT NULL,
    unit_origin text NOT NULL,
    CONSTRAINT question_sources_unit_origin_check CHECK ((unit_origin = ANY (ARRAY['source'::text, 'derived'::text])))
);

CREATE TABLE public.questions (
    id integer NOT NULL,
    course_id integer NOT NULL,
    taxonomy_version_id integer NOT NULL,
    type text NOT NULL,
    stem text NOT NULL,
    options jsonb,
    rubric jsonb,
    numeric_spec jsonb,
    explanation text NOT NULL,
    difficulty_label text NOT NULL,
    b double precision NOT NULL,
    b_var double precision NOT NULL,
    b_n integer DEFAULT 0 NOT NULL,
    signature text NOT NULL,
    stem_embedding public.vector(1024),
    embedding_model_id integer,
    generator_run_id bigint NOT NULL,
    verification_id integer,
    status text DEFAULT 'pending'::text NOT NULL,
    supersedes_id integer,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    reason text,
    dedup_threshold_id integer,
    CONSTRAINT questions_b_var_check CHECK ((b_var > (0)::double precision)),
    CONSTRAINT questions_check CHECK (((status <> ALL (ARRAY['verified'::text, 'rejected'::text])) OR (verification_id IS NOT NULL))),
    CONSTRAINT questions_check1 CHECK (((stem_embedding IS NULL) = (embedding_model_id IS NULL))),
    CONSTRAINT questions_difficulty_label_check CHECK ((difficulty_label = ANY (ARRAY['easy'::text, 'medium'::text, 'hard'::text]))),
    CONSTRAINT questions_rejected_reason CHECK (((status <> 'rejected'::text) OR (reason IS NOT NULL))),
    CONSTRAINT questions_status_check CHECK ((status = ANY (ARRAY['pending'::text, 'verified'::text, 'rejected'::text, 'retired'::text]))),
    CONSTRAINT questions_type_check CHECK ((type = ANY (ARRAY['mcq'::text, 'msq'::text, 'short'::text, 'numeric'::text])))
);

CREATE SEQUENCE public.questions_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;

ALTER SEQUENCE public.questions_id_seq OWNED BY public.questions.id;

CREATE TABLE public.retrieval_results (
    retrieval_id bigint NOT NULL,
    unit_id integer NOT NULL,
    via text NOT NULL,
    graph_path integer[],
    fts_rank integer,
    vec_rank integer,
    rrf real,
    rerank_score real,
    final_rank integer,
    CONSTRAINT retrieval_results_check CHECK (((via = 'graph'::text) = (graph_path IS NOT NULL))),
    CONSTRAINT retrieval_results_via_check CHECK ((via = ANY (ARRAY['direct'::text, 'graph'::text])))
);

CREATE TABLE public.retrievals (
    id bigint NOT NULL,
    course_id integer NOT NULL,
    taxonomy_version_id integer,
    query text NOT NULL,
    scope jsonb NOT NULL,
    mode text NOT NULL,
    embedding_model_id integer NOT NULL,
    reranker_model_id integer,
    sufficiency_threshold_id integer,
    top_rerank_score real,
    sufficiency_run_id bigint,
    sufficient boolean NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    category text,
    evidence jsonb,
    CONSTRAINT retrievals_category_check CHECK ((category = ANY (ARRAY['course_supported'::text, 'course_mentioned'::text, 'course_related'::text, 'off_topic'::text]))),
    CONSTRAINT retrievals_check CHECK (((mode = ANY (ARRAY['rerank'::text, 'full'::text])) = (reranker_model_id IS NOT NULL))),
    CONSTRAINT retrievals_mode_check CHECK ((mode = ANY (ARRAY['vector'::text, 'hybrid'::text, 'rerank'::text, 'full'::text])))
);

CREATE SEQUENCE public.retrievals_id_seq
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;

ALTER SEQUENCE public.retrievals_id_seq OWNED BY public.retrievals.id;

CREATE TABLE public.schema_migrations (
    version integer NOT NULL,
    name text NOT NULL,
    sha256 text NOT NULL,
    applied_at timestamp with time zone DEFAULT now() NOT NULL
);

CREATE TABLE public.source_artifacts (
    id integer NOT NULL,
    source_id integer NOT NULL,
    kind text NOT NULL,
    ingest_key text NOT NULL,
    path text NOT NULL,
    sha256 text NOT NULL,
    bytes bigint NOT NULL,
    unit_id integer,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT source_artifacts_bytes_check CHECK ((bytes > 0)),
    CONSTRAINT source_artifacts_check CHECK (((kind = 'converted_pdf'::text) = (unit_id IS NULL))),
    CONSTRAINT source_artifacts_kind_check CHECK ((kind = ANY (ARRAY['converted_pdf'::text, 'figure'::text, 'slide'::text, 'keyframe'::text])))
);

CREATE SEQUENCE public.source_artifacts_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;

ALTER SEQUENCE public.source_artifacts_id_seq OWNED BY public.source_artifacts.id;

CREATE TABLE public.sources (
    id integer NOT NULL,
    course_id integer NOT NULL,
    kind text NOT NULL,
    filename text NOT NULL,
    path text NOT NULL,
    pdf_path text,
    sha256 text NOT NULL,
    bytes bigint NOT NULL,
    state text DEFAULT 'queued'::text NOT NULL,
    error text,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    retired_at timestamp with time zone,
    retired_from_state text,
    CONSTRAINT sources_bytes_check CHECK ((bytes > 0)),
    CONSTRAINT sources_check CHECK (((state = 'retired'::text) = (retired_at IS NOT NULL))),
    CONSTRAINT sources_kind_check CHECK ((kind = ANY (ARRAY['pdf'::text, 'pptx'::text, 'video'::text]))),
    CONSTRAINT sources_retired_from_state_check CHECK ((retired_from_state = ANY (ARRAY['ready'::text, 'failed'::text, 'queued'::text]))),
    CONSTRAINT sources_state_check CHECK ((state = ANY (ARRAY['queued'::text, 'processing'::text, 'ready'::text, 'failed'::text, 'retired'::text])))
);

CREATE SEQUENCE public.sources_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;

ALTER SEQUENCE public.sources_id_seq OWNED BY public.sources.id;

CREATE TABLE public.student_concepts (
    student_id integer NOT NULL,
    concept_id integer NOT NULL,
    theta double precision NOT NULL,
    theta_var double precision NOT NULL,
    n_obs integer DEFAULT 0 NOT NULL,
    exposure integer DEFAULT 0 NOT NULL,
    half_life_days double precision NOT NULL,
    last_practiced timestamp with time zone,
    self_rating integer,
    last_event_id bigint,
    CONSTRAINT student_concepts_half_life_days_check CHECK ((half_life_days > (0)::double precision)),
    CONSTRAINT student_concepts_self_rating_check CHECK (((self_rating >= 1) AND (self_rating <= 5))),
    CONSTRAINT student_concepts_theta_var_check CHECK ((theta_var > (0)::double precision))
);

CREATE TABLE public.students (
    id integer NOT NULL,
    name text NOT NULL,
    goals text DEFAULT ''::text NOT NULL,
    exam_date date,
    language text DEFAULT 'en'::text NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    user_id integer,
    CONSTRAINT students_language_check CHECK ((language = ANY (ARRAY['en'::text, 'hi'::text])))
);

CREATE SEQUENCE public.students_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;

ALTER SEQUENCE public.students_id_seq OWNED BY public.students.id;

CREATE TABLE public.taxonomy_versions (
    id integer NOT NULL,
    course_id integer NOT NULL,
    version integer NOT NULL,
    status text DEFAULT 'building'::text NOT NULL,
    parent_version_id integer,
    config jsonb NOT NULL,
    warnings jsonb DEFAULT '[]'::jsonb NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    activated_at timestamp with time zone,
    CONSTRAINT taxonomy_versions_check CHECK (((status = 'activated'::text) = (activated_at IS NOT NULL))),
    CONSTRAINT taxonomy_versions_status_check CHECK ((status = ANY (ARRAY['building'::text, 'candidate'::text, 'activated'::text, 'rejected'::text, 'failed'::text]))),
    CONSTRAINT taxonomy_versions_version_check CHECK ((version > 0))
);

CREATE SEQUENCE public.taxonomy_versions_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;

ALTER SEQUENCE public.taxonomy_versions_id_seq OWNED BY public.taxonomy_versions.id;

CREATE TABLE public.thresholds (
    id integer NOT NULL,
    name text NOT NULL,
    model_id integer NOT NULL,
    value real NOT NULL,
    method text NOT NULL,
    objective text,
    calibration_sha text,
    n_samples integer,
    distribution jsonb,
    metrics jsonb,
    active boolean DEFAULT true NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT thresholds_check CHECK (((method = 'provisional'::text) OR ((calibration_sha IS NOT NULL) AND (n_samples > 0) AND (distribution IS NOT NULL)))),
    CONSTRAINT thresholds_method_check CHECK ((method = ANY (ARRAY['provisional'::text, 'calibrated'::text]))),
    CONSTRAINT thresholds_name_check CHECK ((name = ANY (ARRAY['sufficiency'::text, 'crosslink_cosine'::text, 'dedup_stem_cosine'::text, 'cluster_distance'::text, 'tag_min_cosine'::text, 'edge_confidence'::text])))
);

CREATE SEQUENCE public.thresholds_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;

ALTER SEQUENCE public.thresholds_id_seq OWNED BY public.thresholds.id;

CREATE TABLE public.unit_concepts (
    unit_id integer NOT NULL,
    concept_id integer NOT NULL,
    taxonomy_version_id integer NOT NULL,
    weight real NOT NULL,
    role text NOT NULL,
    match_cosine real NOT NULL,
    status text NOT NULL,
    CONSTRAINT unit_concepts_role_check CHECK ((role = ANY (ARRAY['definition'::text, 'example'::text, 'derivation'::text, 'figure'::text, 'mention'::text]))),
    CONSTRAINT unit_concepts_status_check CHECK ((status = ANY (ARRAY['accepted'::text, 'needs_review'::text, 'rejected'::text]))),
    CONSTRAINT unit_concepts_weight_check CHECK (((weight > (0)::double precision) AND (weight <= (1)::double precision)))
);

CREATE TABLE public.unit_links (
    unit_a integer NOT NULL,
    unit_b integer NOT NULL,
    score real NOT NULL,
    embedding_model_id integer NOT NULL,
    threshold_id integer NOT NULL,
    CONSTRAINT unit_links_check CHECK ((unit_a <> unit_b))
);

CREATE TABLE public.unit_tagging (
    unit_id integer NOT NULL,
    taxonomy_version_id integer NOT NULL,
    status text NOT NULL,
    reason text,
    extraction_run_id bigint,
    CONSTRAINT unit_tagging_status_check CHECK ((status = ANY (ARRAY['tagged'::text, 'untagged'::text, 'needs_review'::text])))
);

CREATE TABLE public.users (
    id integer NOT NULL,
    username text NOT NULL,
    password_hash text NOT NULL,
    display_name text NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    token_version integer DEFAULT 0 NOT NULL,
    active_course_id integer,
    voice_language text DEFAULT 'auto'::text NOT NULL,
    CONSTRAINT users_voice_language_check CHECK ((voice_language = ANY (ARRAY['auto'::text, 'en'::text, 'hi'::text])))
);

CREATE SEQUENCE public.users_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;

ALTER SEQUENCE public.users_id_seq OWNED BY public.users.id;

CREATE TABLE public.verifications (
    id integer NOT NULL,
    target_kind text NOT NULL,
    generator_run_id bigint,
    generator_model_id integer,
    generator_family text,
    verifier_run_id bigint NOT NULL,
    verifier_model_id integer NOT NULL,
    verifier_family text NOT NULL,
    level smallint GENERATED ALWAYS AS (
CASE
    WHEN (generator_run_id IS NULL) THEN NULL::integer
    WHEN (generator_family <> verifier_family) THEN 3
    WHEN (generator_model_id <> verifier_model_id) THEN 2
    ELSE 1
END) STORED,
    passed boolean NOT NULL,
    details jsonb DEFAULT '{}'::jsonb NOT NULL,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    CONSTRAINT verifications_check CHECK ((generator_run_id IS DISTINCT FROM verifier_run_id)),
    CONSTRAINT verifications_check1 CHECK ((num_nulls(generator_run_id, generator_model_id, generator_family) = ANY (ARRAY[0, 3]))),
    CONSTRAINT verifications_target_kind_check CHECK ((target_kind = ANY (ARRAY['question'::text, 'answer_claims'::text, 'prereq_edges'::text, 'enriched_claims'::text, 'interactive_visual'::text])))
);

CREATE SEQUENCE public.verifications_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;

ALTER SEQUENCE public.verifications_id_seq OWNED BY public.verifications.id;

CREATE TABLE public.voice_transcriptions (
    id integer NOT NULL,
    student_id integer NOT NULL,
    course_id integer NOT NULL,
    job_id bigint NOT NULL,
    audio_path text,
    mime text NOT NULL,
    sha256 text NOT NULL,
    bytes bigint NOT NULL,
    duration_seconds real NOT NULL,
    requested_language text NOT NULL,
    detected_language text,
    asr_model_id integer,
    transcript text,
    created_at timestamp with time zone DEFAULT now() NOT NULL,
    finished_at timestamp with time zone,
    audio_deleted_at timestamp with time zone,
    acknowledged_at timestamp with time zone,
    CONSTRAINT voice_transcriptions_bytes_check CHECK ((bytes > 0)),
    CONSTRAINT voice_transcriptions_check CHECK (((audio_path IS NULL) = (audio_deleted_at IS NOT NULL))),
    CONSTRAINT voice_transcriptions_duration_seconds_check CHECK ((duration_seconds > (0)::double precision)),
    CONSTRAINT voice_transcriptions_requested_language_check CHECK ((requested_language = ANY (ARRAY['auto'::text, 'en'::text, 'hi'::text])))
);

CREATE SEQUENCE public.voice_transcriptions_id_seq
    AS integer
    START WITH 1
    INCREMENT BY 1
    NO MINVALUE
    NO MAXVALUE
    CACHE 1;

ALTER SEQUENCE public.voice_transcriptions_id_seq OWNED BY public.voice_transcriptions.id;

ALTER TABLE ONLY public.answers ALTER COLUMN id SET DEFAULT nextval('public.answers_id_seq'::regclass);

ALTER TABLE ONLY public.assessments ALTER COLUMN id SET DEFAULT nextval('public.assessments_id_seq'::regclass);

ALTER TABLE ONLY public.attempts ALTER COLUMN id SET DEFAULT nextval('public.attempts_id_seq'::regclass);

ALTER TABLE ONLY public.chat_messages ALTER COLUMN id SET DEFAULT nextval('public.chat_messages_id_seq'::regclass);

ALTER TABLE ONLY public.concept_migrations ALTER COLUMN id SET DEFAULT nextval('public.concept_migrations_id_seq'::regclass);

ALTER TABLE ONLY public.concepts ALTER COLUMN id SET DEFAULT nextval('public.concepts_id_seq'::regclass);

ALTER TABLE ONLY public.content_units ALTER COLUMN id SET DEFAULT nextval('public.content_units_id_seq'::regclass);

ALTER TABLE ONLY public.course_events ALTER COLUMN id SET DEFAULT nextval('public.course_events_id_seq'::regclass);

ALTER TABLE ONLY public.courses ALTER COLUMN id SET DEFAULT nextval('public.courses_id_seq'::regclass);

ALTER TABLE ONLY public.evaluation_items ALTER COLUMN id SET DEFAULT nextval('public.evaluation_items_id_seq'::regclass);

ALTER TABLE ONLY public.evaluation_reports ALTER COLUMN id SET DEFAULT nextval('public.evaluation_reports_id_seq'::regclass);

ALTER TABLE ONLY public.evaluation_sessions ALTER COLUMN id SET DEFAULT nextval('public.evaluation_sessions_id_seq'::regclass);

ALTER TABLE ONLY public.jobs ALTER COLUMN id SET DEFAULT nextval('public.jobs_id_seq'::regclass);

ALTER TABLE ONLY public.learner_events ALTER COLUMN id SET DEFAULT nextval('public.learner_events_id_seq'::regclass);

ALTER TABLE ONLY public.misconceptions ALTER COLUMN id SET DEFAULT nextval('public.misconceptions_id_seq'::regclass);

ALTER TABLE ONLY public.model_configs ALTER COLUMN id SET DEFAULT nextval('public.model_configs_id_seq'::regclass);

ALTER TABLE ONLY public.model_runs ALTER COLUMN id SET DEFAULT nextval('public.model_runs_id_seq'::regclass);

ALTER TABLE ONLY public.prompts ALTER COLUMN id SET DEFAULT nextval('public.prompts_id_seq'::regclass);

ALTER TABLE ONLY public.questions ALTER COLUMN id SET DEFAULT nextval('public.questions_id_seq'::regclass);

ALTER TABLE ONLY public.retrievals ALTER COLUMN id SET DEFAULT nextval('public.retrievals_id_seq'::regclass);

ALTER TABLE ONLY public.source_artifacts ALTER COLUMN id SET DEFAULT nextval('public.source_artifacts_id_seq'::regclass);

ALTER TABLE ONLY public.sources ALTER COLUMN id SET DEFAULT nextval('public.sources_id_seq'::regclass);

ALTER TABLE ONLY public.students ALTER COLUMN id SET DEFAULT nextval('public.students_id_seq'::regclass);

ALTER TABLE ONLY public.taxonomy_versions ALTER COLUMN id SET DEFAULT nextval('public.taxonomy_versions_id_seq'::regclass);

ALTER TABLE ONLY public.thresholds ALTER COLUMN id SET DEFAULT nextval('public.thresholds_id_seq'::regclass);

ALTER TABLE ONLY public.users ALTER COLUMN id SET DEFAULT nextval('public.users_id_seq'::regclass);

ALTER TABLE ONLY public.verifications ALTER COLUMN id SET DEFAULT nextval('public.verifications_id_seq'::regclass);

ALTER TABLE ONLY public.voice_transcriptions ALTER COLUMN id SET DEFAULT nextval('public.voice_transcriptions_id_seq'::regclass);

ALTER TABLE ONLY public.answer_claims
    ADD CONSTRAINT answer_claims_pkey PRIMARY KEY (answer_id, idx);

ALTER TABLE ONLY public.answer_visuals
    ADD CONSTRAINT answer_visuals_pkey PRIMARY KEY (answer_id);

ALTER TABLE ONLY public.answers
    ADD CONSTRAINT answers_pkey PRIMARY KEY (id);

ALTER TABLE ONLY public.assessments
    ADD CONSTRAINT assessments_pkey PRIMARY KEY (id);

ALTER TABLE ONLY public.attempts
    ADD CONSTRAINT attempts_pkey PRIMARY KEY (id);

ALTER TABLE ONLY public.chat_messages
    ADD CONSTRAINT chat_messages_pkey PRIMARY KEY (id);

ALTER TABLE ONLY public.claim_citations
    ADD CONSTRAINT claim_citations_pkey PRIMARY KEY (answer_id, claim_idx, unit_id);

ALTER TABLE ONLY public.concept_edge_evidence
    ADD CONSTRAINT concept_edge_evidence_pkey PRIMARY KEY (src, dst, unit_id);

ALTER TABLE ONLY public.concept_edges
    ADD CONSTRAINT concept_edges_pkey PRIMARY KEY (src, dst);

ALTER TABLE ONLY public.concept_migrations
    ADD CONSTRAINT concept_migrations_from_version_id_to_version_id_from_conce_key UNIQUE NULLS NOT DISTINCT (from_version_id, to_version_id, from_concept_id, to_concept_id);

ALTER TABLE ONLY public.concept_migrations
    ADD CONSTRAINT concept_migrations_pkey PRIMARY KEY (id);

ALTER TABLE ONLY public.concept_summaries
    ADD CONSTRAINT concept_summaries_pkey PRIMARY KEY (concept_id);

ALTER TABLE ONLY public.concepts
    ADD CONSTRAINT concepts_id_taxonomy_version_id_key UNIQUE (id, taxonomy_version_id);

ALTER TABLE ONLY public.concepts
    ADD CONSTRAINT concepts_pkey PRIMARY KEY (id);

ALTER TABLE ONLY public.concepts
    ADD CONSTRAINT concepts_taxonomy_version_id_name_key UNIQUE (taxonomy_version_id, name);

ALTER TABLE ONLY public.content_units
    ADD CONSTRAINT content_units_id_origin_key UNIQUE (id, origin);

ALTER TABLE ONLY public.content_units
    ADD CONSTRAINT content_units_pkey PRIMARY KEY (id);

ALTER TABLE ONLY public.content_units
    ADD CONSTRAINT content_units_source_id_ingest_key_key UNIQUE (source_id, ingest_key);

ALTER TABLE ONLY public.course_events
    ADD CONSTRAINT course_events_pkey PRIMARY KEY (id);

ALTER TABLE ONLY public.course_state_transitions
    ADD CONSTRAINT course_state_transitions_pkey PRIMARY KEY (from_state, to_state);

ALTER TABLE ONLY public.courses
    ADD CONSTRAINT courses_pkey PRIMARY KEY (id);

ALTER TABLE ONLY public.evaluation_items
    ADD CONSTRAINT evaluation_items_pkey PRIMARY KEY (id);

ALTER TABLE ONLY public.evaluation_items
    ADD CONSTRAINT evaluation_items_session_id_answer_id_key UNIQUE (session_id, answer_id);

ALTER TABLE ONLY public.evaluation_reports
    ADD CONSTRAINT evaluation_reports_pkey PRIMARY KEY (id);

ALTER TABLE ONLY public.evaluation_reports
    ADD CONSTRAINT evaluation_reports_run_dir_key UNIQUE (run_dir);

ALTER TABLE ONLY public.evaluation_sessions
    ADD CONSTRAINT evaluation_sessions_pkey PRIMARY KEY (id);

ALTER TABLE ONLY public.job_attempts
    ADD CONSTRAINT job_attempts_pkey PRIMARY KEY (job_id, attempt);

ALTER TABLE ONLY public.jobs
    ADD CONSTRAINT jobs_pkey PRIMARY KEY (id);

ALTER TABLE ONLY public.learner_events
    ADD CONSTRAINT learner_events_pkey PRIMARY KEY (id);

ALTER TABLE ONLY public.learner_params
    ADD CONSTRAINT learner_params_pkey PRIMARY KEY (version);

ALTER TABLE ONLY public.misconceptions
    ADD CONSTRAINT misconceptions_carry_once UNIQUE (concept_id, migrated_from_id);

ALTER TABLE ONLY public.misconceptions
    ADD CONSTRAINT misconceptions_pkey PRIMARY KEY (id);

ALTER TABLE ONLY public.model_configs
    ADD CONSTRAINT model_configs_id_family_key UNIQUE (id, family);

ALTER TABLE ONLY public.model_configs
    ADD CONSTRAINT model_configs_name_version_key UNIQUE (name, version);

ALTER TABLE ONLY public.model_configs
    ADD CONSTRAINT model_configs_pkey PRIMARY KEY (id);

ALTER TABLE ONLY public.model_runs
    ADD CONSTRAINT model_runs_id_model_id_key UNIQUE (id, model_id);

ALTER TABLE ONLY public.model_runs
    ADD CONSTRAINT model_runs_pkey PRIMARY KEY (id);

ALTER TABLE ONLY public.prompts
    ADD CONSTRAINT prompts_name_version_key UNIQUE (name, version);

ALTER TABLE ONLY public.prompts
    ADD CONSTRAINT prompts_pkey PRIMARY KEY (id);

ALTER TABLE ONLY public.question_concepts
    ADD CONSTRAINT question_concepts_pkey PRIMARY KEY (question_id, concept_id);

ALTER TABLE ONLY public.question_sources
    ADD CONSTRAINT question_sources_pkey PRIMARY KEY (question_id, unit_id);

ALTER TABLE ONLY public.questions
    ADD CONSTRAINT questions_pkey PRIMARY KEY (id);

ALTER TABLE ONLY public.retrieval_results
    ADD CONSTRAINT retrieval_results_pkey PRIMARY KEY (retrieval_id, unit_id);

ALTER TABLE ONLY public.retrievals
    ADD CONSTRAINT retrievals_pkey PRIMARY KEY (id);

ALTER TABLE ONLY public.schema_migrations
    ADD CONSTRAINT schema_migrations_pkey PRIMARY KEY (version);

ALTER TABLE ONLY public.source_artifacts
    ADD CONSTRAINT source_artifacts_path_key UNIQUE (path);

ALTER TABLE ONLY public.source_artifacts
    ADD CONSTRAINT source_artifacts_pkey PRIMARY KEY (id);

ALTER TABLE ONLY public.source_artifacts
    ADD CONSTRAINT source_artifacts_source_id_kind_ingest_key_key UNIQUE (source_id, kind, ingest_key);

ALTER TABLE ONLY public.sources
    ADD CONSTRAINT sources_course_id_sha256_key UNIQUE (course_id, sha256);

ALTER TABLE ONLY public.sources
    ADD CONSTRAINT sources_pkey PRIMARY KEY (id);

ALTER TABLE ONLY public.student_concepts
    ADD CONSTRAINT student_concepts_pkey PRIMARY KEY (student_id, concept_id);

ALTER TABLE ONLY public.students
    ADD CONSTRAINT students_pkey PRIMARY KEY (id);

ALTER TABLE ONLY public.taxonomy_versions
    ADD CONSTRAINT taxonomy_versions_course_id_version_key UNIQUE (course_id, version);

ALTER TABLE ONLY public.taxonomy_versions
    ADD CONSTRAINT taxonomy_versions_id_course_id_key UNIQUE (id, course_id);

ALTER TABLE ONLY public.taxonomy_versions
    ADD CONSTRAINT taxonomy_versions_pkey PRIMARY KEY (id);

ALTER TABLE ONLY public.thresholds
    ADD CONSTRAINT thresholds_pkey PRIMARY KEY (id);

ALTER TABLE ONLY public.unit_concepts
    ADD CONSTRAINT unit_concepts_pkey PRIMARY KEY (unit_id, concept_id);

ALTER TABLE ONLY public.unit_links
    ADD CONSTRAINT unit_links_pkey PRIMARY KEY (unit_a, unit_b);

ALTER TABLE ONLY public.unit_tagging
    ADD CONSTRAINT unit_tagging_pkey PRIMARY KEY (unit_id, taxonomy_version_id);

ALTER TABLE ONLY public.users
    ADD CONSTRAINT users_pkey PRIMARY KEY (id);

ALTER TABLE ONLY public.users
    ADD CONSTRAINT users_username_key UNIQUE (username);

ALTER TABLE ONLY public.verifications
    ADD CONSTRAINT verifications_pkey PRIMARY KEY (id);

ALTER TABLE ONLY public.voice_transcriptions
    ADD CONSTRAINT voice_transcriptions_job_id_key UNIQUE (job_id);

ALTER TABLE ONLY public.voice_transcriptions
    ADD CONSTRAINT voice_transcriptions_pkey PRIMARY KEY (id);

CREATE INDEX attempts_assessment ON public.attempts USING btree (assessment_id, id);

CREATE INDEX attempts_student ON public.attempts USING btree (student_id, question_id);

CREATE INDEX chat_messages_conversation ON public.chat_messages USING btree (student_id, course_id, id) WHERE (cleared_at IS NULL);

CREATE UNIQUE INDEX chat_messages_question ON public.chat_messages USING btree (question_id) WHERE (question_id IS NOT NULL);

CREATE INDEX concept_edges_dst ON public.concept_edges USING btree (dst) WHERE (status = 'accepted'::text);

CREATE INDEX concept_edges_src ON public.concept_edges USING btree (src) WHERE (status = 'accepted'::text);

CREATE INDEX content_units_emb ON public.content_units USING hnsw (embedding public.vector_cosine_ops);

CREATE INDEX content_units_source ON public.content_units USING btree (source_id, order_idx);

CREATE INDEX content_units_tsv ON public.content_units USING gin (tsv);

CREATE INDEX idx_courses_owner ON public.courses USING btree (owner_user_id);

CREATE INDEX idx_evaluation_reports_session ON public.evaluation_reports USING btree (session_id);

CREATE INDEX idx_evaluation_sessions_course ON public.evaluation_sessions USING btree (course_id, user_id);

CREATE UNIQUE INDEX idx_students_user ON public.students USING btree (user_id) WHERE (user_id IS NOT NULL);

CREATE UNIQUE INDEX idx_users_username_lower ON public.users USING btree (lower(username));

CREATE INDEX jobs_claimable ON public.jobs USING btree (priority DESC, run_after) WHERE (status = 'queued'::text);

CREATE UNIQUE INDEX jobs_dedupe_active ON public.jobs USING btree (dedupe_key) WHERE (status = ANY (ARRAY['queued'::text, 'running'::text]));

CREATE INDEX jobs_leases ON public.jobs USING btree (lease_expires_at) WHERE (status = 'running'::text);

CREATE INDEX learner_events_student ON public.learner_events USING btree (student_id, concept_id, id);

CREATE INDEX model_runs_reuse ON public.model_runs USING btree (model_id, prompt_id, input_sha256) WHERE (status = 'ok'::text);

CREATE INDEX question_concepts_concept ON public.question_concepts USING btree (concept_id);

CREATE INDEX questions_course_status ON public.questions USING btree (course_id, status);

CREATE UNIQUE INDEX questions_signature ON public.questions USING btree (course_id, signature) WHERE (status = ANY (ARRAY['pending'::text, 'verified'::text]));

CREATE INDEX source_artifacts_unit ON public.source_artifacts USING btree (unit_id);

CREATE UNIQUE INDEX taxonomy_one_pending ON public.taxonomy_versions USING btree (course_id) WHERE (status = ANY (ARRAY['building'::text, 'candidate'::text]));

CREATE UNIQUE INDEX thresholds_one_active ON public.thresholds USING btree (name, model_id) WHERE active;

CREATE INDEX unit_concepts_concept ON public.unit_concepts USING btree (concept_id) WHERE (status = 'accepted'::text);

CREATE INDEX unit_links_b ON public.unit_links USING btree (unit_b);

CREATE INDEX voice_transcriptions_owner ON public.voice_transcriptions USING btree (student_id, course_id, id DESC);

CREATE TRIGGER answer_claims_append_only BEFORE UPDATE ON public.answer_claims FOR EACH ROW EXECUTE FUNCTION public.forbid_update();

CREATE TRIGGER answer_visuals_append_only BEFORE UPDATE ON public.answer_visuals FOR EACH ROW EXECUTE FUNCTION public.forbid_update();

CREATE TRIGGER claim_citations_append_only BEFORE UPDATE ON public.claim_citations FOR EACH ROW EXECUTE FUNCTION public.forbid_update();

CREATE TRIGGER concept_edges_acyclic BEFORE INSERT OR UPDATE OF status ON public.concept_edges FOR EACH ROW EXECUTE FUNCTION public.forbid_prereq_cycle();

CREATE CONSTRAINT TRIGGER concept_migrations_weights AFTER INSERT ON public.concept_migrations DEFERRABLE INITIALLY DEFERRED FOR EACH ROW EXECUTE FUNCTION public.check_migration_weights();

CREATE TRIGGER course_events_append_only BEFORE UPDATE ON public.course_events FOR EACH ROW EXECUTE FUNCTION public.forbid_update();

CREATE TRIGGER course_events_apply BEFORE INSERT ON public.course_events FOR EACH ROW EXECUTE FUNCTION public.apply_course_event();

CREATE TRIGGER courses_state_guard BEFORE INSERT OR UPDATE OF state ON public.courses FOR EACH ROW EXECUTE FUNCTION public.guard_course_state();

CREATE TRIGGER learner_events_append_only BEFORE UPDATE ON public.learner_events FOR EACH ROW EXECUTE FUNCTION public.forbid_update();

CREATE TRIGGER learner_params_append_only BEFORE UPDATE ON public.learner_params FOR EACH ROW EXECUTE FUNCTION public.forbid_update();

CREATE TRIGGER model_configs_append_only BEFORE UPDATE ON public.model_configs FOR EACH ROW EXECUTE FUNCTION public.forbid_update();

CREATE TRIGGER model_runs_append_only BEFORE UPDATE ON public.model_runs FOR EACH ROW EXECUTE FUNCTION public.forbid_model_run_update();

CREATE TRIGGER prompts_append_only BEFORE UPDATE ON public.prompts FOR EACH ROW EXECUTE FUNCTION public.forbid_update();

CREATE TRIGGER retrieval_results_append_only BEFORE UPDATE ON public.retrieval_results FOR EACH ROW EXECUTE FUNCTION public.forbid_update();

CREATE TRIGGER unit_links_guard BEFORE INSERT OR UPDATE ON public.unit_links FOR EACH ROW EXECUTE FUNCTION public.guard_unit_link();

CREATE TRIGGER verifications_append_only BEFORE UPDATE ON public.verifications FOR EACH ROW EXECUTE FUNCTION public.forbid_update();

ALTER TABLE ONLY public.answer_claims
    ADD CONSTRAINT answer_claims_answer_id_fkey FOREIGN KEY (answer_id) REFERENCES public.answers(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.answer_claims
    ADD CONSTRAINT answer_claims_enrichment_verification_id_fkey FOREIGN KEY (enrichment_verification_id) REFERENCES public.verifications(id);

ALTER TABLE ONLY public.answer_visuals
    ADD CONSTRAINT answer_visuals_answer_id_fkey FOREIGN KEY (answer_id) REFERENCES public.answers(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.answer_visuals
    ADD CONSTRAINT answer_visuals_generator_run_id_fkey FOREIGN KEY (generator_run_id) REFERENCES public.model_runs(id);

ALTER TABLE ONLY public.answer_visuals
    ADD CONSTRAINT answer_visuals_verification_id_fkey FOREIGN KEY (verification_id) REFERENCES public.verifications(id);

ALTER TABLE ONLY public.answers
    ADD CONSTRAINT answers_generator_run_id_fkey FOREIGN KEY (generator_run_id) REFERENCES public.model_runs(id);

ALTER TABLE ONLY public.answers
    ADD CONSTRAINT answers_repair_run_id_fkey FOREIGN KEY (repair_run_id) REFERENCES public.model_runs(id);

ALTER TABLE ONLY public.answers
    ADD CONSTRAINT answers_retrieval_id_fkey FOREIGN KEY (retrieval_id) REFERENCES public.retrievals(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.answers
    ADD CONSTRAINT answers_translation_run_id_fkey FOREIGN KEY (translation_run_id) REFERENCES public.model_runs(id);

ALTER TABLE ONLY public.answers
    ADD CONSTRAINT answers_verification_id_fkey FOREIGN KEY (verification_id) REFERENCES public.verifications(id);

ALTER TABLE ONLY public.assessments
    ADD CONSTRAINT assessments_course_id_fkey FOREIGN KEY (course_id) REFERENCES public.courses(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.assessments
    ADD CONSTRAINT assessments_generation_job_id_fkey FOREIGN KEY (generation_job_id) REFERENCES public.jobs(id) ON DELETE SET NULL;

ALTER TABLE ONLY public.assessments
    ADD CONSTRAINT assessments_student_id_fkey FOREIGN KEY (student_id) REFERENCES public.students(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.assessments
    ADD CONSTRAINT assessments_taxonomy_version_id_fkey FOREIGN KEY (taxonomy_version_id) REFERENCES public.taxonomy_versions(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.attempts
    ADD CONSTRAINT attempts_assessment_id_fkey FOREIGN KEY (assessment_id) REFERENCES public.assessments(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.attempts
    ADD CONSTRAINT attempts_grading_run_id_fkey FOREIGN KEY (grading_run_id) REFERENCES public.model_runs(id);

ALTER TABLE ONLY public.attempts
    ADD CONSTRAINT attempts_misconception_id_fkey FOREIGN KEY (misconception_id) REFERENCES public.misconceptions(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.attempts
    ADD CONSTRAINT attempts_question_id_fkey FOREIGN KEY (question_id) REFERENCES public.questions(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.attempts
    ADD CONSTRAINT attempts_student_id_fkey FOREIGN KEY (student_id) REFERENCES public.students(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.chat_messages
    ADD CONSTRAINT chat_messages_answer_id_fkey FOREIGN KEY (answer_id) REFERENCES public.answers(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.chat_messages
    ADD CONSTRAINT chat_messages_course_id_fkey FOREIGN KEY (course_id) REFERENCES public.courses(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.chat_messages
    ADD CONSTRAINT chat_messages_question_id_fkey FOREIGN KEY (question_id) REFERENCES public.chat_messages(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.chat_messages
    ADD CONSTRAINT chat_messages_student_id_fkey FOREIGN KEY (student_id) REFERENCES public.students(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.chat_messages
    ADD CONSTRAINT chat_messages_voice_transcription_id_fkey FOREIGN KEY (voice_transcription_id) REFERENCES public.voice_transcriptions(id) ON DELETE SET NULL;

ALTER TABLE ONLY public.claim_citations
    ADD CONSTRAINT claim_citations_answer_id_claim_idx_fkey FOREIGN KEY (answer_id, claim_idx) REFERENCES public.answer_claims(answer_id, idx) ON DELETE CASCADE;

ALTER TABLE ONLY public.claim_citations
    ADD CONSTRAINT claim_citations_unit_id_unit_origin_fkey FOREIGN KEY (unit_id, unit_origin) REFERENCES public.content_units(id, origin) ON DELETE CASCADE;

ALTER TABLE ONLY public.concept_edge_evidence
    ADD CONSTRAINT concept_edge_evidence_src_dst_fkey FOREIGN KEY (src, dst) REFERENCES public.concept_edges(src, dst) ON DELETE CASCADE;

ALTER TABLE ONLY public.concept_edge_evidence
    ADD CONSTRAINT concept_edge_evidence_unit_id_fkey FOREIGN KEY (unit_id) REFERENCES public.content_units(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.concept_edges
    ADD CONSTRAINT concept_edges_dst_taxonomy_version_id_fkey FOREIGN KEY (dst, taxonomy_version_id) REFERENCES public.concepts(id, taxonomy_version_id) ON DELETE CASCADE;

ALTER TABLE ONLY public.concept_edges
    ADD CONSTRAINT concept_edges_src_taxonomy_version_id_fkey FOREIGN KEY (src, taxonomy_version_id) REFERENCES public.concepts(id, taxonomy_version_id) ON DELETE CASCADE;

ALTER TABLE ONLY public.concept_edges
    ADD CONSTRAINT concept_edges_threshold_id_fkey FOREIGN KEY (threshold_id) REFERENCES public.thresholds(id);

ALTER TABLE ONLY public.concept_edges
    ADD CONSTRAINT concept_edges_verification_id_fkey FOREIGN KEY (verification_id) REFERENCES public.verifications(id);

ALTER TABLE ONLY public.concept_migrations
    ADD CONSTRAINT concept_migrations_from_concept_id_from_version_id_fkey FOREIGN KEY (from_concept_id, from_version_id) REFERENCES public.concepts(id, taxonomy_version_id) ON DELETE CASCADE;

ALTER TABLE ONLY public.concept_migrations
    ADD CONSTRAINT concept_migrations_from_version_id_fkey FOREIGN KEY (from_version_id) REFERENCES public.taxonomy_versions(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.concept_migrations
    ADD CONSTRAINT concept_migrations_to_concept_id_to_version_id_fkey FOREIGN KEY (to_concept_id, to_version_id) REFERENCES public.concepts(id, taxonomy_version_id) ON DELETE CASCADE;

ALTER TABLE ONLY public.concept_migrations
    ADD CONSTRAINT concept_migrations_to_version_id_fkey FOREIGN KEY (to_version_id) REFERENCES public.taxonomy_versions(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.concept_summaries
    ADD CONSTRAINT concept_summaries_answer_id_fkey FOREIGN KEY (answer_id) REFERENCES public.answers(id) ON DELETE SET NULL;

ALTER TABLE ONLY public.concept_summaries
    ADD CONSTRAINT concept_summaries_concept_id_fkey FOREIGN KEY (concept_id) REFERENCES public.concepts(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.concepts
    ADD CONSTRAINT concepts_created_by_run_id_fkey FOREIGN KEY (created_by_run_id) REFERENCES public.model_runs(id);

ALTER TABLE ONLY public.concepts
    ADD CONSTRAINT concepts_embedding_model_id_fkey FOREIGN KEY (embedding_model_id) REFERENCES public.model_configs(id);

ALTER TABLE ONLY public.concepts
    ADD CONSTRAINT concepts_parent_id_taxonomy_version_id_fkey FOREIGN KEY (parent_id, taxonomy_version_id) REFERENCES public.concepts(id, taxonomy_version_id);

ALTER TABLE ONLY public.concepts
    ADD CONSTRAINT concepts_taxonomy_version_id_fkey FOREIGN KEY (taxonomy_version_id) REFERENCES public.taxonomy_versions(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.content_units
    ADD CONSTRAINT content_units_course_id_fkey FOREIGN KEY (course_id) REFERENCES public.courses(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.content_units
    ADD CONSTRAINT content_units_embedding_model_id_fkey FOREIGN KEY (embedding_model_id) REFERENCES public.model_configs(id);

ALTER TABLE ONLY public.content_units
    ADD CONSTRAINT content_units_extraction_run_id_fkey FOREIGN KEY (extraction_run_id) REFERENCES public.model_runs(id);

ALTER TABLE ONLY public.content_units
    ADD CONSTRAINT content_units_model_run_id_fkey FOREIGN KEY (model_run_id) REFERENCES public.model_runs(id);

ALTER TABLE ONLY public.content_units
    ADD CONSTRAINT content_units_parent_unit_id_fkey FOREIGN KEY (parent_unit_id) REFERENCES public.content_units(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.content_units
    ADD CONSTRAINT content_units_source_id_fkey FOREIGN KEY (source_id) REFERENCES public.sources(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.course_events
    ADD CONSTRAINT course_events_course_id_fkey FOREIGN KEY (course_id) REFERENCES public.courses(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.course_events
    ADD CONSTRAINT course_events_job_id_fkey FOREIGN KEY (job_id) REFERENCES public.jobs(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.courses
    ADD CONSTRAINT courses_active_taxonomy_version_id_id_fkey FOREIGN KEY (active_taxonomy_version_id, id) REFERENCES public.taxonomy_versions(id, course_id) ON DELETE SET NULL (active_taxonomy_version_id);

ALTER TABLE ONLY public.courses
    ADD CONSTRAINT courses_owner_user_id_fkey FOREIGN KEY (owner_user_id) REFERENCES public.users(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.evaluation_items
    ADD CONSTRAINT evaluation_items_answer_id_fkey FOREIGN KEY (answer_id) REFERENCES public.answers(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.evaluation_items
    ADD CONSTRAINT evaluation_items_session_id_fkey FOREIGN KEY (session_id) REFERENCES public.evaluation_sessions(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.evaluation_reports
    ADD CONSTRAINT evaluation_reports_session_id_fkey FOREIGN KEY (session_id) REFERENCES public.evaluation_sessions(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.evaluation_sessions
    ADD CONSTRAINT evaluation_sessions_course_id_fkey FOREIGN KEY (course_id) REFERENCES public.courses(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.evaluation_sessions
    ADD CONSTRAINT evaluation_sessions_user_id_fkey FOREIGN KEY (user_id) REFERENCES public.users(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.job_attempts
    ADD CONSTRAINT job_attempts_job_id_fkey FOREIGN KEY (job_id) REFERENCES public.jobs(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.jobs
    ADD CONSTRAINT jobs_course_id_fkey FOREIGN KEY (course_id) REFERENCES public.courses(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.jobs
    ADD CONSTRAINT jobs_source_id_fkey FOREIGN KEY (source_id) REFERENCES public.sources(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.jobs
    ADD CONSTRAINT jobs_taxonomy_version_id_fkey FOREIGN KEY (taxonomy_version_id) REFERENCES public.taxonomy_versions(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.learner_events
    ADD CONSTRAINT learner_events_answer_id_fkey FOREIGN KEY (answer_id) REFERENCES public.answers(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.learner_events
    ADD CONSTRAINT learner_events_attempt_id_fkey FOREIGN KEY (attempt_id) REFERENCES public.attempts(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.learner_events
    ADD CONSTRAINT learner_events_concept_id_fkey FOREIGN KEY (concept_id) REFERENCES public.concepts(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.learner_events
    ADD CONSTRAINT learner_events_concept_migration_id_fkey FOREIGN KEY (concept_migration_id) REFERENCES public.concept_migrations(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.learner_events
    ADD CONSTRAINT learner_events_params_version_fkey FOREIGN KEY (params_version) REFERENCES public.learner_params(version);

ALTER TABLE ONLY public.learner_events
    ADD CONSTRAINT learner_events_student_id_fkey FOREIGN KEY (student_id) REFERENCES public.students(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.misconceptions
    ADD CONSTRAINT misconceptions_concept_id_fkey FOREIGN KEY (concept_id) REFERENCES public.concepts(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.misconceptions
    ADD CONSTRAINT misconceptions_created_by_run_id_fkey FOREIGN KEY (created_by_run_id) REFERENCES public.model_runs(id);

ALTER TABLE ONLY public.misconceptions
    ADD CONSTRAINT misconceptions_migrated_from_id_fkey FOREIGN KEY (migrated_from_id) REFERENCES public.misconceptions(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.model_runs
    ADD CONSTRAINT model_runs_job_id_fkey FOREIGN KEY (job_id) REFERENCES public.jobs(id) ON DELETE SET NULL;

ALTER TABLE ONLY public.model_runs
    ADD CONSTRAINT model_runs_model_id_fkey FOREIGN KEY (model_id) REFERENCES public.model_configs(id);

ALTER TABLE ONLY public.model_runs
    ADD CONSTRAINT model_runs_prompt_id_fkey FOREIGN KEY (prompt_id) REFERENCES public.prompts(id);

ALTER TABLE ONLY public.question_concepts
    ADD CONSTRAINT question_concepts_concept_id_fkey FOREIGN KEY (concept_id) REFERENCES public.concepts(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.question_concepts
    ADD CONSTRAINT question_concepts_question_id_fkey FOREIGN KEY (question_id) REFERENCES public.questions(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.question_sources
    ADD CONSTRAINT question_sources_question_id_fkey FOREIGN KEY (question_id) REFERENCES public.questions(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.question_sources
    ADD CONSTRAINT question_sources_unit_id_unit_origin_fkey FOREIGN KEY (unit_id, unit_origin) REFERENCES public.content_units(id, origin) ON DELETE CASCADE;

ALTER TABLE ONLY public.questions
    ADD CONSTRAINT questions_course_id_fkey FOREIGN KEY (course_id) REFERENCES public.courses(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.questions
    ADD CONSTRAINT questions_dedup_threshold_id_fkey FOREIGN KEY (dedup_threshold_id) REFERENCES public.thresholds(id);

ALTER TABLE ONLY public.questions
    ADD CONSTRAINT questions_embedding_model_id_fkey FOREIGN KEY (embedding_model_id) REFERENCES public.model_configs(id);

ALTER TABLE ONLY public.questions
    ADD CONSTRAINT questions_generator_run_id_fkey FOREIGN KEY (generator_run_id) REFERENCES public.model_runs(id);

ALTER TABLE ONLY public.questions
    ADD CONSTRAINT questions_supersedes_id_fkey FOREIGN KEY (supersedes_id) REFERENCES public.questions(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.questions
    ADD CONSTRAINT questions_taxonomy_version_id_fkey FOREIGN KEY (taxonomy_version_id) REFERENCES public.taxonomy_versions(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.questions
    ADD CONSTRAINT questions_verification_id_fkey FOREIGN KEY (verification_id) REFERENCES public.verifications(id);

ALTER TABLE ONLY public.retrieval_results
    ADD CONSTRAINT retrieval_results_retrieval_id_fkey FOREIGN KEY (retrieval_id) REFERENCES public.retrievals(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.retrieval_results
    ADD CONSTRAINT retrieval_results_unit_id_fkey FOREIGN KEY (unit_id) REFERENCES public.content_units(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.retrievals
    ADD CONSTRAINT retrievals_course_id_fkey FOREIGN KEY (course_id) REFERENCES public.courses(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.retrievals
    ADD CONSTRAINT retrievals_embedding_model_id_fkey FOREIGN KEY (embedding_model_id) REFERENCES public.model_configs(id);

ALTER TABLE ONLY public.retrievals
    ADD CONSTRAINT retrievals_reranker_model_id_fkey FOREIGN KEY (reranker_model_id) REFERENCES public.model_configs(id);

ALTER TABLE ONLY public.retrievals
    ADD CONSTRAINT retrievals_sufficiency_run_id_fkey FOREIGN KEY (sufficiency_run_id) REFERENCES public.model_runs(id);

ALTER TABLE ONLY public.retrievals
    ADD CONSTRAINT retrievals_sufficiency_threshold_id_fkey FOREIGN KEY (sufficiency_threshold_id) REFERENCES public.thresholds(id);

ALTER TABLE ONLY public.retrievals
    ADD CONSTRAINT retrievals_taxonomy_version_id_fkey FOREIGN KEY (taxonomy_version_id) REFERENCES public.taxonomy_versions(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.source_artifacts
    ADD CONSTRAINT source_artifacts_source_id_fkey FOREIGN KEY (source_id) REFERENCES public.sources(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.source_artifacts
    ADD CONSTRAINT source_artifacts_unit_id_fkey FOREIGN KEY (unit_id) REFERENCES public.content_units(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.sources
    ADD CONSTRAINT sources_course_id_fkey FOREIGN KEY (course_id) REFERENCES public.courses(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.student_concepts
    ADD CONSTRAINT student_concepts_concept_id_fkey FOREIGN KEY (concept_id) REFERENCES public.concepts(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.student_concepts
    ADD CONSTRAINT student_concepts_last_event_id_fkey FOREIGN KEY (last_event_id) REFERENCES public.learner_events(id) ON DELETE SET NULL;

ALTER TABLE ONLY public.student_concepts
    ADD CONSTRAINT student_concepts_student_id_fkey FOREIGN KEY (student_id) REFERENCES public.students(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.students
    ADD CONSTRAINT students_user_id_fkey FOREIGN KEY (user_id) REFERENCES public.users(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.taxonomy_versions
    ADD CONSTRAINT taxonomy_versions_course_id_fkey FOREIGN KEY (course_id) REFERENCES public.courses(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.taxonomy_versions
    ADD CONSTRAINT taxonomy_versions_parent_version_id_fkey FOREIGN KEY (parent_version_id) REFERENCES public.taxonomy_versions(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.thresholds
    ADD CONSTRAINT thresholds_model_id_fkey FOREIGN KEY (model_id) REFERENCES public.model_configs(id);

ALTER TABLE ONLY public.unit_concepts
    ADD CONSTRAINT unit_concepts_concept_id_taxonomy_version_id_fkey FOREIGN KEY (concept_id, taxonomy_version_id) REFERENCES public.concepts(id, taxonomy_version_id) ON DELETE CASCADE;

ALTER TABLE ONLY public.unit_concepts
    ADD CONSTRAINT unit_concepts_unit_id_taxonomy_version_id_fkey FOREIGN KEY (unit_id, taxonomy_version_id) REFERENCES public.unit_tagging(unit_id, taxonomy_version_id) ON DELETE CASCADE;

ALTER TABLE ONLY public.unit_links
    ADD CONSTRAINT unit_links_embedding_model_id_fkey FOREIGN KEY (embedding_model_id) REFERENCES public.model_configs(id);

ALTER TABLE ONLY public.unit_links
    ADD CONSTRAINT unit_links_threshold_id_fkey FOREIGN KEY (threshold_id) REFERENCES public.thresholds(id);

ALTER TABLE ONLY public.unit_links
    ADD CONSTRAINT unit_links_unit_a_fkey FOREIGN KEY (unit_a) REFERENCES public.content_units(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.unit_links
    ADD CONSTRAINT unit_links_unit_b_fkey FOREIGN KEY (unit_b) REFERENCES public.content_units(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.unit_tagging
    ADD CONSTRAINT unit_tagging_extraction_run_id_fkey FOREIGN KEY (extraction_run_id) REFERENCES public.model_runs(id);

ALTER TABLE ONLY public.unit_tagging
    ADD CONSTRAINT unit_tagging_taxonomy_version_id_fkey FOREIGN KEY (taxonomy_version_id) REFERENCES public.taxonomy_versions(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.unit_tagging
    ADD CONSTRAINT unit_tagging_unit_id_fkey FOREIGN KEY (unit_id) REFERENCES public.content_units(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.users
    ADD CONSTRAINT users_active_course_id_fkey FOREIGN KEY (active_course_id) REFERENCES public.courses(id) ON DELETE SET NULL;

ALTER TABLE ONLY public.verifications
    ADD CONSTRAINT verifications_generator_model_id_generator_family_fkey FOREIGN KEY (generator_model_id, generator_family) REFERENCES public.model_configs(id, family);

ALTER TABLE ONLY public.verifications
    ADD CONSTRAINT verifications_generator_run_id_generator_model_id_fkey FOREIGN KEY (generator_run_id, generator_model_id) REFERENCES public.model_runs(id, model_id);

ALTER TABLE ONLY public.verifications
    ADD CONSTRAINT verifications_verifier_model_id_verifier_family_fkey FOREIGN KEY (verifier_model_id, verifier_family) REFERENCES public.model_configs(id, family);

ALTER TABLE ONLY public.verifications
    ADD CONSTRAINT verifications_verifier_run_id_verifier_model_id_fkey FOREIGN KEY (verifier_run_id, verifier_model_id) REFERENCES public.model_runs(id, model_id);

ALTER TABLE ONLY public.voice_transcriptions
    ADD CONSTRAINT voice_transcriptions_asr_model_id_fkey FOREIGN KEY (asr_model_id) REFERENCES public.model_configs(id);

ALTER TABLE ONLY public.voice_transcriptions
    ADD CONSTRAINT voice_transcriptions_course_id_fkey FOREIGN KEY (course_id) REFERENCES public.courses(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.voice_transcriptions
    ADD CONSTRAINT voice_transcriptions_job_id_fkey FOREIGN KEY (job_id) REFERENCES public.jobs(id) ON DELETE CASCADE;

ALTER TABLE ONLY public.voice_transcriptions
    ADD CONSTRAINT voice_transcriptions_student_id_fkey FOREIGN KEY (student_id) REFERENCES public.students(id) ON DELETE CASCADE;

INSERT INTO public.course_state_transitions VALUES ('created', 'ingesting');
INSERT INTO public.course_state_transitions VALUES ('ingesting', 'building_taxonomy');
INSERT INTO public.course_state_transitions VALUES ('building_taxonomy', 'filling_bank');
INSERT INTO public.course_state_transitions VALUES ('filling_bank', 'ready');
INSERT INTO public.course_state_transitions VALUES ('ready', 'updating');
INSERT INTO public.course_state_transitions VALUES ('updating', 'ready');
INSERT INTO public.course_state_transitions VALUES ('created', 'failed');
INSERT INTO public.course_state_transitions VALUES ('ingesting', 'failed');
INSERT INTO public.course_state_transitions VALUES ('building_taxonomy', 'failed');
INSERT INTO public.course_state_transitions VALUES ('filling_bank', 'failed');
INSERT INTO public.course_state_transitions VALUES ('failed', 'ingesting');
INSERT INTO public.course_state_transitions VALUES ('failed', 'building_taxonomy');
INSERT INTO public.course_state_transitions VALUES ('failed', 'filling_bank');
INSERT INTO public.course_state_transitions VALUES ('created', 'archived');
INSERT INTO public.course_state_transitions VALUES ('ready', 'archived');
INSERT INTO public.course_state_transitions VALUES ('failed', 'archived');
INSERT INTO public.course_state_transitions VALUES ('ready', 'created');
INSERT INTO public.course_state_transitions VALUES ('failed', 'created');
INSERT INTO public.course_state_transitions VALUES ('ingesting', 'created');
INSERT INTO public.course_state_transitions VALUES ('building_taxonomy', 'ready');
