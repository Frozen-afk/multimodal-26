-- 0001_initial: first migration. Forward-only.
-- Never edit a migration after it has been applied anywhere; add 0002_... instead.
-- db.py applies files in this directory in order, one transaction each, and
-- records name + sha256 in schema_migrations (SPEC §3.1).
-- The graph lives here too: no graph DB (plan.md §1).

CREATE EXTENSION IF NOT EXISTS vector;

-- Provenance rows are written once. UPDATE is refused; DELETE is allowed only
-- so that data removal (course/student deletion) can cascade.
CREATE FUNCTION forbid_update() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION '% is append-only', TG_TABLE_NAME;
END $$;

-- ---------------------------------------------------------------------------
-- Model and prompt registry (SPEC §2.2)
-- ---------------------------------------------------------------------------

-- Every versioned component that produces or scores content. Rows are
-- immutable; a new version is a new row. Family is configured, never parsed
-- from the name.
CREATE TABLE model_configs (
    id          serial PRIMARY KEY,
    kind        text NOT NULL CHECK (kind IN ('llm', 'vlm', 'embedder', 'reranker', 'asr', 'parser')),
    name        text NOT NULL CHECK (name <> ''),     -- served name, e.g. qwen2.5:14b-instruct
    family      text NOT NULL CHECK (family <> ''),   -- e.g. qwen, gemma, llama, bge
    version     text NOT NULL CHECK (version <> ''),  -- weights revision / quant tag / package version
    created_at  timestamptz NOT NULL DEFAULT now(),
    UNIQUE (name, version),
    UNIQUE (id, family)                               -- target of verifications' composite FKs
);
CREATE TRIGGER model_configs_append_only BEFORE UPDATE ON model_configs
    FOR EACH ROW EXECUTE FUNCTION forbid_update();

-- Prompt templates by explicit version. A changed template with an unchanged
-- version fails the startup check (sha256 mismatch).
CREATE TABLE prompts (
    id          serial PRIMARY KEY,
    name        text NOT NULL,
    version     int NOT NULL CHECK (version > 0),
    sha256      text NOT NULL,
    template    text NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT now(),
    UNIQUE (name, version)
);
CREATE TRIGGER prompts_append_only BEFORE UPDATE ON prompts
    FOR EACH ROW EXECUTE FUNCTION forbid_update();

-- Thresholds are calibrated per scoring model (SPEC §2.3). Provisional rows
-- are config defaults, usable only when ALLOW_PROVISIONAL_THRESHOLDS=true.
CREATE TABLE thresholds (
    id              serial PRIMARY KEY,
    name            text NOT NULL CHECK (name IN (
                        'sufficiency', 'crosslink_cosine', 'dedup_stem_cosine',
                        'cluster_distance', 'tag_min_cosine', 'edge_confidence')),
    model_id        int NOT NULL REFERENCES model_configs,   -- model whose scores are thresholded
    value           real NOT NULL,
    method          text NOT NULL CHECK (method IN ('provisional', 'calibrated')),
    objective       text,                  -- e.g. 'max_f1', 'refusal_f1'
    calibration_sha text,                  -- sha256 of the calibration file used
    n_samples       int,
    distribution    jsonb,                 -- observed score quantiles per class
    metrics         jsonb,                 -- objective value at the chosen threshold
    active          boolean NOT NULL DEFAULT true,
    created_at      timestamptz NOT NULL DEFAULT now(),
    CHECK (method = 'provisional' OR (calibration_sha IS NOT NULL AND n_samples > 0 AND distribution IS NOT NULL))
);
CREATE UNIQUE INDEX thresholds_one_active ON thresholds (name, model_id) WHERE active;

-- ---------------------------------------------------------------------------
-- Courses and lifecycle (SPEC §3.2)
-- ---------------------------------------------------------------------------

CREATE TYPE course_state AS ENUM (
    'created', 'ingesting', 'building_taxonomy', 'filling_bank',
    'ready', 'updating', 'failed', 'archived');

CREATE TABLE courses (
    id                          serial PRIMARY KEY,
    name                        text NOT NULL,
    state                       course_state NOT NULL DEFAULT 'created',
    active_taxonomy_version_id  int,          -- FK added below (circular)
    state_changed_at            timestamptz NOT NULL DEFAULT now(),
    created_at                  timestamptz NOT NULL DEFAULT now(),
    -- Serving states need a taxonomy to serve.
    CHECK (state NOT IN ('filling_bank', 'ready', 'updating') OR active_taxonomy_version_id IS NOT NULL)
);

CREATE TABLE course_state_transitions (
    from_state  course_state NOT NULL,
    to_state    course_state NOT NULL,
    PRIMARY KEY (from_state, to_state)
);
INSERT INTO course_state_transitions (from_state, to_state) VALUES
    ('created', 'ingesting'),
    ('ingesting', 'building_taxonomy'),
    ('building_taxonomy', 'filling_bank'),
    ('filling_bank', 'ready'),
    ('ready', 'updating'),
    ('updating', 'ready'),              -- update finished, or failed while old version keeps serving
    ('created', 'failed'),
    ('ingesting', 'failed'),
    ('building_taxonomy', 'failed'),
    ('filling_bank', 'failed'),
    ('failed', 'ingesting'),            -- resume at the failed stage
    ('failed', 'building_taxonomy'),
    ('failed', 'filling_bank'),
    ('created', 'archived'),
    ('ready', 'archived'),
    ('failed', 'archived');

-- The only way to change courses.state: insert an event. The trigger locks the
-- course, rejects stale from_state (lost update) and illegal pairs.
CREATE TABLE course_events (
    id          bigserial PRIMARY KEY,
    course_id   int NOT NULL REFERENCES courses ON DELETE CASCADE,
    from_state  course_state NOT NULL,
    to_state    course_state NOT NULL,
    reason      text NOT NULL,
    job_id      bigint,                    -- FK added after jobs
    created_at  timestamptz NOT NULL DEFAULT now()
);

CREATE FUNCTION apply_course_event() RETURNS trigger LANGUAGE plpgsql AS $$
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
CREATE TRIGGER course_events_apply BEFORE INSERT ON course_events
    FOR EACH ROW EXECUTE FUNCTION apply_course_event();
CREATE TRIGGER course_events_append_only BEFORE UPDATE ON course_events
    FOR EACH ROW EXECUTE FUNCTION forbid_update();

CREATE FUNCTION guard_course_state() RETURNS trigger LANGUAGE plpgsql AS $$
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
CREATE TRIGGER courses_state_guard BEFORE INSERT OR UPDATE OF state ON courses
    FOR EACH ROW EXECUTE FUNCTION guard_course_state();

CREATE TABLE sources (
    id          serial PRIMARY KEY,
    course_id   int NOT NULL REFERENCES courses ON DELETE CASCADE,
    kind        text NOT NULL CHECK (kind IN ('pdf', 'pptx', 'video')),
    filename    text NOT NULL,
    path        text NOT NULL,              -- original upload under data/
    pdf_path    text,                       -- pptx converted to pdf (1 page = 1 slide)
    sha256      text NOT NULL,
    bytes       bigint NOT NULL CHECK (bytes > 0),
    state       text NOT NULL DEFAULT 'queued'
                CHECK (state IN ('queued', 'processing', 'ready', 'failed', 'retired')),
    error       text,
    created_at  timestamptz NOT NULL DEFAULT now(),
    retired_at  timestamptz,                -- units kept for provenance, excluded from retrieval
    UNIQUE (course_id, sha256),
    CHECK ((state = 'retired') = (retired_at IS NOT NULL))
);

-- ---------------------------------------------------------------------------
-- Taxonomy versions (SPEC §6)
-- ---------------------------------------------------------------------------

-- The active version is courses.active_taxonomy_version_id (single pointer).
CREATE TABLE taxonomy_versions (
    id                  serial PRIMARY KEY,
    course_id           int NOT NULL REFERENCES courses ON DELETE CASCADE,
    version             int NOT NULL CHECK (version > 0),
    status              text NOT NULL DEFAULT 'building'
                        CHECK (status IN ('building', 'candidate', 'activated', 'rejected', 'failed')),
    parent_version_id   int REFERENCES taxonomy_versions ON DELETE CASCADE,
    config              jsonb NOT NULL,     -- model ids, prompt versions, threshold ids, source ids covered
    warnings            jsonb NOT NULL DEFAULT '[]',   -- advisory: concept/topic counts out of range, etc.
    created_at          timestamptz NOT NULL DEFAULT now(),
    activated_at        timestamptz,
    UNIQUE (course_id, version),
    UNIQUE (id, course_id),
    CHECK ((status = 'activated') = (activated_at IS NOT NULL))
);

ALTER TABLE courses ADD FOREIGN KEY (active_taxonomy_version_id, id)
    REFERENCES taxonomy_versions (id, course_id) ON DELETE SET NULL (active_taxonomy_version_id);

-- ---------------------------------------------------------------------------
-- Durable jobs (SPEC §5.0)
-- ---------------------------------------------------------------------------

-- Postgres-backed queue. Workers claim with FOR UPDATE SKIP LOCKED, hold a
-- lease, heartbeat, and write results only while their lease_token matches
-- (fencing). Expired leases are reclaimed. Retries back off; exhausted = dead.
CREATE TABLE jobs (
    id                  bigserial PRIMARY KEY,
    kind                text NOT NULL CHECK (kind IN (
                            'ingest_source', 'crosslink', 'build_taxonomy',
                            'activate_taxonomy', 'fill_bank')),
    course_id           int NOT NULL REFERENCES courses ON DELETE CASCADE,
    source_id           int REFERENCES sources ON DELETE CASCADE,
    taxonomy_version_id int REFERENCES taxonomy_versions ON DELETE CASCADE,
    payload             jsonb NOT NULL DEFAULT '{}',
    dedupe_key          text NOT NULL,      -- e.g. 'build_taxonomy:course:7'
    status              text NOT NULL DEFAULT 'queued'
                        CHECK (status IN ('queued', 'running', 'succeeded', 'dead', 'cancelled')),
    priority            int NOT NULL DEFAULT 0,
    attempts            int NOT NULL DEFAULT 0,
    max_attempts        int NOT NULL DEFAULT 5 CHECK (max_attempts > 0),
    run_after           timestamptz NOT NULL DEFAULT now(),
    lease_token         uuid,
    lease_owner         text,
    lease_expires_at    timestamptz,
    heartbeat_at        timestamptz,
    progress            real NOT NULL DEFAULT 0 CHECK (progress BETWEEN 0 AND 1),
    checkpoint          jsonb,              -- resume point, e.g. {"next_page": 41}
    last_error          text,
    created_at          timestamptz NOT NULL DEFAULT now(),
    started_at          timestamptz,
    finished_at         timestamptz,
    CHECK ((status = 'running') = (lease_token IS NOT NULL AND lease_expires_at IS NOT NULL)),
    CHECK (attempts <= max_attempts),
    CHECK (kind <> 'ingest_source' OR source_id IS NOT NULL),
    CHECK (kind NOT IN ('activate_taxonomy', 'fill_bank') OR taxonomy_version_id IS NOT NULL)
);
CREATE UNIQUE INDEX jobs_dedupe_active ON jobs (dedupe_key) WHERE status IN ('queued', 'running');
CREATE INDEX jobs_claimable ON jobs (priority DESC, run_after) WHERE status = 'queued';
CREATE INDEX jobs_leases ON jobs (lease_expires_at) WHERE status = 'running';

CREATE TABLE job_attempts (
    job_id      bigint NOT NULL REFERENCES jobs ON DELETE CASCADE,
    attempt     int NOT NULL,
    lease_token uuid NOT NULL,
    worker      text NOT NULL,
    started_at  timestamptz NOT NULL,
    ended_at    timestamptz,
    outcome     text CHECK (outcome IN ('succeeded', 'failed', 'lease_expired', 'cancelled')),
    error       text,
    PRIMARY KEY (job_id, attempt)
);

ALTER TABLE course_events ADD FOREIGN KEY (job_id) REFERENCES jobs ON DELETE CASCADE;

-- One row per model call (or per batch for embed/rerank/parse/asr).
CREATE TABLE model_runs (
    id              bigserial PRIMARY KEY,
    model_id        int NOT NULL REFERENCES model_configs,
    role            text NOT NULL CHECK (role IN (
                        'gen', 'verify', 'vlm', 'judge', 'embed', 'rerank', 'asr', 'parse')),
    prompt_id       int REFERENCES prompts,
    params          jsonb NOT NULL DEFAULT '{}',    -- temperature, seed, schema name, flags
    input_sha256    text NOT NULL,                  -- also the reuse/cache key with model + prompt
    output          jsonb,                          -- validated structured output
    status          text NOT NULL CHECK (status IN ('ok', 'invalid_output', 'error')),
    error           text,
    tokens_in       int,
    tokens_out      int,
    latency_ms      int,
    job_id          bigint REFERENCES jobs ON DELETE SET NULL,
    created_at      timestamptz NOT NULL DEFAULT now(),
    UNIQUE (id, model_id),                          -- target of verifications' composite FKs
    CHECK ((role IN ('gen', 'verify', 'vlm', 'judge')) = (prompt_id IS NOT NULL))
);
CREATE INDEX model_runs_reuse ON model_runs (model_id, prompt_id, input_sha256) WHERE status = 'ok';
-- job_id may be nulled by ON DELETE SET NULL; every other column is frozen.
CREATE FUNCTION forbid_model_run_update() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF (to_jsonb(NEW) - 'job_id') IS DISTINCT FROM (to_jsonb(OLD) - 'job_id') THEN
        RAISE EXCEPTION 'model_runs is append-only';
    END IF;
    RETURN NEW;
END $$;
CREATE TRIGGER model_runs_append_only BEFORE UPDATE ON model_runs
    FOR EACH ROW EXECUTE FUNCTION forbid_model_run_update();

-- ---------------------------------------------------------------------------
-- Content (SPEC §3.3)
-- ---------------------------------------------------------------------------

-- origin:
--   source    text taken from a location in a file (parser/ASR). Located, citable.
--   derived   model interpretation of a located region (VLM figure/keyframe
--             description). Located, citable, labelled as AI description.
--   generated model-written text with no location (notes, summaries).
--             Never retrieved as evidence, never cited (claim_citations and
--             question_sources can only reference source/derived by FK).
CREATE TABLE content_units (
    id                  serial PRIMARY KEY,
    course_id           int NOT NULL REFERENCES courses ON DELETE CASCADE,
    origin              text NOT NULL CHECK (origin IN ('source', 'derived', 'generated')),
    modality            text NOT NULL CHECK (modality IN ('text', 'table', 'figure', 'transcript', 'note')),
    source_id           int REFERENCES sources ON DELETE CASCADE,
    text                text NOT NULL,      -- figure: VLM description; transcript: segment text
    content_sha256      text NOT NULL,
    page                int CHECK (page >= 1),  -- pdf page or slide number (1-based)
    bbox                real[],             -- x0,y0,x1,y1 in PDF points, page coordinates
    t_start             real CHECK (t_start >= 0),
    t_end               real,
    order_idx           int,                -- position in source; drives syllabus order
    ingest_key          text,               -- deterministic per source, e.g. 'p12:b3'; makes ingest retries idempotent
    parent_unit_id      int REFERENCES content_units ON DELETE CASCADE,  -- unit this one was made from, if any
    extraction_run_id   bigint REFERENCES model_runs,  -- parser/ASR run that located the text
    model_run_id        bigint REFERENCES model_runs,  -- VLM/LLM run that wrote the text
    embedding           vector(1024),       -- dimension tied to EMBED model; a new embedder = new migration
    embedding_model_id  int REFERENCES model_configs,
    tsv                 tsvector GENERATED ALWAYS AS (to_tsvector('simple', text)) STORED,
    created_at          timestamptz NOT NULL DEFAULT now(),
    retired_at          timestamptz,        -- kept for provenance; excluded from retrieval
    UNIQUE (id, origin),                    -- target of origin-restricted composite FKs
    UNIQUE (source_id, ingest_key),         -- retried ingest attempts upsert instead of duplicating
    CHECK (bbox IS NULL OR array_length(bbox, 1) = 4),
    CHECK ((embedding IS NULL) = (embedding_model_id IS NULL)),
    -- Location: source and derived units point at exactly one kind of place.
    CHECK (origin = 'generated' OR (
        source_id IS NOT NULL AND order_idx IS NOT NULL AND (
            (page IS NOT NULL AND bbox IS NOT NULL AND t_start IS NULL AND t_end IS NULL) OR
            (t_start IS NOT NULL AND t_end > t_start AND page IS NULL AND bbox IS NULL))
        AND ingest_key IS NOT NULL)),
    CHECK (origin <> 'generated' OR (page IS NULL AND bbox IS NULL AND t_start IS NULL AND t_end IS NULL)),
    -- Provenance per origin.
    CHECK (origin <> 'source' OR (extraction_run_id IS NOT NULL AND model_run_id IS NULL
                                  AND modality IN ('text', 'table', 'transcript'))),
    CHECK (origin <> 'derived' OR (model_run_id IS NOT NULL AND modality IN ('figure', 'text'))),
    CHECK (origin <> 'generated' OR (model_run_id IS NOT NULL AND modality = 'note'))
);
CREATE INDEX content_units_tsv ON content_units USING gin (tsv);
CREATE INDEX content_units_emb ON content_units USING hnsw (embedding vector_cosine_ops);
CREATE INDEX content_units_source ON content_units (source_id, order_idx);

-- Cross-modal "same idea" links (video keyframe <-> slide page).
CREATE TABLE unit_links (
    unit_a              int NOT NULL REFERENCES content_units ON DELETE CASCADE,
    unit_b              int NOT NULL REFERENCES content_units ON DELETE CASCADE,
    score               real NOT NULL,
    embedding_model_id  int NOT NULL REFERENCES model_configs,
    threshold_id        int NOT NULL REFERENCES thresholds,
    PRIMARY KEY (unit_a, unit_b),
    CHECK (unit_a <> unit_b)
);

-- ---------------------------------------------------------------------------
-- Concepts, migrations, prerequisites, tags (SPEC §6)
-- ---------------------------------------------------------------------------

-- Topics and concepts in one table. PART_OF = parent_id. Ids are per version.
CREATE TABLE concepts (
    id                  serial PRIMARY KEY,
    taxonomy_version_id int NOT NULL REFERENCES taxonomy_versions ON DELETE CASCADE,
    kind                text NOT NULL CHECK (kind IN ('topic', 'concept')),
    name                text NOT NULL,
    definition          text NOT NULL DEFAULT '',
    aliases             text[] NOT NULL DEFAULT '{}',  -- cluster member names
    parent_id           int,
    syllabus_order      int NOT NULL,
    embedding           vector(1024),
    embedding_model_id  int REFERENCES model_configs,
    created_by_run_id   bigint REFERENCES model_runs,   -- canonicalization / topic run
    UNIQUE (taxonomy_version_id, name),
    UNIQUE (id, taxonomy_version_id),
    FOREIGN KEY (parent_id, taxonomy_version_id) REFERENCES concepts (id, taxonomy_version_id),
    CHECK (kind = 'concept' OR parent_id IS NULL),
    CHECK ((embedding IS NULL) = (embedding_model_id IS NULL))
);

-- How concepts of one version map to the next. Drives learner-state and
-- question migration on activation (SPEC §6.3).
-- weight = share of the old concept's evidence carried to to_concept_id;
-- for one from_concept_id the weights sum to 1 (checked in taxonomy.py).
CREATE TABLE concept_migrations (
    id              serial PRIMARY KEY,
    from_version_id int NOT NULL,
    to_version_id   int NOT NULL,
    from_concept_id int,
    to_concept_id   int,
    kind            text NOT NULL CHECK (kind IN ('same', 'renamed', 'merged', 'split', 'dropped', 'new')),
    weight          real NOT NULL DEFAULT 1 CHECK (weight > 0 AND weight <= 1),
    evidence        jsonb NOT NULL,         -- {tag_jaccard, cosine, reviewer?}
    FOREIGN KEY (from_concept_id, from_version_id) REFERENCES concepts (id, taxonomy_version_id) ON DELETE CASCADE,
    FOREIGN KEY (to_concept_id, to_version_id) REFERENCES concepts (id, taxonomy_version_id) ON DELETE CASCADE,
    FOREIGN KEY (from_version_id) REFERENCES taxonomy_versions ON DELETE CASCADE,
    FOREIGN KEY (to_version_id) REFERENCES taxonomy_versions ON DELETE CASCADE,
    CHECK (from_version_id <> to_version_id),
    CHECK (CASE kind WHEN 'dropped' THEN from_concept_id IS NOT NULL AND to_concept_id IS NULL
                     WHEN 'new'     THEN from_concept_id IS NULL AND to_concept_id IS NOT NULL
                     ELSE from_concept_id IS NOT NULL AND to_concept_id IS NOT NULL END),
    UNIQUE NULLS NOT DISTINCT (from_version_id, to_version_id, from_concept_id, to_concept_id)
);

-- Generator/verifier pairs. level is computed by the DB from the two runs'
-- models and families, so it cannot be misreported:
--   NULL no generator run (e.g. structurally proposed prerequisite edge)
--   1 self          same model, separate run
--   2 cross_model   different model, same family
--   3 cross_family  different family
-- "Unverified" (level 0) = no verifications row.
CREATE TABLE verifications (
    id                  serial PRIMARY KEY,
    target_kind         text NOT NULL CHECK (target_kind IN ('question', 'answer_claims', 'prereq_edges')),
    generator_run_id    bigint,
    generator_model_id  int,
    generator_family    text,
    verifier_run_id     bigint NOT NULL,
    verifier_model_id   int NOT NULL,
    verifier_family     text NOT NULL,
    level               smallint GENERATED ALWAYS AS (
                            CASE WHEN generator_run_id IS NULL THEN NULL
                                 WHEN generator_family <> verifier_family THEN 3
                                 WHEN generator_model_id <> verifier_model_id THEN 2
                                 ELSE 1 END) STORED,
    passed              boolean NOT NULL,
    details             jsonb NOT NULL DEFAULT '{}',
    created_at          timestamptz NOT NULL DEFAULT now(),
    FOREIGN KEY (generator_run_id, generator_model_id) REFERENCES model_runs (id, model_id),
    FOREIGN KEY (generator_model_id, generator_family) REFERENCES model_configs (id, family),
    FOREIGN KEY (verifier_run_id, verifier_model_id) REFERENCES model_runs (id, model_id),
    FOREIGN KEY (verifier_model_id, verifier_family) REFERENCES model_configs (id, family),
    CHECK (generator_run_id IS DISTINCT FROM verifier_run_id),
    CHECK (num_nulls(generator_run_id, generator_model_id, generator_family) IN (0, 3))
);
CREATE TRIGGER verifications_append_only BEFORE UPDATE ON verifications
    FOR EACH ROW EXECUTE FUNCTION forbid_update();

-- PREREQUISITE_OF candidates and verdicts. Only status='accepted' is the graph
-- (view prerequisites). Accepted edges stay acyclic (trigger below).
CREATE TABLE concept_edges (
    taxonomy_version_id int NOT NULL,
    src                 int NOT NULL,       -- prerequisite
    dst                 int NOT NULL,       -- depends on src
    status              text NOT NULL DEFAULT 'candidate'
                        CHECK (status IN ('candidate', 'accepted', 'rejected', 'rejected_cycle')),
    candidate_sources   text[] NOT NULL
                        CHECK (cardinality(candidate_sources) > 0
                               AND candidate_sources <@ ARRAY['semantic', 'structural', 'llm']),
    confidence          real CHECK (confidence BETWEEN 0 AND 1),
    verification_id     int REFERENCES verifications,
    threshold_id        int REFERENCES thresholds,
    reason              text,
    PRIMARY KEY (src, dst),
    FOREIGN KEY (src, taxonomy_version_id) REFERENCES concepts (id, taxonomy_version_id) ON DELETE CASCADE,
    FOREIGN KEY (dst, taxonomy_version_id) REFERENCES concepts (id, taxonomy_version_id) ON DELETE CASCADE,
    CHECK (src <> dst),
    CHECK (status IN ('candidate') OR verification_id IS NOT NULL),
    CHECK (status <> 'accepted' OR (confidence IS NOT NULL AND threshold_id IS NOT NULL))
);

-- Units the verifier cited as evidence for an edge.
CREATE TABLE concept_edge_evidence (
    src         int NOT NULL,
    dst         int NOT NULL,
    unit_id     int NOT NULL REFERENCES content_units ON DELETE CASCADE,
    PRIMARY KEY (src, dst, unit_id),
    FOREIGN KEY (src, dst) REFERENCES concept_edges ON DELETE CASCADE
);

CREATE VIEW prerequisites AS
    SELECT taxonomy_version_id, src, dst, confidence FROM concept_edges WHERE status = 'accepted';

CREATE FUNCTION forbid_prereq_cycle() RETURNS trigger LANGUAGE plpgsql AS $$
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
CREATE TRIGGER concept_edges_acyclic BEFORE INSERT OR UPDATE OF status ON concept_edges
    FOR EACH ROW EXECUTE FUNCTION forbid_prereq_cycle();

-- Tagging outcome per unit and version. No row = not processed yet.
-- 'untagged' is a valid final outcome (title pages, admin slides).
CREATE TABLE unit_tagging (
    unit_id             int NOT NULL REFERENCES content_units ON DELETE CASCADE,
    taxonomy_version_id int NOT NULL REFERENCES taxonomy_versions ON DELETE CASCADE,
    status              text NOT NULL CHECK (status IN ('tagged', 'untagged', 'needs_review')),
    reason              text,
    extraction_run_id   bigint REFERENCES model_runs,
    PRIMARY KEY (unit_id, taxonomy_version_id)
);

-- TAGGED: unit -> concept, with role instead of extra edge types.
-- Only status='accepted' tags feed learner updates, question generation and
-- concept-scoped retrieval.
CREATE TABLE unit_concepts (
    unit_id             int NOT NULL,
    concept_id          int NOT NULL,
    taxonomy_version_id int NOT NULL,
    weight              real NOT NULL CHECK (weight > 0 AND weight <= 1),
    role                text NOT NULL CHECK (role IN ('definition', 'example', 'derivation', 'figure', 'mention')),
    match_cosine        real NOT NULL,      -- candidate -> canonical concept similarity
    status              text NOT NULL CHECK (status IN ('accepted', 'needs_review', 'rejected')),
    PRIMARY KEY (unit_id, concept_id),
    FOREIGN KEY (unit_id, taxonomy_version_id) REFERENCES unit_tagging ON DELETE CASCADE,
    FOREIGN KEY (concept_id, taxonomy_version_id) REFERENCES concepts (id, taxonomy_version_id) ON DELETE CASCADE
);
CREATE INDEX unit_concepts_concept ON unit_concepts (concept_id) WHERE status = 'accepted';

CREATE TABLE misconceptions (
    id                  serial PRIMARY KEY,
    concept_id          int NOT NULL REFERENCES concepts ON DELETE CASCADE,
    description         text NOT NULL,
    created_by_run_id   bigint REFERENCES model_runs,
    migrated_from_id    int REFERENCES misconceptions ON DELETE CASCADE
);

-- ---------------------------------------------------------------------------
-- Question bank (SPEC §10.1)
-- ---------------------------------------------------------------------------

-- Content fields are fixed once verified; an edit is a new row (supersedes_id).
-- b/b_var/b_n are calibration state and do change.
CREATE TABLE questions (
    id                  serial PRIMARY KEY,
    course_id           int NOT NULL REFERENCES courses ON DELETE CASCADE,
    taxonomy_version_id int NOT NULL REFERENCES taxonomy_versions ON DELETE CASCADE,  -- version it was generated in
    type                text NOT NULL CHECK (type IN ('mcq', 'short', 'numeric')),
    stem                text NOT NULL,      -- numeric: template with {param} slots
    options             jsonb,              -- mcq: [{text, correct, misconception_id}]
    rubric              jsonb,              -- short: [{point, unit_id}]
    numeric_spec        jsonb,              -- numeric: {params:{name:[lo,hi,step]}, solver, tolerance}
    explanation         text NOT NULL,
    difficulty_label    text NOT NULL CHECK (difficulty_label IN ('easy', 'medium', 'hard')),
    b                   real NOT NULL,      -- calibrated difficulty, init from label
    b_var               real NOT NULL CHECK (b_var > 0),
    b_n                 int NOT NULL DEFAULT 0,
    signature           text NOT NULL,      -- sha1(concept names, source unit ids, normalized answer)
    stem_embedding      vector(1024),
    embedding_model_id  int REFERENCES model_configs,
    generator_run_id    bigint NOT NULL REFERENCES model_runs,
    verification_id     int REFERENCES verifications,
    status              text NOT NULL DEFAULT 'pending'
                        CHECK (status IN ('pending', 'verified', 'rejected', 'retired')),
    supersedes_id       int REFERENCES questions ON DELETE CASCADE,
    created_at          timestamptz NOT NULL DEFAULT now(),
    CHECK (status NOT IN ('verified', 'rejected') OR verification_id IS NOT NULL),
    CHECK ((stem_embedding IS NULL) = (embedding_model_id IS NULL))
);
CREATE UNIQUE INDEX questions_signature ON questions (course_id, signature)
    WHERE status IN ('pending', 'verified');

-- TESTED_BY. A question carried into a new taxonomy version gets rows for
-- that version's concepts (SPEC §6.3).
CREATE TABLE question_concepts (
    question_id int NOT NULL REFERENCES questions ON DELETE CASCADE,
    concept_id  int NOT NULL REFERENCES concepts ON DELETE CASCADE,
    weight      real NOT NULL CHECK (weight > 0 AND weight <= 1),
    PRIMARY KEY (question_id, concept_id)
);

-- Evidence a question is built from. Generated units are excluded by FK.
CREATE TABLE question_sources (
    question_id int NOT NULL REFERENCES questions ON DELETE CASCADE,
    unit_id     int NOT NULL,
    unit_origin text NOT NULL CHECK (unit_origin IN ('source', 'derived')),
    PRIMARY KEY (question_id, unit_id),
    FOREIGN KEY (unit_id, unit_origin) REFERENCES content_units (id, origin) ON DELETE CASCADE
);

-- ---------------------------------------------------------------------------
-- Students and learner state (SPEC §9)
-- ---------------------------------------------------------------------------

CREATE TABLE students (
    id          serial PRIMARY KEY,
    name        text NOT NULL,
    goals       text NOT NULL DEFAULT '',
    exam_date   date,
    language    text NOT NULL DEFAULT 'en' CHECK (language IN ('en', 'hi')),
    created_at  timestamptz NOT NULL DEFAULT now()
);

-- Learner-model parameter sets by version (constants of SPEC §9).
CREATE TABLE learner_params (
    version     int PRIMARY KEY,
    params      jsonb NOT NULL,
    sha256      text NOT NULL,
    created_at  timestamptz NOT NULL DEFAULT now()
);
CREATE TRIGGER learner_params_append_only BEFORE UPDATE ON learner_params
    FOR EACH ROW EXECUTE FUNCTION forbid_update();

-- Current learner state: a projection of learner_events. Never a RAG document.
CREATE TABLE student_concepts (
    student_id      int NOT NULL REFERENCES students ON DELETE CASCADE,
    concept_id      int NOT NULL REFERENCES concepts ON DELETE CASCADE,
    theta           real NOT NULL,
    theta_var       real NOT NULL CHECK (theta_var > 0),  -- uncertainty; confidence = 1 - var/var0
    n_obs           int NOT NULL DEFAULT 0,
    exposure        int NOT NULL DEFAULT 0,               -- passive signals only
    half_life_days  real NOT NULL CHECK (half_life_days > 0),
    last_practiced  timestamptz,
    self_rating     int CHECK (self_rating BETWEEN 1 AND 5),
    last_event_id   bigint,                               -- FK added after learner_events
    PRIMARY KEY (student_id, concept_id)
);

CREATE TABLE assessments (
    id                  serial PRIMARY KEY,
    student_id          int NOT NULL REFERENCES students ON DELETE CASCADE,
    course_id           int NOT NULL REFERENCES courses ON DELETE CASCADE,
    taxonomy_version_id int NOT NULL REFERENCES taxonomy_versions ON DELETE CASCADE,
    kind                text NOT NULL CHECK (kind IN ('quiz', 'exam', 'diagnostic', 'microcheck')),
    scope               jsonb NOT NULL,     -- {concept_ids?, topic_ids?, source_ids?}
    selection_params    jsonb NOT NULL,     -- policy name + constants used
    created_at          timestamptz NOT NULL DEFAULT now(),
    finished_at         timestamptz
);

CREATE TABLE attempts (
    id                  serial PRIMARY KEY,
    assessment_id       int NOT NULL REFERENCES assessments ON DELETE CASCADE,
    student_id          int NOT NULL REFERENCES students ON DELETE CASCADE,
    question_id         int NOT NULL REFERENCES questions ON DELETE CASCADE,
    params              jsonb,              -- numeric variant values
    rendered_stem       text NOT NULL,
    predicted_p         real,               -- p(correct) at selection time, for calibration eval
    response            jsonb,
    score               real CHECK (score BETWEEN 0 AND 1),  -- null until answered
    misconception_id    int REFERENCES misconceptions ON DELETE CASCADE,
    grading_run_id      bigint REFERENCES model_runs,        -- short answers only
    feedback            jsonb,              -- {text, citation_unit_ids}
    created_at          timestamptz NOT NULL DEFAULT now(),
    answered_at         timestamptz,
    CHECK ((score IS NULL) = (answered_at IS NULL))
);

-- ---------------------------------------------------------------------------
-- Retrieval, answers, grounding (SPEC §7, §8)
-- ---------------------------------------------------------------------------

CREATE TABLE retrievals (
    id                      bigserial PRIMARY KEY,
    course_id               int NOT NULL REFERENCES courses ON DELETE CASCADE,
    taxonomy_version_id     int REFERENCES taxonomy_versions ON DELETE CASCADE,
    query                   text NOT NULL,
    scope                   jsonb NOT NULL,
    mode                    text NOT NULL CHECK (mode IN ('vector', 'hybrid', 'rerank', 'full')),
    embedding_model_id      int NOT NULL REFERENCES model_configs,
    reranker_model_id       int REFERENCES model_configs,
    sufficiency_threshold_id int REFERENCES thresholds,
    top_rerank_score        real,
    sufficiency_run_id      bigint REFERENCES model_runs,
    sufficient              boolean NOT NULL,
    created_at              timestamptz NOT NULL DEFAULT now(),
    CHECK ((mode IN ('rerank', 'full')) = (reranker_model_id IS NOT NULL))
);

-- Every candidate considered, including those cut before the final top-k.
CREATE TABLE retrieval_results (
    retrieval_id    bigint NOT NULL REFERENCES retrievals ON DELETE CASCADE,
    unit_id         int NOT NULL REFERENCES content_units ON DELETE CASCADE,
    via             text NOT NULL CHECK (via IN ('direct', 'graph')),
    graph_path      int[],                  -- concept ids from seed concept to this unit's concept
    fts_rank        int,
    vec_rank        int,
    rrf             real,
    rerank_score    real,
    final_rank      int,                    -- NULL = not in the final top-k
    PRIMARY KEY (retrieval_id, unit_id),
    CHECK ((via = 'graph') = (graph_path IS NOT NULL))
);
CREATE TRIGGER retrieval_results_append_only BEFORE UPDATE ON retrieval_results
    FOR EACH ROW EXECUTE FUNCTION forbid_update();

CREATE TABLE answers (
    id                          serial PRIMARY KEY,
    retrieval_id                bigint NOT NULL REFERENCES retrievals ON DELETE CASCADE,
    generator_run_id            bigint REFERENCES model_runs,   -- NULL when refused before generation
    verification_id             int REFERENCES verifications,
    outside_knowledge_enabled   boolean NOT NULL,
    refused                     boolean NOT NULL,
    refusal_reason              text CHECK (refusal_reason IN ('insufficient_evidence', 'no_supported_claims')),
    translation_run_id          bigint REFERENCES model_runs,
    created_at                  timestamptz NOT NULL DEFAULT now(),
    CHECK (refused = (refusal_reason IS NOT NULL)),
    CHECK (generator_run_id IS NULL OR refusal_reason IS DISTINCT FROM 'insufficient_evidence')
);

-- All claims the generator wrote, including dropped ones.
CREATE TABLE answer_claims (
    answer_id       int NOT NULL REFERENCES answers ON DELETE CASCADE,
    idx             int NOT NULL,
    text            text NOT NULL,
    proposed_kind   text NOT NULL CHECK (proposed_kind IN ('source', 'outside')),
    verdict         text CHECK (verdict IN ('supported', 'partial', 'unsupported', 'contradicted')),
    disposition     text NOT NULL CHECK (disposition IN ('source', 'outside', 'dropped')),
    PRIMARY KEY (answer_id, idx),
    CHECK (disposition <> 'source' OR verdict = 'supported')
);
CREATE TRIGGER answer_claims_append_only BEFORE UPDATE ON answer_claims
    FOR EACH ROW EXECUTE FUNCTION forbid_update();

-- Citations of a claim: only source/derived units (FK), supported = the
-- verifier named this unit as support.
CREATE TABLE claim_citations (
    answer_id   int NOT NULL,
    claim_idx   int NOT NULL,
    unit_id     int NOT NULL,
    unit_origin text NOT NULL CHECK (unit_origin IN ('source', 'derived')),
    supported   boolean NOT NULL,
    PRIMARY KEY (answer_id, claim_idx, unit_id),
    FOREIGN KEY (answer_id, claim_idx) REFERENCES answer_claims ON DELETE CASCADE,
    FOREIGN KEY (unit_id, unit_origin) REFERENCES content_units (id, origin) ON DELETE CASCADE
);
CREATE TRIGGER claim_citations_append_only BEFORE UPDATE ON claim_citations
    FOR EACH ROW EXECUTE FUNCTION forbid_update();

CREATE TABLE chat_messages (
    id          serial PRIMARY KEY,
    student_id  int NOT NULL REFERENCES students ON DELETE CASCADE,
    course_id   int NOT NULL REFERENCES courses ON DELETE CASCADE,
    role        text NOT NULL CHECK (role IN ('user', 'assistant')),
    text        text,                       -- user message
    answer_id   int REFERENCES answers ON DELETE CASCADE,  -- assistant message
    created_at  timestamptz NOT NULL DEFAULT now(),
    CHECK ((role = 'user') = (text IS NOT NULL AND answer_id IS NULL)),
    CHECK ((role = 'assistant') = (answer_id IS NOT NULL AND text IS NULL))
);

-- ---------------------------------------------------------------------------
-- Learner events: append-only log of every learner-state change (SPEC §9)
-- ---------------------------------------------------------------------------

CREATE TABLE learner_events (
    id                      bigserial PRIMARY KEY,
    student_id              int NOT NULL REFERENCES students ON DELETE CASCADE,
    concept_id              int NOT NULL REFERENCES concepts ON DELETE CASCADE,
    kind                    text NOT NULL CHECK (kind IN (
                                'observation', 'passive', 'prior', 'self_rating', 'migration')),
    attempt_id              int REFERENCES attempts ON DELETE CASCADE,
    answer_id               int REFERENCES answers ON DELETE CASCADE,
    concept_migration_id    int REFERENCES concept_migrations ON DELETE CASCADE,
    evidence_weight         real CHECK (evidence_weight BETWEEN 0 AND 1),
    before                  jsonb,          -- {theta, theta_var, half_life_days, n_obs, exposure}; NULL on create
    after                   jsonb NOT NULL,
    params_version          int NOT NULL REFERENCES learner_params,
    created_at              timestamptz NOT NULL DEFAULT now(),
    CHECK (kind <> 'observation' OR (attempt_id IS NOT NULL AND evidence_weight IS NOT NULL)),
    CHECK (kind <> 'passive' OR answer_id IS NOT NULL),
    CHECK (kind <> 'migration' OR concept_migration_id IS NOT NULL)
);
CREATE INDEX learner_events_student ON learner_events (student_id, concept_id, id);
CREATE TRIGGER learner_events_append_only BEFORE UPDATE ON learner_events
    FOR EACH ROW EXECUTE FUNCTION forbid_update();

ALTER TABLE student_concepts ADD FOREIGN KEY (last_event_id) REFERENCES learner_events ON DELETE SET NULL;
