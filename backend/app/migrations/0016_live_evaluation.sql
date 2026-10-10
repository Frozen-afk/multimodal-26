-- Live course evaluation (SPEC §12.4): a user selects completed tutor answers of one course, optionally annotates
-- them, and generates system-evaluation reports from them. Nothing here is read by chat, retrieval or the learner.

-- Wall time of the chat turn that produced the answer. NULL = answered before this column or outside chat.
ALTER TABLE answers ADD COLUMN latency_ms int CHECK (latency_ms >= 0);

-- frozen_at: set when the first report starts. From then on no answer is added or removed and reports read
-- evaluation_items.snapshot only. dataset_sha256 = sha256 of the frozen snapshots in item order.
CREATE TABLE evaluation_sessions (
    id              serial PRIMARY KEY,
    course_id       int NOT NULL REFERENCES courses ON DELETE CASCADE,
    user_id         int NOT NULL REFERENCES users ON DELETE CASCADE,
    name            text NOT NULL CHECK (name <> ''),
    created_at      timestamptz NOT NULL DEFAULT now(),
    frozen_at       timestamptz,
    dataset_sha256  text,
    CHECK ((frozen_at IS NULL) = (dataset_sha256 IS NULL))
);
CREATE INDEX idx_evaluation_sessions_course ON evaluation_sessions (course_id, user_id);

-- One selected answer. The annotation columns are a reviewer's gold labels and stay NULL / empty until entered:
-- no code fills them. gold = [{source_id, source, kind: pdf|slide|video, page, bbox, t}] of this course's sources.
CREATE TABLE evaluation_items (
    id                serial PRIMARY KEY,
    session_id        int NOT NULL REFERENCES evaluation_sessions ON DELETE CASCADE,
    answer_id         int NOT NULL REFERENCES answers ON DELETE CASCADE,
    snapshot          jsonb,                 -- question, claims, citations, retrieval, model runs, latency (at freeze)
    expected          text CHECK (expected IN ('answerable', 'off_material')),
    category          text CHECK (category IN ('direct', 'multi_source', 'diagram', 'prerequisite', 'numerical',
                                               'ambiguous', 'off_material')),
    reference_answer  text,
    gold              jsonb NOT NULL DEFAULT '[]',
    human_reviewed    boolean NOT NULL DEFAULT false,
    reviewed_by       text,
    reviewed_at       timestamptz,
    created_at        timestamptz NOT NULL DEFAULT now(),
    UNIQUE (session_id, answer_id),
    CHECK ((expected = 'off_material') = (category = 'off_material')),
    CHECK (NOT human_reviewed OR (reviewed_by IS NOT NULL AND reviewed_by <> '' AND reviewed_at IS NOT NULL))
);

-- One generated report = one new run directory (run_dir, relative to DATA_DIR). Rows and directories are never reused.
CREATE TABLE evaluation_reports (
    id                       serial PRIMARY KEY,
    session_id               int NOT NULL REFERENCES evaluation_sessions ON DELETE CASCADE,
    mode                     text NOT NULL CHECK (mode IN ('diagnostic', 'formal')),
    include_personalization  boolean NOT NULL DEFAULT false,
    status                   text NOT NULL DEFAULT 'running' CHECK (status IN ('running', 'done', 'failed')),
    progress                 real NOT NULL DEFAULT 0 CHECK (progress BETWEEN 0 AND 1),
    error                    text,
    run_dir                  text UNIQUE,
    final                    boolean,
    summary                  jsonb,          -- final label, integrity checks, judge failures, artifacts, personalization
    created_at               timestamptz NOT NULL DEFAULT now(),
    finished_at              timestamptz,
    CHECK ((status = 'done') = (final IS NOT NULL AND summary IS NOT NULL AND run_dir IS NOT NULL))
);
CREATE INDEX idx_evaluation_reports_session ON evaluation_reports (session_id);
