-- Slice 4: media artifacts (figure crops, slide renders, keyframes, converted PDF) and a guard on cross-modal links.

-- One row per file written under data/ for a source. (source_id, kind, ingest_key) is deterministic, so a retried
-- ingest replaces its files and rows instead of adding copies. A unit's image is its artifact.
CREATE TABLE source_artifacts (
    id          serial PRIMARY KEY,
    source_id   int NOT NULL REFERENCES sources ON DELETE CASCADE,
    kind        text NOT NULL CHECK (kind IN ('converted_pdf', 'figure', 'slide', 'keyframe')),
    ingest_key  text NOT NULL,
    path        text NOT NULL UNIQUE,           -- relative to DATA_DIR
    sha256      text NOT NULL,
    bytes       bigint NOT NULL CHECK (bytes > 0),
    unit_id     int REFERENCES content_units ON DELETE CASCADE,
    created_at  timestamptz NOT NULL DEFAULT now(),
    UNIQUE (source_id, kind, ingest_key),
    CHECK ((kind = 'converted_pdf') = (unit_id IS NULL))
);
CREATE INDEX source_artifacts_unit ON source_artifacts (unit_id);

CREATE INDEX unit_links_b ON unit_links (unit_b);

-- A link joins a derived video keyframe (unit_a: has a time range) to a located page/slide unit (unit_b) of the
-- SAME course. The database refuses anything else, so a crosslink bug cannot leak across courses.
CREATE FUNCTION guard_unit_link() RETURNS trigger LANGUAGE plpgsql AS $$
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
CREATE TRIGGER unit_links_guard BEFORE INSERT OR UPDATE ON unit_links
    FOR EACH ROW EXECUTE FUNCTION guard_unit_link();
