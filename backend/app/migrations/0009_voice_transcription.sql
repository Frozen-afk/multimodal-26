-- Voice input for tutor chat (SPEC §10.7): a recorded question is transcribed by a durable `transcribe_voice` job and the
-- text is put into the normal chat input. The row is the provenance of that transcript; its state is the state of its
-- job. Nothing here is read by the learner model.
ALTER TABLE jobs DROP CONSTRAINT jobs_kind_check;
ALTER TABLE jobs ADD CONSTRAINT jobs_kind_check
    CHECK (kind IN ('ingest_source', 'crosslink', 'build_taxonomy', 'activate_taxonomy', 'fill_bank', 'transcribe_voice'));

CREATE TABLE voice_transcriptions (
    id                 serial PRIMARY KEY,
    student_id         int NOT NULL REFERENCES students ON DELETE CASCADE,
    course_id          int NOT NULL REFERENCES courses ON DELETE CASCADE,
    job_id             bigint NOT NULL UNIQUE REFERENCES jobs ON DELETE CASCADE,
    audio_path         text,                -- relative to DATA_DIR; NULL once the raw audio is deleted
    mime               text NOT NULL,       -- container found in the bytes, not the client's label
    sha256             text NOT NULL,
    bytes              bigint NOT NULL CHECK (bytes > 0),
    duration_seconds   real NOT NULL CHECK (duration_seconds > 0),   -- measured by the server
    requested_language text NOT NULL CHECK (requested_language IN ('auto', 'en', 'hi')),
    detected_language  text,
    asr_model_id       int REFERENCES model_configs,
    transcript         text,                -- as the model wrote it; the learner may edit it before sending
    created_at         timestamptz NOT NULL DEFAULT now(),
    finished_at        timestamptz,
    audio_deleted_at   timestamptz,
    acknowledged_at    timestamptz,         -- the client put the transcript into the input, or dismissed a failure
    CHECK ((audio_path IS NULL) = (audio_deleted_at IS NOT NULL))
);
CREATE INDEX voice_transcriptions_owner ON voice_transcriptions (student_id, course_id, id DESC);

-- Which transcript a typed-or-spoken user message started from. The message text is what was sent, edits included.
ALTER TABLE chat_messages ADD COLUMN voice_transcription_id int REFERENCES voice_transcriptions ON DELETE SET NULL;
ALTER TABLE chat_messages ADD CONSTRAINT chat_messages_voice_check
    CHECK (voice_transcription_id IS NULL OR role = 'user');
