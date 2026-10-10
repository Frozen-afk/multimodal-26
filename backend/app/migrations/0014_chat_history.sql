-- The tutor conversation is kept on the server, so leaving the chat page, reloading or signing in elsewhere shows it again.
-- A user message records how it was asked (response mode, and the sources it was limited to; empty = all of the course).
-- The assistant message points at its question and holds the answer as it was sent to the client, so the conversation
-- is shown again exactly as it was answered (lesson, translation and micro-check included).
-- Clearing a conversation sets cleared_at: the rows stay, because answer ownership (visuals) is checked through them.
ALTER TABLE chat_messages
    ADD COLUMN response_mode text CHECK (response_mode IN ('brief', 'deep')),
    ADD COLUMN source_ids    int[] NOT NULL DEFAULT '{}',
    ADD COLUMN question_id   int REFERENCES chat_messages ON DELETE CASCADE,
    ADD COLUMN answer        jsonb,
    ADD COLUMN cleared_at    timestamptz;
ALTER TABLE chat_messages ADD CONSTRAINT chat_messages_turn_check
    CHECK ((response_mode IS NULL AND source_ids = '{}') OR role = 'user');
ALTER TABLE chat_messages ADD CONSTRAINT chat_messages_answer_check
    CHECK ((question_id IS NULL AND answer IS NULL) OR role = 'assistant');
CREATE INDEX chat_messages_conversation ON chat_messages (student_id, course_id, id) WHERE cleared_at IS NULL;
CREATE INDEX chat_messages_question ON chat_messages (question_id) WHERE question_id IS NOT NULL;
