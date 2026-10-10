-- A question is committed before it is answered, so a reload while the tutor works still shows it (as pending);
-- `error` is set on the question when no answer could be made. One reply per question.
ALTER TABLE chat_messages ADD COLUMN error text;
ALTER TABLE chat_messages DROP CONSTRAINT chat_messages_turn_check;
ALTER TABLE chat_messages ADD CONSTRAINT chat_messages_turn_check
    CHECK ((response_mode IS NULL AND source_ids = '{}' AND error IS NULL) OR role = 'user');
DROP INDEX chat_messages_question;
CREATE UNIQUE INDEX chat_messages_question ON chat_messages (question_id) WHERE question_id IS NOT NULL;

-- Messages from before 0014: each answer belongs to the question just before it (they were written in one transaction).
-- Their answer snapshot is rebuilt from the stored answer the first time the conversation is read (tutor.conversation).
WITH nearest AS (                                    -- the closest earlier question of the same student and course
    SELECT DISTINCT ON (a.id) a.id AS reply, q.id AS question
    FROM chat_messages a JOIN chat_messages q
         ON q.role = 'user' AND q.student_id = a.student_id AND q.course_id = a.course_id AND q.id < a.id
    WHERE a.role = 'assistant' AND a.question_id IS NULL
          AND NOT EXISTS (SELECT 1 FROM chat_messages x WHERE x.question_id = q.id)
    ORDER BY a.id, q.id DESC
), pairs AS (                                        -- one answer per question: the first one
    SELECT DISTINCT ON (question) reply, question FROM nearest ORDER BY question, reply
)
UPDATE chat_messages m SET question_id = p.question FROM pairs p WHERE m.id = p.reply;

-- Workspace preferences live with the account, not in the browser: the course last worked on and the voice input
-- language. A deleted course clears the choice.
ALTER TABLE users
    ADD COLUMN active_course_id int REFERENCES courses ON DELETE SET NULL,
    ADD COLUMN voice_language   text NOT NULL DEFAULT 'auto' CHECK (voice_language IN ('auto', 'en', 'hi'));
