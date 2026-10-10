-- Authentication: users table and link to students (1:1).
CREATE TABLE users (
    id            serial PRIMARY KEY,
    username      text   NOT NULL UNIQUE,
    password_hash text   NOT NULL,
    display_name  text   NOT NULL,
    created_at    timestamptz NOT NULL DEFAULT now()
);
-- Case-insensitive uniqueness: "Alice" and "alice" cannot coexist.
CREATE UNIQUE INDEX idx_users_username_lower ON users (lower(username));

-- Every student belongs to exactly one user. Nullable so existing rows survive the migration.
ALTER TABLE students ADD COLUMN user_id int REFERENCES users(id) ON DELETE CASCADE;
CREATE UNIQUE INDEX idx_students_user ON students (user_id) WHERE user_id IS NOT NULL;
