-- Every course belongs to the user who created it; only that user can see or change it.
-- Courses made before accounts existed go to the first registered user (or to the first user to register later,
-- auth.register_user); NULL means nobody owns the course yet and nobody can reach it through the API.
ALTER TABLE courses ADD COLUMN owner_user_id int REFERENCES users(id) ON DELETE CASCADE;
UPDATE courses SET owner_user_id = (SELECT min(id) FROM users) WHERE owner_user_id IS NULL;
CREATE INDEX idx_courses_owner ON courses (owner_user_id);
