-- Session revocation: refresh tokens carry the user's token_version; bumping it (logout, password change)
-- invalidates every refresh token issued before.
ALTER TABLE users ADD COLUMN token_version int NOT NULL DEFAULT 0;
