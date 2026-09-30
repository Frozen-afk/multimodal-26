"""psycopg connection pool and migration runner. Raw SQL, no ORM. SPEC §3.1.

migrate(): under pg_advisory_lock, apply migrations/NNNN_*.sql in order, one
transaction each, recording sha256 in schema_migrations; fail if an applied
file changed. schema.sql is a reference snapshot and is never applied.
"""
