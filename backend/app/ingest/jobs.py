"""Durable job handlers and pipeline wiring: ingest_source, crosslink,
build_taxonomy, activate_taxonomy, fill_bank. Transactional enqueue of the next
step, fenced writes by lease_token, course state via course_events. SPEC §5.0.
"""
