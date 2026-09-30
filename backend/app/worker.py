"""Job worker process (`python -m app.worker`): claim with FOR UPDATE SKIP LOCKED,
heartbeat the lease, reap expired leases, retry with backoff, mark dead. SPEC §5.0.
"""
