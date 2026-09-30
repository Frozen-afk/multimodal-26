"""Hybrid retrieval: FTS + pgvector -> RRF -> graph expansion -> rerank of the
whole pool -> sufficiency (calibrated threshold). Records every candidate. SPEC §7.
"""
