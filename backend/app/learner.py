"""Deterministic learner model: logistic ability per (student, concept) with
uncertainty (EKF-style update, weighted multi-concept evidence), forgetting,
bounded half-life updates, prerequisite prior, misconception evidence,
schedule. Every change writes a learner_events row. No LLM calls. SPEC §9.
"""
