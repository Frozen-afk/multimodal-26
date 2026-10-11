from inference_report import percentile, summarize, summarize_answers


def test_timing_report_keeps_untimed_older_runs_and_ranks_cost():
    rows = [
        {"role": "gen", "prompt": "tutor_answer", "latency_ms": 1500, "tokens_in": 100,
         "status": "ok", "params": {"timing": {"load_duration": 500_000_000}}},
        {"role": "gen", "prompt": "tutor_answer", "latency_ms": 2500, "tokens_in": 200,
         "status": "invalid_output", "params": {}},
        {"role": "embed", "prompt": "-", "latency_ms": 100, "tokens_in": None,
         "status": "ok", "params": None},
    ]
    result = summarize(rows)
    assert result[0] == {"role": "gen", "prompt": "tutor_answer", "runs": 2, "p50_ms": 2000,
                         "p95_ms": 2500, "total_s": 4, "load_s": 0.5, "invalid": 1, "max_in": 200}
    assert result[1]["role"] == "embed"
    assert percentile([100, 200, 300], 0.95) == 300


def test_chat_timing_separates_modes_models_and_prompt_versions():
    base = {"generator": "Qwen", "generator_version": "v1", "prompt_version": 4, "refused": False}
    rows = [{**base, "mode": "brief", "latency_ms": 1200}, {**base, "mode": "brief", "latency_ms": 1800},
            {**base, "mode": "deep", "latency_ms": 9000}, {**base, "mode": "legacy/unknown", "latency_ms": 7000}]
    groups = {r["mode"]: r for r in summarize_answers(rows)}
    assert groups["brief"]["p50_ms"] == 1500 and groups["brief"]["p95_ms"] == 1800
    assert groups["brief"]["samples"] == 2 and groups["deep"]["p50_ms"] == 9000
    assert "legacy/unknown" in groups
