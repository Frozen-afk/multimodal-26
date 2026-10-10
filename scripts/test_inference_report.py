from inference_report import percentile, summarize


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
