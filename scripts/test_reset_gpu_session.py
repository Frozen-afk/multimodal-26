import reset_gpu_session as reset


def test_reset_stops_manual_app_process_before_touching_database(tmp_path, monkeypatch):
    alive = {123: "app.worker"}
    killed = []
    monkeypatch.setattr(reset, "_running_app_processes", lambda: dict(alive))

    def kill(pid, sig):
        killed.append((pid, sig))
        alive.pop(pid)

    monkeypatch.setattr(reset.os, "kill", kill)
    reset._stop_app_services(tmp_path)
    assert killed == [(123, reset.signal.SIGTERM)]


def test_reset_refuses_pidfile_pointing_to_another_process(tmp_path, monkeypatch):
    (tmp_path / "api.pid").write_text("456")
    monkeypatch.setattr(reset, "_command", lambda pid: "python unrelated.py")
    monkeypatch.setattr(reset, "_belongs_to_checkout", lambda pid, marker: False)
    try:
        reset._stop_app_services(tmp_path)
    except RuntimeError as exc:
        assert "different process" in str(exc)
    else:
        raise AssertionError("reset should refuse the foreign process")
