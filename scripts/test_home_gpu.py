from pathlib import Path

import home_gpu


def test_process_classifier_limits_actions_to_this_checkout():
    root, frontend = home_gpu.ROOT, home_gpu.FRONTEND
    assert home_gpu.classify(["python", "-m", "uvicorn", "app.main:app", "--port", "18080"], root) == "api"
    assert home_gpu.classify(["python", "-m", "app.worker"], root) == "bulk-worker"
    assert home_gpu.classify(["python", "-m", "app.worker", "--queue", "voice"], root) == "voice-worker"
    assert home_gpu.classify(["node", str(frontend / "node_modules/vite/bin/vite.js"), "preview"], frontend) == "web"
    assert home_gpu.classify(["python", "-m", "uvicorn", "scripts.web_server:app"], root) == "web"
    assert home_gpu.classify(["python", "-m", "uvicorn", "scripts.image_server:app"], root) is None
    assert home_gpu.classify(["python", "-m", "app.worker"], Path("/another/checkout")) is None


def test_preview_proxies_the_same_api_path_as_development():
    config = (home_gpu.FRONTEND / "vite.config.ts").read_text()
    assert "server: { proxy }" in config and "preview: { proxy }" in config


def test_restart_preflight_refuses_unknown_port_before_stopping(monkeypatch):
    monkeypatch.setattr(home_gpu, "owned_processes", lambda: {123: "api"})
    monkeypatch.setattr(home_gpu, "_port_open", lambda port: True)
    assert home_gpu.unmanaged_ports() == [home_gpu.WEB_PORT]


def test_start_and_status_use_public_readiness_with_authenticated_courses(tmp_path, monkeypatch, capsys):
    runtime, frontend = tmp_path / "runtime", tmp_path / "frontend"
    for path in (runtime / "bin/python", runtime / "bin/node", runtime / "bin/npm",
                 frontend / "node_modules/vite/bin/vite.js", frontend / "dist/index.html", tmp_path / ".env"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    monkeypatch.setattr(home_gpu, "ROOT", tmp_path)
    monkeypatch.setattr(home_gpu, "FRONTEND", frontend)
    monkeypatch.setattr(home_gpu, "DATA", tmp_path / "data")
    monkeypatch.setattr(home_gpu, "RUNTIME", runtime)
    monkeypatch.setattr(home_gpu.sys, "platform", "linux")
    monkeypatch.setattr(home_gpu, "owned_processes", lambda: {})
    monkeypatch.setattr(home_gpu, "_port_open", lambda _: False)
    requests, started = [], []

    def http_ok(url):
        requests.append(url)
        assert not url.endswith("/courses"), "courses require login and cannot be a readiness probe"
        return True

    class Process:
        def poll(self):
            return None

    def spawn(kind, *args, **kwargs):
        started.append(kind)
        return Process()

    monkeypatch.setattr(home_gpu, "_http_ok", http_ok)
    monkeypatch.setattr(home_gpu, "_spawn", spawn)
    home_gpu.start(build=False)
    assert started == ["api", "bulk-worker", "voice-worker", "web"]
    assert f"http://127.0.0.1:{home_gpu.WEB_PORT}/api/ready" in requests
    home_gpu.status()
    assert "web + proxy      ok" in capsys.readouterr().out
