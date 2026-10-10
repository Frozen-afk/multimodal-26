from pathlib import Path

import home_gpu


def test_process_classifier_limits_actions_to_this_checkout():
    root, frontend = home_gpu.ROOT, home_gpu.FRONTEND
    assert home_gpu.classify(["python", "-m", "uvicorn", "app.main:app", "--port", "18080"], root) == "api"
    assert home_gpu.classify(["python", "-m", "app.worker"], root) == "bulk-worker"
    assert home_gpu.classify(["python", "-m", "app.worker", "--queue", "voice"], root) == "voice-worker"
    assert home_gpu.classify(["node", str(frontend / "node_modules/vite/bin/vite.js"), "preview"], frontend) == "web"
    assert home_gpu.classify(["python", "-m", "uvicorn", "scripts.image_server:app"], root) is None
    assert home_gpu.classify(["python", "-m", "app.worker"], Path("/another/checkout")) is None


def test_preview_proxies_the_same_api_path_as_development():
    config = (home_gpu.FRONTEND / "vite.config.ts").read_text()
    assert "server: { proxy }" in config and "preview: { proxy }" in config


def test_restart_preflight_refuses_unknown_port_before_stopping(monkeypatch):
    monkeypatch.setattr(home_gpu, "owned_processes", lambda: {123: "api"})
    monkeypatch.setattr(home_gpu, "_port_open", lambda port: True)
    assert home_gpu.unmanaged_ports() == [home_gpu.WEB_PORT]
