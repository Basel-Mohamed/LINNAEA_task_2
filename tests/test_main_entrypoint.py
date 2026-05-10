from __future__ import annotations

import main


def test_available_port_skips_busy_port(monkeypatch):
    monkeypatch.setattr(main, "_can_bind", lambda host, port: port != 8000)

    assert main._available_port("127.0.0.1", 8000) == 8001


def test_serve_uses_next_available_port(monkeypatch):
    calls = {}

    class FakeUvicorn:
        @staticmethod
        def run(app, *, host, port, reload):
            calls.update({"app": app, "host": host, "port": port, "reload": reload})

    monkeypatch.setitem(__import__("sys").modules, "uvicorn", FakeUvicorn)
    monkeypatch.setattr(main, "_available_port", lambda host, port: port + 1)

    main.serve("127.0.0.1", 8000, reload=False)

    assert calls["host"] == "127.0.0.1"
    assert calls["port"] == 8001
    assert calls["reload"] is False
