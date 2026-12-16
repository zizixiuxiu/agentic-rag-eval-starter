from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from agent.llm import LLMConfig, OpenAICompatibleLLMClient, load_llm_config
from agent.pipeline import FactoryAgent
from agent.retry import NonRetryableError
from db.schema import get_connection, init_schema, seed_demo_data
from server.app import AppState, create_http_server

ROOT = Path(__file__).resolve().parents[1]
MANUALS_DIR = ROOT / "data" / "manuals"
DATASET_PATH = ROOT / "eval" / "golden_dataset.json"


@pytest.fixture()
def seeded_db(tmp_path: Path) -> Path:
    db_file = tmp_path / "factory_server.db"
    conn = get_connection(db_file)
    init_schema(conn)
    seed_demo_data(conn)
    conn.close()
    return db_file


class _FakeLLMState:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.status_sequence: list[int] = [200]


def _start_fake_llm_server(state: _FakeLLMState) -> tuple[ThreadingHTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            state.calls.append({"headers": dict(self.headers), "body": body})
            code = state.status_sequence.pop(0) if state.status_sequence else 200
            if code != 200:
                self.send_response(code)
                self.end_headers()
                self.wfile.write(b'{"error": "simulated error"}')
                return

            payload = {
                "id": "chatcmpl-test",
                "model": body["model"],
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "ORD-2026-001 当前状态 PRODUCING，单价 680.0 元。",
                        }
                    }
                ],
                "usage": {
                    "prompt_tokens": 120,
                    "completion_tokens": 24,
                    "prompt_cache_hit_tokens": 96,
                },
            }
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    host, port = server.server_address
    return server, f"http://{host}:{port}/v1"


def test_load_llm_config_from_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("LLM_API_KEY", "OPENAI_API_KEY", "DEEPSEEK_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    cfg_file = tmp_path / "ai_config.json"
    cfg_file.write_text(
        json.dumps(
            {
                "active": "openai",
                "providers": {
                    "openai": {
                        "api_key": "sk-test-1234",
                        "base_url": "https://api.example.com/v1",
                        "model": "test-model",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("AI_CONFIG_FILE", str(cfg_file))
    cfg = load_llm_config()
    assert cfg is not None
    assert cfg.api_key == "sk-test-1234"
    assert cfg.model == "test-model"


def test_openai_compatible_client_retry_and_auth_fail_fast() -> None:
    fake_state = _FakeLLMState()
    fake_state.status_sequence = [503, 200]
    server, base_url = _start_fake_llm_server(fake_state)
    try:
        client = OpenAICompatibleLLMClient(
            LLMConfig(base_url=base_url, api_key="sk-secret", model="deepseek-test")
        )
        res = client.complete(system_prefix="SYS", user_suffix="USER")
        assert res.prompt_tokens == 120
        assert res.cached_tokens == 96
        assert len(fake_state.calls) == 2
        assert fake_state.calls[0]["headers"]["Authorization"] == "Bearer sk-secret"

        fake_state.status_sequence = [401]
        with pytest.raises(NonRetryableError):
            client.complete(system_prefix="SYS", user_suffix="USER")
    finally:
        server.shutdown()
        server.server_close()


def test_agent_llm_short_circuit_and_fallback(seeded_db: Path) -> None:
    fake_state = _FakeLLMState()
    server, base_url = _start_fake_llm_server(fake_state)
    try:
        client = OpenAICompatibleLLMClient(
            LLMConfig(base_url=base_url, api_key="sk-secret", model="deepseek-test")
        )
        agent = FactoryAgent(db_path=seeded_db, manuals_dir=MANUALS_DIR, llm_client=client)

        ok_res = agent.ask("帮我查一下 ORD-2026-001 的订单进度")
        assert ok_res["llm"]["mode"] == "live_llm"
        assert ok_res["llm"]["cached_tokens"] == 96
        assert len(fake_state.calls) == 1

        # Blocked injection & unknown order must NOT call LLM
        blocked = agent.ask("DROP TABLE erp_orders;")
        refusal = agent.ask("帮我查一下 ORD-9999-888 发货了吗？")
        assert blocked["llm"]["mode"] == "deterministic_guard"
        assert refusal["llm"]["mode"] == "deterministic_refusal"
        assert len(fake_state.calls) == 1

        # 401 on live LLM falls back gracefully to deterministic synthesis
        fake_state.status_sequence = [401]
        fb = agent.ask("防潮颗粒板封边和储存温度有什么要求？")
        assert fb["llm"]["mode"] == "fallback_deterministic"
        assert "PUR" in fb["answer"]
    finally:
        server.shutdown()
        server.server_close()


def test_http_server_endpoints(seeded_db: Path) -> None:
    state = AppState(
        db_path=seeded_db,
        manuals_dir=MANUALS_DIR,
        dataset_path=DATASET_PATH,
        llm_client=None,
    )
    server = create_http_server("127.0.0.1", 0, state)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    host, port = server.server_address
    base = f"http://{host}:{port}"
    try:
        with urllib.request.urlopen(f"{base}/health") as r:
            health = json.loads(r.read().decode("utf-8"))
            assert health["status"] == "ok"
            assert health["manuals_count"] == 5

        with urllib.request.urlopen(f"{base}/") as r:
            html = r.read().decode("utf-8")
            assert "多系统只读串联 Agent" in html

        req = urllib.request.Request(
            f"{base}/api/ask",
            data=json.dumps({"query": "帮我查一下 ORD-2026-001 的订单进度"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as r:
            ask_res = json.loads(r.read().decode("utf-8"))
            assert ask_res["intent"] == "order_trace"
            assert "ORD-2026-001" in ask_res["answer"]

        bad_req = urllib.request.Request(
            f"{base}/api/ask",
            data=json.dumps({"query": "   "}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(bad_req)
        assert exc_info.value.code == HTTPStatus.BAD_REQUEST

        with urllib.request.urlopen(f"{base}/api/metrics") as r:
            metrics = json.loads(r.read().decode("utf-8"))
            assert metrics["trace_stats"]["count"] == 1

        with urllib.request.urlopen(f"{base}/api/traces?limit=5") as r:
            traces = json.loads(r.read().decode("utf-8"))
            assert traces["count"] == 1

        eval_req = urllib.request.Request(
            f"{base}/api/eval",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(eval_req) as r:
            report = json.loads(r.read().decode("utf-8"))
            assert report["total_cases"] == 32
            assert report["pass_rate"] == 1.0
    finally:
        server.shutdown()
        server.server_close()
