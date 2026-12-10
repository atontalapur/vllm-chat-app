"""The adapter loading client, against a small local server that behaves the
way vLLM was observed to (docs/spikes/s0-1-runtime-lora.md)."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from pipeline.serve import lora


class FakeVllm(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code: int, body: str) -> None:
        self.send_response(code)
        self.end_headers()
        self.wfile.write(body.encode())

    def do_GET(self):
        state = self.server.state
        names = [state["base"], *state["loaded"]]
        self._send(200, json.dumps({"data": [{"id": n} for n in names]}))

    def do_POST(self):
        state = self.server.state
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        state["requests"].append((self.path, body))
        if self.path == "/v1/load_lora_adapter":
            if body["lora_name"] in state["refuse"]:
                self._send(400, "adapter rank 64 exceeds max_lora_rank 32")
                return
            if body["lora_name"] not in state["drop"]:
                state["loaded"].append(body["lora_name"])
            self._send(200, "Success: LoRA adapter added successfully.")
        elif self.path == "/v1/unload_lora_adapter":
            state["loaded"].remove(body["lora_name"])
            self._send(200, "Success: LoRA adapter removed successfully.")


@pytest.fixture
def vllm():
    server = HTTPServer(("127.0.0.1", 0), FakeVllm)
    server.state = {
        "base": "base-model",
        "loaded": [],
        "requests": [],
        "refuse": set(),
        "drop": set(),
    }
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}/v1", server.state
    server.shutdown()


def test_the_base_model_and_loaded_adapters_are_served(vllm):
    url, state = vllm
    state["loaded"].append("ad-1")
    assert lora.served(url) == {"base-model", "ad-1"}


def test_an_adapter_is_loaded_by_name_from_the_container_path(vllm):
    url, state = vllm
    assert lora.ensure_loaded(url, "ad-1") is True
    assert state["requests"] == [
        ("/v1/load_lora_adapter", {"lora_name": "ad-1", "lora_path": "/adapters/ad-1"})
    ]
    assert "ad-1" in lora.served(url)


def test_an_adapter_already_served_is_not_loaded_again(vllm):
    url, state = vllm
    state["loaded"].append("ad-1")
    assert lora.ensure_loaded(url, "ad-1") is False
    assert state["requests"] == []


def test_a_refused_load_carries_the_servers_reason(vllm):
    url, state = vllm
    state["refuse"].add("ad-1")
    with pytest.raises(lora.ServeError, match="exceeds max_lora_rank"):
        lora.ensure_loaded(url, "ad-1")


def test_a_load_the_server_does_not_list_afterwards_is_an_error(vllm):
    url, state = vllm
    state["drop"].add("ad-1")
    with pytest.raises(lora.ServeError, match="does not list it"):
        lora.ensure_loaded(url, "ad-1")


def test_unloading_stops_serving_the_adapter(vllm):
    url, state = vllm
    state["loaded"].append("ad-1")
    assert lora.unload(url, "ad-1") is True
    assert lora.served(url) == {"base-model"}
    assert lora.unload(url, "ad-1") is False


def test_an_unreachable_server_is_an_error_not_an_empty_answer():
    with pytest.raises(lora.ServeError):
        lora.served("http://127.0.0.1:9/v1", timeout_s=2)
