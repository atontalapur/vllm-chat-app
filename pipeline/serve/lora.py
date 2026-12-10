"""Loading LoRA adapters into the running vLLM server.

vLLM serves an adapter under its own name next to the base model, with no
restart: `POST /v1/load_lora_adapter` with a name and a path inside the vllm
container. The request and its behaviour were confirmed on the box in
docs/spikes/s0-1-runtime-lora.md. It needs `--enable-lora` and
`VLLM_ALLOW_RUNTIME_LORA_UPDATING=True`, both set in docker-compose.yml.

An adapter's name in vLLM is its directory name under `data/adapters/`, which
ends in the hash of its weights. So a name can only ever mean one set of
weights, and "already loaded" needs no further check.

These endpoints read files off the server's disk. They are reachable only
inside the compose network and the api never proxies them.

Standard library only.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

# Where docker-compose.yml mounts data/adapters inside the vllm container.
CONTAINER_DIR = "/adapters"


class ServeError(RuntimeError):
    pass


def _call(url: str, payload: dict[str, Any] | None, timeout_s: float) -> str:
    request = urllib.request.Request(  # noqa: S310 - base_url is configuration
        url,
        data=None if payload is None else json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:  # noqa: S310
            return str(response.read().decode())
    except urllib.error.HTTPError as exc:
        body = exc.read().decode(errors="replace")[:300]
        raise ServeError(f"{url}: HTTP {exc.code}: {body}") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise ServeError(f"{url}: {exc}") from exc


def served(base_url: str, timeout_s: float = 10.0) -> set[str]:
    """Names the server answers to: the base model and every loaded adapter."""
    body = json.loads(_call(f"{base_url}/models", None, timeout_s))
    return {model["id"] for model in body["data"]}


def ensure_loaded(base_url: str, adapter: str, timeout_s: float = 120.0) -> bool:
    """Load `adapter` unless the server already serves it. Returns whether a
    load happened. Raises if the server does not list it afterwards."""
    if adapter in served(base_url):
        return False
    _call(
        f"{base_url}/load_lora_adapter",
        {"lora_name": adapter, "lora_path": f"{CONTAINER_DIR}/{adapter}"},
        timeout_s,
    )
    if adapter not in served(base_url):
        raise ServeError(f"{adapter}: load returned but the server does not list it")
    return True


def unload(base_url: str, adapter: str, timeout_s: float = 30.0) -> bool:
    """Stop serving `adapter`. Its files are not touched. Returns whether
    anything was unloaded."""
    if adapter not in served(base_url):
        return False
    _call(f"{base_url}/unload_lora_adapter", {"lora_name": adapter}, timeout_s)
    return True
