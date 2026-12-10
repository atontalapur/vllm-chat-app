"""Stage 5: change what is served, and change it back.

    make promote     serve the adapter the gate just passed
    make rollback    serve what was served before
    make serving     say what is served, and load it if the server lost it

What is served is the newest row of `promotions`. The api reads that row and
puts the adapter's name in the `model` field of each upstream request, so a
promotion or a rollback takes effect within seconds and nothing restarts.

**Promote** acts only on the newest gate decision, and only if it says
`promote`, has not been acted on already, and was not a rehearsal. The adapter
is loaded into vLLM first and the row is written second: a row naming an
adapter the server cannot serve would break every request.

**Rollback** writes a new row pointing at whatever the current row replaced:
the previous adapter, or the base model. It needs no gate decision, because
going back to something that was already serving is the safe direction. The
adapter being left stays loaded, so rolling back twice returns to it.

**Nothing is deleted.** Adapters that are neither served nor the rollback
target are unloaded from the server to free their slot. Their files and
their registry rows stay.

**After a vLLM restart** runtime-loaded adapters are gone. `sync` loads the
served one again. The training handoff calls it, and `make serving` does it
by hand after any other restart.

`SERVE_LOAD=off` skips every call to the server and only keeps the registry.
The local overlay sets it, since nothing on a laptop can load an adapter.

Runs in the `pipeline` job image; psycopg is imported inside `main`.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pipeline import registry  # noqa: E402
from pipeline.serve import lora  # noqa: E402

REHEARSAL = "[rehearsal"
# Adapter names, as the trainer writes them. Anything else the server lists
# is the base model and is never unloaded.
ADAPTER_PREFIX = "ad-"


class Server:
    """The calls promote makes to vLLM. `SERVE_LOAD=off` swaps in `NoServer`."""

    def __init__(self, base_url: str):
        self.base_url = base_url

    def load(self, adapter: str) -> None:
        lora.ensure_loaded(self.base_url, adapter)

    def keep_only(self, keep: set[str]) -> list[str]:
        """Unload every adapter not in `keep`. Returns what was unloaded."""
        extra = sorted(
            name
            for name in lora.served(self.base_url)
            if name.startswith(ADAPTER_PREFIX) and name not in keep
        )
        for name in extra:
            lora.unload(self.base_url, name)
        return extra


class NoServer:
    def load(self, adapter: str) -> None:
        pass

    def keep_only(self, keep: set[str]) -> list[str]:
        return []


@dataclass(frozen=True)
class Settings:
    base_url: str
    load: bool

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> Settings:
        load = env.get("SERVE_LOAD", "on").strip().lower() not in ("0", "off", "false", "no")
        base_url = env.get("JUDGE_URL", "").strip().rstrip("/")
        if load and not base_url:
            raise ValueError("JUDGE_URL must be set unless SERVE_LOAD=off")
        return cls(base_url=base_url, load=load)

    def server(self) -> Server | NoServer:
        return Server(self.base_url) if self.load else NoServer()


def _name(adapter: str | None) -> str:
    return adapter if adapter is not None else "base model"


def promote(conn: Any, server: Server | NoServer) -> dict[str, Any]:
    serving = registry.served_adapter(conn)
    decision = registry.latest_decision(conn)

    def no(reason: str) -> dict[str, Any]:
        return {"promoted": False, "reason": reason, "serving": _name(serving)}

    if decision is None:
        return no("no gate decision yet; run make gate")
    if decision["decision"] != "promote":
        return no(f"the gate rejected {decision['adapter']}: {decision['reason']}")
    if decision["reason"].startswith(REHEARSAL):
        return no(f"decision {decision['id']} was a rehearsal and scored no adapter")
    if registry.decision_was_promoted(conn, decision["id"]):
        return no(f"decision {decision['id']} was already acted on")

    adapter = decision["adapter"]
    server.load(adapter)
    promotion = registry.record_promotion(conn, "promote", adapter, serving, decision["id"])
    unloaded = server.keep_only({adapter, serving} - {None})
    return {
        "promoted": True,
        "serving": adapter,
        "previous": _name(serving),
        "gate_decision": decision["id"],
        "promotion": promotion,
        "unloaded": unloaded,
    }


def rollback(conn: Any, server: Server | NoServer) -> dict[str, Any]:
    current = registry.current_promotion(conn)
    if current is None:
        return {
            "rolled_back": False,
            "reason": "nothing has been promoted",
            "serving": "base model",
        }
    target, leaving = current["previous"], current["adapter"]
    if target is not None:
        server.load(target)
    promotion = registry.record_promotion(conn, "rollback", target, leaving, None)
    return {
        "rolled_back": True,
        "serving": _name(target),
        "previous": _name(leaving),
        "promotion": promotion,
    }


def sync(conn: Any, server: Server | NoServer) -> dict[str, Any]:
    serving = registry.served_adapter(conn)
    if serving is not None:
        server.load(serving)
    return {"serving": _name(serving)}


ACTIONS = {"promote": promote, "rollback": rollback, "sync": sync}


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1 or args[0] not in ACTIONS:
        print(f"usage: python -m pipeline.serve.promote {{{'|'.join(ACTIONS)}}}", file=sys.stderr)
        return 2
    dsn = os.environ.get("CURATE_DB_URL", "")
    if not dsn:
        print("error: CURATE_DB_URL is not set", file=sys.stderr)
        return 2
    try:
        settings = Settings.from_env(os.environ)
        import psycopg

        with psycopg.connect(dsn, autocommit=True) as conn:
            result = ACTIONS[args[0]](conn, settings.server())
    except (lora.ServeError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"stage": args[0], "server_calls": settings.load, **result}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
