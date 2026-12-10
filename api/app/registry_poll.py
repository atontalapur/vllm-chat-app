"""Reading the run registry in the background.

Two things in the api need the registry: which adapter to serve
(`active_model.py`) and the loop's metrics (`loop_metrics.py`). Both follow
the same rule, so it lives here once:

**The request path never waits on the registry, and never fails because of
it.** A task reads every `refresh_s` seconds and remembers the answer. A read
that fails or hangs is logged and counted, and the previous answer stands.

A new connection per read, on purpose. Reads are seconds apart, so a pool
would hold a connection open to save nothing, and a fresh connection is the
simplest thing that recovers from a restarted Postgres.

Uses the api's existing role, which migration 0008 lets SELECT from the
registry tables. Those hold names, hashes and scores. `traces` stays
unreadable.
"""

from __future__ import annotations

import asyncio
import contextlib
from typing import Any

import psycopg

from app.logging import logger
from app.metrics import REGISTRY_READ_FAILURES


class RegistryPoller:
    """Subclasses set `name`, read in `_read` and publish in `_apply`."""

    name = "registry"

    def __init__(self, dsn: str, refresh_s: float, timeout_s: float) -> None:
        self._dsn = dsn
        self._refresh_s = refresh_s
        self._timeout_s = timeout_s
        self._task: asyncio.Task[None] | None = None

    @property
    def enabled(self) -> bool:
        return bool(self._dsn) and self._refresh_s > 0

    async def start(self) -> None:
        if not self.enabled:
            logger.info(f"{self.name} lookup disabled")
            return
        await self.refresh()
        self._task = asyncio.create_task(self._poll())

    async def aclose(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    async def refresh(self) -> bool:
        """Read once and publish. Never raises. Returns whether the read
        succeeded; on failure the previous answer stands."""
        try:
            result = await asyncio.wait_for(self._read(), timeout=self._timeout_s)
        except Exception as exc:  # noqa: BLE001 - a lookup may never break serving
            REGISTRY_READ_FAILURES.labels(reader=self.name).inc()
            logger.error(
                f"{self.name} lookup failed, keeping the last answer",
                extra={"context": {"error": str(exc)}},
            )
            return False
        self._apply(result)
        return True

    def _connect(self) -> Any:
        return psycopg.AsyncConnection.connect(
            self._dsn, connect_timeout=max(2, round(self._timeout_s))
        )

    async def _read(self) -> Any:
        raise NotImplementedError

    def _apply(self, result: Any) -> None:
        raise NotImplementedError

    async def _poll(self) -> None:
        while True:
            await asyncio.sleep(self._refresh_s)
            await self.refresh()
