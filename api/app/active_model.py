"""Which model name to send upstream: the base model, or a promoted adapter.

vLLM serves each loaded LoRA adapter under its own name next to the base
model. A promotion is a new row in `promotions` (see docs/run-registry.md),
and this module is how the api notices: it reads the newest row every few
seconds and hands the answer to the request path.

    background task                      request path
    ---------------                      ------------
    every refresh_s:                     current()  -> a string, instantly
      SELECT newest promotion
      remember the answer

**No request waits on the database.** `current()` returns what the last
refresh found. A promotion or a rollback therefore reaches users within one
refresh interval, with no restart and no query per message.

**A store that stops answering changes nothing.** The last answer is kept.
Serving the adapter that was active a minute ago is right far more often than
dropping to the base model because Postgres blinked. Before the first
successful read the answer is the base model.

**Off by default in code, on in compose.** With no DSN or a refresh of 0 the
answer is always the base model, which is what the local overlay and the
tests want: nothing there can serve an adapter.

Reads with the api's existing role, which migration 0008 lets SELECT from the
registry tables. Those hold names, hashes and scores. `traces` stays
unreadable.
"""

from __future__ import annotations

import asyncio
import contextlib

import psycopg

from app.logging import logger
from app.metrics import ACTIVE_MODEL, ACTIVE_MODEL_REFRESH_FAILURES

_NEWEST = "SELECT adapter FROM promotions ORDER BY id DESC LIMIT 1"


class ActiveModel:
    def __init__(self, dsn: str, base_model: str, refresh_s: float, timeout_s: float) -> None:
        self._dsn = dsn
        self._base_model = base_model
        self._refresh_s = refresh_s
        self._timeout_s = timeout_s
        self._current = base_model
        self._task: asyncio.Task[None] | None = None
        self._publish()

    @property
    def enabled(self) -> bool:
        return bool(self._dsn) and self._refresh_s > 0

    def current(self) -> str:
        """The model name for the next upstream request. Never blocks."""
        return self._current

    async def start(self) -> None:
        if not self.enabled:
            logger.info("active adapter lookup disabled: serving the base model")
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
        """Read the newest promotion once. Never raises. Returns whether the
        read succeeded; on failure the previous answer stands."""
        try:
            adapter = await asyncio.wait_for(self._read(), timeout=self._timeout_s)
        except Exception as exc:  # noqa: BLE001 - a lookup may never break serving
            ACTIVE_MODEL_REFRESH_FAILURES.inc()
            logger.error(
                "active adapter lookup failed, keeping the last answer",
                extra={"context": {"serving": self._current, "error": str(exc)}},
            )
            return False

        model = adapter or self._base_model
        if model != self._current:
            logger.info(
                "served model changed",
                extra={"context": {"from": self._current, "to": model}},
            )
            self._current = model
            self._publish()
        return True

    async def _read(self) -> str | None:
        async with await psycopg.AsyncConnection.connect(
            self._dsn, connect_timeout=max(2, round(self._timeout_s))
        ) as conn:
            cursor = await conn.execute(_NEWEST)
            row = await cursor.fetchone()
        return row[0] if row else None

    async def _poll(self) -> None:
        while True:
            await asyncio.sleep(self._refresh_s)
            await self.refresh()

    def _publish(self) -> None:
        # One series at 1, the rest removed, so the dashboard shows the
        # current model and a change is a visible step.
        ACTIVE_MODEL.clear()
        ACTIVE_MODEL.labels(model=self._current).set(1)
