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

The polling itself is in `registry_poll.py`.
"""

from __future__ import annotations

from app.logging import logger
from app.metrics import ACTIVE_MODEL
from app.registry_poll import RegistryPoller

_NEWEST = "SELECT adapter FROM promotions ORDER BY id DESC LIMIT 1"


class ActiveModel(RegistryPoller):
    name = "active_model"

    def __init__(self, dsn: str, base_model: str, refresh_s: float, timeout_s: float) -> None:
        super().__init__(dsn, refresh_s, timeout_s)
        self._base_model = base_model
        self._current = base_model
        self._publish()

    def current(self) -> str:
        """The model name for the next upstream request. Never blocks."""
        return self._current

    async def _read(self) -> str | None:
        async with await self._connect() as conn:
            cursor = await conn.execute(_NEWEST)
            row = await cursor.fetchone()
        return row[0] if row else None

    def _apply(self, adapter: str | None) -> None:
        model = adapter or self._base_model
        if model != self._current:
            logger.info(
                "served model changed",
                extra={"context": {"from": self._current, "to": model}},
            )
            self._current = model
            self._publish()

    def _publish(self) -> None:
        # One series at 1, the rest removed, so the dashboard shows the
        # current model and a change is a visible step.
        ACTIVE_MODEL.clear()
        ACTIVE_MODEL.labels(model=self._current).set(1)
