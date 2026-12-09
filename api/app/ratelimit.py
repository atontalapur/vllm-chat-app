"""In-process token bucket.

Limits how fast one API key can call a write endpoint. Small on purpose: the
stack runs one api process, so there is no shared counter to coordinate and no
reason to add Redis to count to twenty.

That is also the limit of what it does. Two api replicas would each allow the
full rate, and a restart refills every bucket. Both are acceptable for a
single-box stack and wrong for anything behind a load balancer.

The bucket is keyed by the presented API key. This stack has one key, shared
with one UI, so in practice the limit is global: it bounds what a buggy or
looping client can write into `failure_signals`, which nothing else does.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field


@dataclass
class _Bucket:
    tokens: float
    updated: float


@dataclass
class RateLimiter:
    """`rate_per_s` sustained, `burst` at once, per key.

    `check` is synchronous and does no I/O, so it is safe on the event loop
    with no lock: nothing can interleave between reading a bucket and writing
    it back.
    """

    rate_per_s: float
    burst: int
    clock: Callable[[], float] = time.monotonic
    # Keys seen. Bounded by `max_keys` so a client cycling through invalid
    # keys cannot grow this without limit. Auth runs first in this app, so
    # only valid keys reach here, but the bound should not depend on that.
    max_keys: int = 1024
    _buckets: dict[str, _Bucket] = field(default_factory=dict)

    def check(self, key: str) -> float:
        """Take one token. Returns 0.0 if allowed, else seconds until one is free."""
        now = self.clock()
        bucket = self._buckets.get(key)
        if bucket is None:
            if len(self._buckets) >= self.max_keys:
                # Oldest first: dicts keep insertion order.
                del self._buckets[next(iter(self._buckets))]
            bucket = self._buckets[key] = _Bucket(tokens=float(self.burst), updated=now)

        bucket.tokens = min(
            float(self.burst), bucket.tokens + (now - bucket.updated) * self.rate_per_s
        )
        bucket.updated = now

        if bucket.tokens >= 1.0:
            bucket.tokens -= 1.0
            return 0.0
        return (1.0 - bucket.tokens) / self.rate_per_s

    @staticmethod
    def retry_after_header(wait_s: float) -> str:
        """Whole seconds, rounded up, never 0: Retry-After has no fractions."""
        return str(max(1, math.ceil(wait_s)))
