"""Per-stage wall-clock latency instrumentation (spec 12). Latencies are written to the session's timings.json
and exposed at /api/sessions/{sid}/timings. Hardware is recorded separately in run manifests."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager

from .session_store import SessionStore

log = logging.getLogger("recruitbot.timing")


@contextmanager
def stage_timer(store: SessionStore, sid: str, stage: str) -> Iterator[None]:
    start = time.perf_counter()
    try:
        yield
    finally:
        ms = (time.perf_counter() - start) * 1000
        store.append_timing(sid, stage, ms)
        log.info("session=%s stage=%s ms=%.1f", sid, stage, ms)  # IDs and timings only (spec 14)
