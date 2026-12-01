"""Isolated speculative executor.

Budget: at most one speculative tool run occupies the worker at a time; a new
candidate is refused while any earlier one (even a discarded miss) is still
running, so stale guesses never queue up. Results stay in quarantine and are
handed over only when tool, canonical args, data version and permission scope
all match; anything else is discarded and counted as waste.
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field

from .tools import ToolEnv, ToolResult, reuse_key


@dataclass
class Speculation:
    name: str
    args: dict
    key: str
    rule: str
    for_step: int
    submitted_at: float
    future: Future = field(default_factory=Future)
    started_at: float | None = None
    finished_at: float | None = None
    status: str = "running"  # running -> hit | miss | redundant
    result: ToolResult | None = None

    def record(self, t0: float) -> dict:
        return {"name": self.name, "args": self.args, "rule": self.rule, "for_step": self.for_step,
                "status": self.status, "submitted": round(self.submitted_at - t0, 4),
                "start": round((self.started_at or self.submitted_at) - t0, 4),
                "end": round(self.finished_at - t0, 4) if self.finished_at else None,
                "tool_s": round(self.result.duration_s, 4) if self.result else None}


class SpeculativeExecutor:
    def __init__(self, env: ToolEnv, scope: str):
        self.env = env
        self.scope = scope
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="spec")
        self.lock = threading.Lock()
        self.current: Speculation | None = None  # the one candidate eligible for reuse
        self.all: list[Speculation] = []
        self.closed = False

    def key_for(self, name: str, args: dict) -> str:
        return reuse_key(name, args, self.env.data_version(name, args), self.scope)

    def busy(self) -> bool:
        return any(not s.future.done() for s in self.all)

    def submit(self, name: str, args: dict, rule: str, for_step: int, key: str | None = None) -> str:
        with self.lock:
            if self.closed:
                return "closed"
            if self.busy():
                return "skipped_busy"
            if self.current is not None:  # finished but never consumed
                self.current.status = "miss"
            spec = Speculation(name, args, key or self.key_for(name, args), rule, for_step, time.perf_counter())

            def run():
                spec.started_at = time.perf_counter()
                res = self.env.call(name, args, speculative=True)
                spec.finished_at = time.perf_counter()
                spec.result = res
                return res

            spec.future = self.pool.submit(run)
            self.current = spec
            self.all.append(spec)
            return "speculated"

    def take(self, key: str) -> tuple[ToolResult, Speculation] | None:
        """Hand over the quarantined result if `key` matches exactly; otherwise retire the candidate as a miss."""
        with self.lock:
            spec, self.current = self.current, None
            if spec is None:
                return None
            if spec.key != key:
                spec.status = "miss"
                return None
            spec.status = "hit"
        return spec.future.result(), spec

    def retire_redundant(self, key: str):
        """The confirmed call was already cached: a matching candidate brought no gain."""
        with self.lock:
            if self.current is not None and self.current.key == key:
                self.current.status = "redundant"
                self.current = None

    def finish(self) -> list[Speculation]:
        with self.lock:
            self.closed = True
            if self.current is not None:
                self.current.status = "miss"
                self.current = None
        for s in self.all:
            try:
                s.future.result(timeout=60)
            except Exception:
                pass
        self.pool.shutdown(wait=True)
        return self.all
