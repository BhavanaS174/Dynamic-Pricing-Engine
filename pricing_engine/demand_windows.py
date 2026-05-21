"""
Sliding-window demand aggregation: default 5-minute window, 1-minute slide.
Suitable for in-process aggregation; swap deque backend for Kafka/Flink later.
"""
from __future__ import annotations

import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Deque, Dict, Tuple


@dataclass
class WindowConfig:
    window_seconds: float = 300.0  # 5 minutes
    slide_seconds: float = 60.0  # 1 minute


class DemandAggregator:
    """Per-SKU click/order timestamps with sliding-window counts."""

    def __init__(self, config: WindowConfig | None = None) -> None:
        self.config = config or WindowConfig()
        self._events: Dict[str, Deque[Tuple[float, str]]] = defaultdict(deque)

    def record(self, sku: str, event_type: str, ts: float | None = None) -> None:
        t = time.time() if ts is None else ts
        dq = self._events[sku]
        dq.append((t, event_type))
        self._prune(sku, t)

    def _prune(self, sku: str, now: float) -> None:
        horizon = now - self.config.window_seconds - self.config.slide_seconds
        dq = self._events[sku]
        while dq and dq[0][0] < horizon:
            dq.popleft()

    def counts(self, sku: str, now: float | None = None) -> dict[str, int]:
        t = time.time() if now is None else now
        self._prune(sku, t)
        start = t - self.config.window_seconds
        out = {"clicks": 0, "orders": 0}
        for ts, kind in self._events[sku]:
            if ts >= start:
                if kind == "click":
                    out["clicks"] += 1
                elif kind == "order":
                    out["orders"] += 1
        return out

    def orders_recent_vs_older(self, sku: str, now: float | None = None) -> tuple[int, int]:
        """Orders in last slide vs orders in same window but before last slide."""
        t = time.time() if now is None else now
        self._prune(sku, t)
        window_start = t - self.config.window_seconds
        boundary = t - self.config.slide_seconds
        recent = older = 0
        for ts, kind in self._events[sku]:
            if ts < window_start or kind != "order":
                continue
            if ts >= boundary:
                recent += 1
            else:
                older += 1
        return recent, older
