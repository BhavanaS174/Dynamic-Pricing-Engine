"""Heuristic flash-sale / order-spike detection from sliding-window demand."""

from __future__ import annotations

import time

from pricing_engine.demand_windows import DemandAggregator


def flash_sale_multiplier(
    aggregator: DemandAggregator,
    sku: str,
    spike_ratio: float = 2.5,
    emergency_cut: float = 0.94,
) -> tuple[float, dict]:
    """
    If very recent order rate spikes vs trailing portion of window, apply emergency_cut
    (match competitor flash / accelerate conversions).
    Returns (multiplier, debug dict).
    """
    now = time.time()
    recent_orders, older_orders = aggregator.orders_recent_vs_older(sku, now)
    cfg = aggregator.config

    denom = max(older_orders, 1)
    ratio = recent_orders / denom
    debug = {
        "recent_orders": recent_orders,
        "older_orders": older_orders,
        "ratio": round(ratio, 3),
        "window_seconds": cfg.window_seconds,
        "slide_seconds": cfg.slide_seconds,
    }
    if ratio >= spike_ratio and recent_orders >= 3:
        return emergency_cut, {**debug, "mode": "emergency_cut"}
    return 1.0, {**debug, "mode": "neutral"}
