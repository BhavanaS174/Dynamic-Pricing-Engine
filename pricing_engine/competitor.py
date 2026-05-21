"""Fetch competitor reference prices via HTTP JSON API with graceful fallback."""
from __future__ import annotations

from typing import Any

import httpx


async def fetch_competitor_price(
    url: str,
    sku: str,
    timeout: float = 2.0,
) -> float | None:
    """
    Expects JSON like {"sku": "...", "price": 1299.0} or {"items":[{"sku":"...","price":...}]}
    Returns None on failure so callers can use last-known or list price.
    """
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            r = await client.get(url, params={"sku": sku})
            r.raise_for_status()
            data: dict[str, Any] = r.json()
    except Exception:
        return None

    if "price" in data and str(data.get("sku", sku)) == sku:
        return float(data["price"])
    items = data.get("items") or data.get("products")
    if isinstance(items, list):
        for it in items:
            if str(it.get("sku")) == sku and "price" in it:
                return float(it["price"])
    p = data.get("competitor_price")
    if p is not None:
        return float(p)
    return None


def mock_competitor_price(base_list_price: float, jitter: float = 0.05) -> float:
    """Deterministic offline stub when no API is configured."""
    return round(float(base_list_price) * (1.0 + jitter), 2)
