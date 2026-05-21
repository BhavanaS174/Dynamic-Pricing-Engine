"""
FastAPI real-time pricing API — load models from ./models after training.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from api.config import settings
from api.kafka_notify import publish_price_update
from api.redis_cache import cache_get_json, cache_set_json
from pricing_engine.competitor import fetch_competitor_price, mock_competitor_price
from pricing_engine.features import enrich_numeric_derived
from pricing_engine.demand_windows import DemandAggregator
from pricing_engine.engine import DynamicPricingEngine
from pricing_engine.flash_sale import flash_sale_multiplier

ROOT = Path(__file__).resolve().parent.parent
aggregator = DemandAggregator()
_engine: DynamicPricingEngine | None = None


def get_engine() -> DynamicPricingEngine:
    global _engine
    if _engine is None:
        bundle_path = ROOT / "models" / "feature_bundle.joblib"
        if not bundle_path.exists():
            raise HTTPException(
                status_code=503,
                detail="Models not found. Run: python generate_data.py && python train_models.py",
            )
        _engine = DynamicPricingEngine(ROOT / "models")
    return _engine


app = FastAPI(title="Dynamic Pricing API", version="0.1.0")


class PriceFeatures(BaseModel):
    product_type: str
    customer_segment: str
    season: str
    base_list_price: float = Field(gt=0)
    inventory_units: float = Field(ge=0)
    competitor_price: float | None = None
    clicks_24h: float = Field(ge=0, default=0)
    orders_24h: float = Field(ge=0, default=0)
    hour_of_day: int = Field(ge=0, le=23, default=12)
    day_of_week: int = Field(ge=0, le=6, default=3)
    sku: str | None = None
    use_competitor_api: bool = False


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "ts": str(time.time())}


def extrapolate_24h_from_window(clicks: int, orders: int, window_seconds: float) -> tuple[float, float]:
    slots = max((24 * 3600) / window_seconds, 1.0)
    return min(500.0, clicks * slots), min(200.0, orders * slots)


@app.post("/v1/events/click")
def ingest_click(sku: str) -> dict[str, str]:
    aggregator.record(sku, "click")
    return {"accepted": "click", "sku": sku}


@app.post("/v1/events/order")
def ingest_order(sku: str) -> dict[str, str]:
    aggregator.record(sku, "order")
    return {"accepted": "order", "sku": sku}


@app.get("/v1/demand/{sku}")
def demand_snapshot(sku: str) -> dict[str, Any]:
    now = time.time()
    c = aggregator.counts(sku, now)
    recent, older = aggregator.orders_recent_vs_older(sku, now)
    mult, dbg = flash_sale_multiplier(aggregator, sku)
    return {
        "sku": sku,
        "window_counts": c,
        "orders_recent": recent,
        "orders_older_window": older,
        "flash_sale_multiplier": mult,
        "flash_sale_debug": dbg,
    }


@app.post("/v1/price/recommend")
async def recommend(body: PriceFeatures) -> dict[str, Any]:
    eng = get_engine()
    row = body.model_dump()
    sku = row.pop("sku", None)
    use_api = row.pop("use_competitor_api", False)

    cp = row.get("competitor_price")
    if use_api and settings.competitor_api_url and sku:
        fetched = await fetch_competitor_price(settings.competitor_api_url, sku)
        if fetched is not None:
            cp = fetched
    if cp is None:
        cp = mock_competitor_price(row["base_list_price"])
    row["competitor_price"] = cp
    row = enrich_numeric_derived(row)

    flash_mult = 1.0
    flash_dbg: dict[str, Any] | None = None
    if sku:
        cl, ord_ = extrapolate_24h_from_window(
            aggregator.counts(sku)["clicks"],
            aggregator.counts(sku)["orders"],
            aggregator.config.window_seconds,
        )
        row["clicks_24h"] = max(row["clicks_24h"], cl)
        row["orders_24h"] = max(row["orders_24h"], ord_)
        flash_mult, flash_dbg = flash_sale_multiplier(aggregator, sku)

    cache_key = f"price:{sku or row['product_type']}:{row['base_list_price']}"
    cached = cache_get_json(cache_key) if sku is None else None
    if cached:
        return cached

    out = eng.recommend(row, competitor_price=cp, flash_sale_multiplier=flash_mult)
    payload = {
        "sku": sku,
        "features_used": {**row},
        "pricing": out,
        "flash_sale": flash_dbg,
    }
    cache_set_json(cache_key, payload)
    publish_price_update({"sku": sku, "recommended": out["recommended_price_inr"], "ts": time.time()})
    return payload
