"""
Generate synthetic e-commerce rows for training the pricing models.
Run: python generate_data.py [--rows N]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)

PRODUCT_TYPES = ["electronics", "apparel", "home", "beauty", "sports", "books"]
SEGMENTS = ["budget", "standard", "premium"]
SEASONS = ["regular", "festive", "clearance"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=25_000)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "training_events.csv",
    )
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)

    n = args.rows
    product_type = RNG.choice(PRODUCT_TYPES, size=n)
    segment = RNG.choice(SEGMENTS, size=n)
    season = RNG.choice(SEASONS, size=n, p=[0.72, 0.18, 0.10])

    base_price = RNG.uniform(120, 3500, size=n).round(2)
    inventory = RNG.integers(5, 500, size=n)
    competitor_price = (base_price * RNG.uniform(0.85, 1.15, size=n)).round(2)

    # Demand proxies
    clicks_24h = RNG.poisson(lam=np.clip(base_price / 400.0, 1, 8), size=n) * (
        1 + (season == "festive") * 0.35 + (season == "clearance") * 0.15
    )
    clicks_24h = np.clip(clicks_24h.astype(int), 0, 500)
    orders_24h = RNG.binomial(clicks_24h, np.clip(0.02 + inventory / 5000.0, 0.01, 0.12))

    hour_of_day = RNG.integers(0, 24, size=n)
    day_of_week = RNG.integers(0, 7, size=n)

    # Label: optimal price — inventory + season + competitor pressure + demand
    festive_lift = np.where(season == "festive", 1.08, 1.0)
    clearance_cut = np.where(season == "clearance", 0.88, 1.0)
    stock_pressure = np.clip(1.0 - (inventory - 120) / 800.0, 0.92, 1.06)

    noise = RNG.normal(0, 5, size=n)
    optimal_price = (
        base_price
        * festive_lift
        * clearance_cut
        * stock_pressure
        + 0.22 * (competitor_price - base_price)
        + 0.008 * orders_24h * base_price / 100.0
        + noise
    )
    optimal_price = np.clip(optimal_price, 49.0, 8999.0).round(2)

    competitor_gap = (competitor_price - base_price).round(2)
    inventory_pressure = np.clip(inventory / 400.0, 0.0, 1.25)

    df = pd.DataFrame(
        {
            "product_type": product_type,
            "customer_segment": segment,
            "season": season,
            "base_list_price": base_price,
            "inventory_units": inventory,
            "competitor_price": competitor_price,
            "competitor_gap_inr": competitor_gap,
            "inventory_pressure": inventory_pressure.round(4),
            "clicks_24h": clicks_24h,
            "orders_24h": orders_24h,
            "hour_of_day": hour_of_day,
            "day_of_week": day_of_week,
            "optimal_price": optimal_price,
        }
    )
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} rows to {args.out}")


if __name__ == "__main__":
    main()
