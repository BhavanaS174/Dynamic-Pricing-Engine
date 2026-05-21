"""
Streamlit UI for interactive price recommendations.
Run from project root: streamlit run dashboard.py
"""
from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent


def load_metrics() -> dict | None:
    p = ROOT / "models" / "metrics.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def main() -> None:
    st.set_page_config(page_title="Dynamic Pricing", layout="wide")
    st.title("Dynamic pricing recommendations")

    metrics = load_metrics()
    if metrics:
        c1, c2, c3 = st.columns(3)
        c1.metric("XGBoost MAE (₹)", f"{metrics.get('xgboost_mae_inr', 0):.2f}")
        c2.metric("Random Forest MAE (₹)", f"{metrics.get('random_forest_mae_inr', 0):.2f}")
        c3.metric(
            "Target MAE < ₹8",
            "Yes" if metrics.get("xgboost_beats_target") else "No",
        )
    else:
        st.warning("Train models first: `python generate_data.py` then `python train_models.py`")

    try:
        from pricing_engine.engine import DynamicPricingEngine
    except ImportError as e:
        st.error(str(e))
        return

    bundle_path = ROOT / "models" / "feature_bundle.joblib"
    if not bundle_path.exists():
        st.stop()

    eng = DynamicPricingEngine(ROOT / "models")

    st.subheader("Product context")
    col_a, col_b = st.columns(2)
    with col_a:
        product_type = st.selectbox(
            "Product type",
            ["electronics", "apparel", "home", "beauty", "sports", "books"],
        )
        segment = st.selectbox("Customer segment", ["budget", "standard", "premium"])
        season = st.selectbox("Season", ["regular", "festive", "clearance"])
        base_list_price = st.number_input("Base list price (₹)", min_value=50.0, value=1299.0)
    with col_b:
        inventory_units = st.number_input("Inventory units", min_value=0, value=120)
        competitor_price = st.number_input(
            "Competitor price (₹)", min_value=0.0, value=1249.0, help="0 = use mock competitor"
        )
        clicks_24h = st.number_input("Clicks (24h)", min_value=0, value=180)
        orders_24h = st.number_input("Orders (24h)", min_value=0, value=12)
        hour_of_day = st.slider("Hour of day", 0, 23, 14)
        day_of_week = st.slider("Day of week", 0, 6, 2)

    cp = competitor_price if competitor_price > 0 else None
    row = {
        "product_type": product_type,
        "customer_segment": segment,
        "season": season,
        "base_list_price": float(base_list_price),
        "inventory_units": float(inventory_units),
        "competitor_price": float(cp or base_list_price * 1.05),
        "clicks_24h": float(clicks_24h),
        "orders_24h": float(orders_24h),
        "hour_of_day": int(hour_of_day),
        "day_of_week": int(day_of_week),
    }

    if st.button("Recommend price", type="primary"):
        out = eng.recommend(row, competitor_price=cp)
        st.success(f"Recommended price: ₹ {out['recommended_price_inr']:,.2f}")
        st.json(out)


if __name__ == "__main__":
    main()
