from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np

from pricing_engine.features import FeatureBundle, enrich_numeric_derived


class DynamicPricingEngine:
    """
    Loads persisted bundle + XGBoost model, blends competitor signal,
    applies inventory-based adjustment.
    """

    def __init__(
        self,
        models_dir: Path | None = None,
        competitor_weight: float = 0.30,
        model_weight: float = 0.70,
    ) -> None:
        root = Path(__file__).resolve().parent.parent
        self.models_dir = models_dir or (root / "models")
        self.bundle: FeatureBundle = joblib.load(self.models_dir / "feature_bundle.joblib")
        self.model = joblib.load(self.models_dir / "xgboost_model.joblib")
        self.rf = joblib.load(self.models_dir / "random_forest.joblib")
        self.competitor_weight = competitor_weight
        self.model_weight = model_weight

    def predict_ml_only(self, row: dict[str, Any]) -> float:
        row = enrich_numeric_derived(row)
        x = self.bundle.transform_row(row)
        return float(self.model.predict(x)[0])

    def blend(self, ml_price: float, competitor_price: float) -> float:
        w_c = self.competitor_weight
        w_m = self.model_weight
        s = w_c + w_m
        return (w_c * competitor_price + w_m * ml_price) / s

    @staticmethod
    def inventory_multiplier(inventory_units: float, low: int = 30, high: int = 200) -> float:
        """Raise price slightly when stock is tight; soften when excess."""
        if inventory_units <= low:
            return 1.03
        if inventory_units >= high:
            return 0.97
        return 1.0

    def recommend(
        self,
        row: dict[str, Any],
        competitor_price: float | None = None,
        flash_sale_multiplier: float = 1.0,
    ) -> dict[str, Any]:
        cp = competitor_price if competitor_price is not None else float(row["competitor_price"])
        row = {**row, "competitor_price": cp}
        ml = self.predict_ml_only(row)
        blended = self.blend(ml, cp)
        inv = float(row.get("inventory_units", 0))
        adjusted = blended * self.inventory_multiplier(inv) * flash_sale_multiplier
        adjusted = float(np.clip(adjusted, 49.0, 99999.0))
        return {
            "ml_price_inr": round(ml, 2),
            "competitor_price_inr": round(cp, 2),
            "blended_price_inr": round(blended, 2),
            "recommended_price_inr": round(adjusted, 2),
            "inventory_multiplier": self.inventory_multiplier(inv),
            "flash_sale_multiplier": flash_sale_multiplier,
        }
