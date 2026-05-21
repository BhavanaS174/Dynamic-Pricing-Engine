from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder


@dataclass
class FeatureBundle:
    """Holds fitted encoders and feature column order for inference."""

    encoders: dict[str, LabelEncoder]
    feature_columns: list[str]
    target_column: str = "optimal_price"

    def transform_row(self, row: dict[str, Any]) -> np.ndarray:
        frame = pd.DataFrame([row])
        return self.transform_frame(frame)

    def transform_frame(self, df: pd.DataFrame) -> np.ndarray:
        out = df.copy()
        for col, enc in self.encoders.items():
            # Unknown categories map to first class to avoid crash at inference
            vals = out[col].astype(str)
            classes = list(enc.classes_)
            vals = vals.where(vals.isin(classes), classes[0])
            out[col] = enc.transform(vals)
        return out[self.feature_columns].to_numpy(dtype=np.float64)


CAT_COLUMNS = ["product_type", "customer_segment", "season"]
def enrich_numeric_derived(row: dict[str, Any]) -> dict[str, Any]:
    """Derive competitor_gap_inr and inventory_pressure for inference."""
    r = dict(row)
    bp = float(r["base_list_price"])
    cp = float(r["competitor_price"])
    inv = float(r["inventory_units"])
    r["competitor_gap_inr"] = cp - bp
    r["inventory_pressure"] = float(min(max(inv / 400.0, 0.0), 1.25))
    return r


NUM_COLUMNS = [
    "base_list_price",
    "inventory_units",
    "competitor_price",
    "competitor_gap_inr",
    "inventory_pressure",
    "clicks_24h",
    "orders_24h",
    "hour_of_day",
    "day_of_week",
]


def build_feature_bundle(train_df: pd.DataFrame) -> FeatureBundle:
    encoders: dict[str, LabelEncoder] = {}
    for col in CAT_COLUMNS:
        le = LabelEncoder()
        le.fit(train_df[col].astype(str))
        encoders[col] = le
    feature_columns = CAT_COLUMNS + NUM_COLUMNS
    return FeatureBundle(encoders=encoders, feature_columns=feature_columns)


def encode_training_frame(df: pd.DataFrame, bundle: FeatureBundle) -> pd.DataFrame:
    out = df.copy()
    for col, enc in bundle.encoders.items():
        out[col] = enc.transform(out[col].astype(str))
    return out
