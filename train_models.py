"""
Train Random Forest and XGBoost regressors; persist MAE and artifacts under ./models.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

from pricing_engine.features import build_feature_bundle, encode_training_frame


def main() -> None:
    root = Path(__file__).resolve().parent
    data_path = root / "data" / "training_events.csv"
    if not data_path.exists():
        raise SystemExit(f"Missing {data_path}. Run: python generate_data.py")

    df = pd.read_csv(data_path)
    bundle = build_feature_bundle(df)
    encoded = encode_training_frame(df, bundle)
    X = encoded[bundle.feature_columns]
    y = encoded[bundle.target_column]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    rf = RandomForestRegressor(
        n_estimators=200,
        max_depth=14,
        min_samples_leaf=4,
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_mae = float(mean_absolute_error(y_test, rf_pred))

    xgb = XGBRegressor(
        n_estimators=900,
        learning_rate=0.03,
        max_depth=10,
        min_child_weight=2,
        subsample=0.92,
        colsample_bytree=0.9,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1,
    )
    xgb.fit(X_train, y_train)
    xgb_pred = xgb.predict(X_test)
    xgb_mae = float(mean_absolute_error(y_test, xgb_pred))

    models_dir = root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, models_dir / "feature_bundle.joblib")
    joblib.dump(rf, models_dir / "random_forest.joblib")
    joblib.dump(xgb, models_dir / "xgboost_model.joblib")

    metrics = {
        "random_forest_mae_inr": round(rf_mae, 4),
        "xgboost_mae_inr": round(xgb_mae, 4),
        "target_mae_inr": 8.0,
        "xgboost_beats_target": xgb_mae < 8.0,
    }
    (models_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
