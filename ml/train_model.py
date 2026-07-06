import pandas as pd
import numpy as np
import joblib
import json
import os
import sys
from datetime import datetime
from sqlalchemy import text

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from db.models import engine

MODEL_PATH    = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.pkl")
FEATURES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "feature_importance.json")

FEATURES = [
    "wind_speed_ms", "wind_gust_ms",
    "wind_direction_sin", "wind_direction_cos",
    "wave_height_m", "wave_period_s",
    "air_temperature_c", "sea_temperature_c",
    "departure_month", "departure_dow", "departure_hour",
    "route_encoded",
]


def load_data():
    query = text("""
        SELECT
            route_code,
            departure_delay_min,
            wind_speed_ms, wind_gust_ms,
            wind_direction_sin, wind_direction_cos,
            wave_height_m, wave_period_s,
            air_temperature_c, sea_temperature_c,
            departure_month, departure_dow, departure_hour
        FROM delay_records
        WHERE departure_delay_min IS NOT NULL
        ORDER BY scheduled_departure ASC
    """)
    with engine.connect() as conn:
        df = pd.read_sql(query, conn)
    return df


def prepare_features(df):
    df = df.copy()
    df["route_encoded"] = (df["route_code"] == "TKU-STO").astype(int)
    for col in FEATURES:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())
    X = df[FEATURES]
    y = df["departure_delay_min"]
    return X, y


def run_training():
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_squared_error, r2_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    print(f"\nModel training started at {datetime.now().strftime('%H:%M:%S')}")

    df = load_data()
    print(f"  Loaded {len(df)} delay records")

    if df.empty:
        print("  No data available.")
        return

    X, y = prepare_features(df)

    # Chronological train/test split
    split = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]
    print(f"  Training set: {len(X_train)} | Test set: {len(X_test)}")

    models = {
        "Linear Regression":   LinearRegression(),
        "Random Forest":       RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=42),
        "Gradient Boosting":   GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=4, random_state=42),
    }

    best_name  = None
    best_rmse  = float("inf")
    best_model = None
    results    = {}

    print("\n  Model comparison:")
    print(f"  {'Model':<25} {'RMSE':>8} {'R2':>8}")
    print("  " + "-" * 45)

    for name, model in models.items():
        pipe = Pipeline([("scaler", StandardScaler()), ("model", model)])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        rmse  = np.sqrt(mean_squared_error(y_test, preds))
        r2    = r2_score(y_test, preds)
        results[name] = {"rmse": round(rmse, 2), "r2": round(r2, 3)}
        print(f"  {name:<25} {rmse:>7.2f}  {r2:>7.3f}")

        if rmse < best_rmse:
            best_rmse  = rmse
            best_name  = name
            best_model = pipe

    print(f"\n  Best model: {best_name} (RMSE={best_rmse:.2f} min)")

    # Feature importance
    try:
        m = best_model.named_steps["model"]
        if hasattr(m, "feature_importances_"):
            importance = dict(zip(FEATURES, m.feature_importances_.tolist()))
            importance = dict(sorted(importance.items(), key=lambda x: x[1], reverse=True))
            print("\n  Top 5 features:")
            for i, (feat, imp) in enumerate(list(importance.items())[:5]):
                print(f"    {i+1}. {feat:<25} {imp:.4f}")
        else:
            importance = {}
    except Exception:
        importance = {}

    # Save model
    joblib.dump(best_model, MODEL_PATH)
    print(f"\n  Model saved to {MODEL_PATH}")

    meta = {
        "trained_at":         datetime.now().isoformat(),
        "best_model":         best_name,
        "rmse":               round(best_rmse, 2),
        "results":            results,
        "feature_importance": importance,
    }
    with open(FEATURES_PATH, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"  Metadata saved to {FEATURES_PATH}")
    print("\nModel training complete!")


if __name__ == "__main__":
    run_training()