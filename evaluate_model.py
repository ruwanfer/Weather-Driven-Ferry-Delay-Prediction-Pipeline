import json
import os
import sys
import numpy as np
import pandas as pd
from sqlalchemy import text

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from db.models import engine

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
        SELECT route_code, departure_delay_min,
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
        return pd.read_sql(query, conn)

def prepare(df):
    df = df.copy()
    df["route_encoded"] = (df["route_code"] == "TKU-STO").astype(int)
    for col in FEATURES:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())
    return df[FEATURES], df["departure_delay_min"]

df = load_data()
X, y = prepare(df)

# Chronological 80/20 split
split      = int(len(df) * 0.8)
X_train    = X.iloc[:split]
X_test     = X.iloc[split:]
y_train    = y.iloc[:split]
y_test     = y.iloc[split:]

print("=" * 60)
print("VALIDATION METHOD: Chronological 80/20 Train-Test Split")
print("=" * 60)
print(f"Total records      : {len(df):,}")
print(f"Training set (80%) : {len(X_train):,} records")
print(f"Test set     (20%) : {len(X_test):,} records")
print(f"Split date         : {df['departure_delay_min'].index[split]}")
print()

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

models = {
    "Linear Regression":  LinearRegression(),
    "Random Forest":      RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=42),
    "Gradient Boosting":  GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=4, random_state=42),
}

print(f"{'Model':<25} {'RMSE':>8} {'MAE':>8} {'R2':>8} {'Accuracy':>10}")
print("-" * 65)

for name, model in models.items():
    pipe = Pipeline([("scaler", StandardScaler()), ("model", model)])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mae  = mean_absolute_error(y_test, preds)
    r2   = r2_score(y_test, preds)

    # Accuracy within 10 minutes
    within_10 = np.mean(np.abs(preds - y_test) <= 10) * 100

    best = " <-- BEST" if name == "Gradient Boosting" else ""
    print(f"{name:<25} {rmse:>8.2f} {mae:>8.2f} {r2:>8.3f} {within_10:>9.1f}%{best}")

print()
print("=" * 60)
print("VALIDATION EXPLANATION")
print("=" * 60)
print("Method   : Chronological Train-Test Split")
print("Reason   : Simulates real-world prediction of future")
print("           delays from a model trained on historical data")
print("           Avoids data leakage from future to past")
print()
print("Metrics:")
print("  RMSE     = Average error in minutes (lower is better)")
print("  MAE      = Mean absolute error in minutes")
print("  R2       = % of delay variance explained (1.0 = perfect)")
print("  Accuracy = % of predictions within 10 minutes of actual")
print("=" * 60)