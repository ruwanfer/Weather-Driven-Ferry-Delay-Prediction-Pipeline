import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
from sqlalchemy import text
import importlib.util

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import (RandomForestRegressor,GradientBoostingRegressor)
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DB_DIR = os.path.join(PROJECT_ROOT, "db")
DB_MODELS_FILE = os.path.join(DB_DIR, "models.py")

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

if not os.path.exists(DB_MODELS_FILE):
    raise FileNotFoundError(
        f"\nCould not find the project's database model file:\n"
        f"{DB_MODELS_FILE}\n\n"
        f"Expected project structure:\n"
        f"{PROJECT_ROOT}\\\n"
        f"├── db\\\n"
        f"│   └── models.py\n"
        f"└── ml\\\n"
        f"    └── train_model.py\n"
    )

spec = importlib.util.spec_from_file_location("project_db_models", DB_MODELS_FILE)
db_models = importlib.util.module_from_spec(spec)
spec.loader.exec_module(db_models)
engine = db_models.engine

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.pkl")
FEATURES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "feature_importance.json")


FEATURES = ["wind_speed_ms","wind_gust_ms","wind_direction_sin","wind_direction_cos","wave_height_m","wave_period_s",
    "air_temperature_c", "sea_temperature_c", "departure_month", "departure_dow", "departure_hour", "route_encoded",]

def load_data():
    query = text("""
        SELECT route_code,departure_delay_min,wind_speed_ms,wind_gust_ms,wind_direction_sin,wind_direction_cos,wave_height_m,wave_period_s,
            air_temperature_c,sea_temperature_c,departure_month,departure_dow,departure_hour
        FROM delay_records
        WHERE departure_delay_min IS NOT NULL
        ORDER BY scheduled_departure ASC""")

    with engine.connect() as conn:
        df = pd.read_sql(query, conn)

    return df

def prepare_features(df):
    df = df.copy()
    df["route_encoded"] = (df["route_code"] == "TKU-STO").astype(int)
    X = df[FEATURES].copy()
    y = df["departure_delay_min"].copy()
    return X, y

def create_models():
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=200,min_samples_leaf=5,random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=200,learning_rate=0.05,max_depth=4,random_state=42)
    }
    return models

def create_pipeline(model):
    pipeline = Pipeline([(
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        ),
        (
            "model",
            model
        )
    ])
    return pipeline

def calculate_metrics(y_true, predictions):
    from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
    rmse = np.sqrt(mean_squared_error(y_true,predictions))  
    mae = mean_absolute_error(y_true,predictions)
    r2 = r2_score(y_true,predictions)
    return {"rmse": float(rmse),"mae": float(mae),"r2": float(r2)}

def run_training():
    print("\n" + "=" * 65)
    print("WEATHER-DRIVEN FERRY DELAY PREDICTION")
    print("MODEL TRAINING")
    print("=" * 65)
    print(f"\nTraining started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("\n[1/7] Loading data...")
    df = load_data()
    print(f"Loaded {len(df)} delay records.")
    if df.empty:
        print("  No data available. Training cancelled.")
        return
    print("\n[2/7] Preparing features...")
    X, y = prepare_features(df)
    total_records = len(X)
    print(f"  Total records: {total_records}")
    print(f"  Number of features: {len(FEATURES)}")
    print("\n[2/7] Preparing features...")
    X, y = prepare_features(df)
    total_records = len(X)
    print(f"  Total records: {total_records}")
    print(f"  Number of features: {len(FEATURES)}")
    print("\n[3/7] Creating chronological training / validation / test split...")
    train_end = int(total_records * 0.70)
    validation_end = int(total_records * 0.85)
    X_train = X.iloc[:train_end].copy()
    y_train = y.iloc[:train_end].copy()
    X_validation = X.iloc[train_end:validation_end].copy()
    y_validation = y.iloc[train_end:validation_end].copy()
    X_test = X.iloc[validation_end:].copy()
    y_test = y.iloc[validation_end:].copy()
    print(f"  Training records:   {len(X_train)} ({len(X_train) / total_records * 100:.1f}%)")
    print(f"  Validation records: {len(X_validation)} ({len(X_validation) / total_records * 100:.1f}%)")
    print(f"  Test records:       {len(X_test)} ({len(X_test) / total_records * 100:.1f}%)")
    print("\n[4/7] Comparing candidate models using validation data...")
    print("\n[4/7] Comparing candidate models using validation data...")
    models = create_models()
    validation_results = {}
    best_name = None
    best_validation_rmse = float("inf")

    print("\n  Validation performance:")
    print(f"  {'Model':<25}{'RMSE':>12}{'MAE':>12}{'R²':>12}")
    print("  " + "-" * 61)

    for name, model in models.items():
        print(f"  Training {name}...")
        pipeline = create_pipeline(model)
        pipeline.fit(X_train,y_train)
        validation_predictions = pipeline.predict(X_validation)
        metrics = calculate_metrics(y_validation, validation_predictions)
        validation_results[name] = {
            "rmse": round(metrics["rmse"], 4),
            "mae": round(metrics["mae"], 4),
            "r2": round(metrics["r2"], 4)
        }

        print(f"  {name:<25}{metrics['rmse']:>12.2f}{metrics['mae']:>12.2f}{metrics['r2']:>12.3f}")

        if metrics["rmse"] < best_validation_rmse:
            best_validation_rmse = metrics["rmse"]
            best_name = name

    print("\n  Selected model:" f" {best_name}")
    print("  Selection criterion:" " Lowest validation RMSE")
    print(f"  Best validation RMSE:" f" {best_validation_rmse:.2f} minutes")

    print("\n[5/7] Retraining selected model using training + validation data...")

    X_train_validation = pd.concat([X_train,X_validation],axis=0)
    y_train_validation = pd.concat([y_train,y_validation],axis=0)
    print(f"  Combined training data: {len(X_train_validation)} records")
    selected_model = create_models()[best_name]
    final_model = create_pipeline(selected_model)
    final_model.fit(X_train_validation,y_train_validation)

    print("  Final model training completed.")

    print("\n[6/7] Evaluating on untouched test data...")

    test_predictions = final_model.predict(X_test)
    test_metrics = calculate_metrics(y_test,test_predictions)

    print("\n  FINAL TEST RESULTS")
    print("  " + "-" * 40)
    print(f"  RMSE: {test_metrics['rmse']:.2f} minutes")
    print("  " + "-" * 40)
    print(f"  MAE:  {test_metrics['mae']:.2f} minutes")
    print("  " + "-" * 40)
    print(f"  R²:   {test_metrics['r2']:.3f}")

    print("\n[7/7] Extracting feature importance...")

    importance = {}

    try:
        model = final_model.named_steps["model"]

        if hasattr(model,"feature_importances_"):
            importance = dict(zip(FEATURES,model.feature_importances_.tolist()))
            importance = dict(sorted(importance.items(),key=lambda x: x[1],reverse=True))

            print("\n  Top 5 predictive features:")

            for i, (feature,value) in enumerate(list(importance.items())[:5]):
                print(f"    {i + 1}. {feature:<25}{value:.4f}")

        elif hasattr(model,"coef_"):
            coefficients = model.coef_
            importance = dict(zip(FEATURES,coefficients.tolist()))

    except Exception as e:
        print(f"  Feature importance unavailable: {e}")
        importance = {}

    joblib.dump(final_model,MODEL_PATH)

    print(f"\n  Final model saved to:"
        f"\n  {MODEL_PATH}"
    )

    metadata = {
        "trained_at":datetime.now().isoformat(),
        "split_strategy": {
            "type":"chronological",
            "training_ratio":0.70,
            "validation_ratio":0.15,
            "test_ratio":0.15
        },

        "dataset_size":total_records,
        "training_size":len(X_train),
        "validation_size":len(X_validation),
        "test_size":len(X_test),
        "model_selection": {
            "criterion":"lowest_validation_rmse",
            "selected_model":best_name,
            "validation_results":validation_results
        },

        "final_test_results": {
            "rmse":round(test_metrics["rmse"],4),
            "mae":round(test_metrics["mae"],4),
            "r2":round(test_metrics["r2"],4)
        },
        "features":FEATURES,
        "feature_importance":importance
    }

    with open(FEATURES_PATH,"w",encoding="utf-8") as f:
        json.dump(metadata,f,indent=2)

    print(f"  Metadata saved to:\n  {FEATURES_PATH}")
    print("\n" + "=" * 65)
    print("MODEL TRAINING COMPLETE")
    print("=" * 65)
    print(f"\nSelected model: {best_name}")
    print(f"Final Test RMSE: {test_metrics['rmse']:.2f} minutes")
    print(f"Final Test MAE:  {test_metrics['mae']:.2f} minutes")
    print(f"Final Test R²:   {test_metrics['r2']:.3f}")
    print()

if __name__ == "__main__":
    run_training()
