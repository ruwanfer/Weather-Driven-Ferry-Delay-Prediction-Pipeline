import json
import os

FEATURES_PATH = os.path.join("ml", "feature_importance.json")

with open(FEATURES_PATH) as f:
    meta = json.load(f)

print("=" * 55)
print("MODEL COMPARISON RESULTS")
print("=" * 55)
print(f"{'Model':<25} {'RMSE':>8} {'R2':>8}")
print("-" * 55)

for name, scores in meta["results"].items():
    best = " <-- BEST" if name == meta["best_model"] else ""
    print(f"{name:<25} {scores['rmse']:>8} {scores['r2']:>8}{best}")

print("=" * 55)
print(f"\nBest model: {meta['best_model']}")
print(f"RMSE:       {meta['rmse']} minutes")
print(f"Trained at: {meta['trained_at']}")

print("\nTop 5 Feature Importance:")
print("-" * 40)
for i, (feat, imp) in enumerate(list(meta["feature_importance"].items())[:5]):
    print(f"{i+1}. {feat:<25} {round(imp, 4)}")
print("=" * 55)