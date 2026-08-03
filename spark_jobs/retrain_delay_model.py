#!/usr/bin/env python3
"""
Retrain the shipment‑delay GradientBoosting model on the latest gold data.
Reads the gold Delta table via the deltalake library – no Spark needed.
"""

import os, sys, joblib
import numpy as np
import pandas as pd
from deltalake import DeltaTable
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import r2_score

# ----------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------
GOLD_PATH = "/tmp/ml_feature_store_v2"
OUT_DIR   = "/home/master/retail-intelligence-platform/data"

FEATURE_COLS = [
    "is_same_state", "customer_state", "seller_state",
    "customer_city", "seller_city", "product_weight_g",
    "weight_per_item", "product_volume", "freight_per_item",
    "freight_price_ratio", "estimated_delivery_days",
    "purchase_month", "is_weekend_order", "purchase_weekday",
    "purchase_hour", "total_items_in_order"
]

TARGET_COL = "delay_vs_estimate_days"

# ----------------------------------------------------------------------
# 1. READ GOLD DELTA TABLE WITH DELTALAKE (NO SPARK)
# ----------------------------------------------------------------------
print("📂 Reading ml_feature_store_v2 from Delta (deltalake)...")
dt = DeltaTable(GOLD_PATH)
df = dt.to_pandas()

# ----------------------------------------------------------------------
# 2. DROP ROWS WITH MISSING KEY VALUES FIRST (so all DataFrames stay aligned)
# ----------------------------------------------------------------------
df = df.dropna(subset=["product_weight_g", "product_volume", TARGET_COL]).reset_index(drop=True)

# ----------------------------------------------------------------------
# 3. FEATURE ENGINEERING (mirrors member's notebook)
# ----------------------------------------------------------------------
df["route"] = df["seller_state"].astype(str) + "_" + df["customer_state"].astype(str)

# Frequency encoding for high‑cardinality columns
for col in ["customer_city", "seller_city", "route"]:
    freq = df[col].value_counts(normalize=True)
    df[col] = df[col].map(freq).fillna(0)

# Ordinal encoding for state columns
ord_enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
df[["customer_state", "seller_state"]] = ord_enc.fit_transform(
    df[["customer_state", "seller_state"]]
)

# Impute remaining missing values
imp = SimpleImputer(strategy="median")
X = df[FEATURE_COLS + ["route"]]
X_imputed = imp.fit_transform(X)
X_df = pd.DataFrame(X_imputed, columns=FEATURE_COLS + ["route"])

# Target
y = df[TARGET_COL]

# ----------------------------------------------------------------------
# 4. TRAIN / TEST SPLIT (chronological: train months 1-10, test 11-12)
# ----------------------------------------------------------------------
train_mask = df["purchase_month"].isin(range(1, 11))
test_mask  = df["purchase_month"].isin([11, 12])

X_train, y_train = X_df[train_mask], y[train_mask]
X_test, y_test   = X_df[test_mask], y[test_mask]

print(f"   Train samples: {len(X_train):,}   Test samples: {len(X_test):,}")

# ----------------------------------------------------------------------
# 5. TRAIN GRADIENT BOOSTING (same hyperparams as member's best model)
# ----------------------------------------------------------------------
model = GradientBoostingRegressor(
    n_estimators=150, learning_rate=0.1, max_depth=5, random_state=42
)
model.fit(X_train, y_train)

preds = model.predict(X_test)
r2 = r2_score(y_test, preds)
print(f"   Test R²: {r2:.4f}")

# ----------------------------------------------------------------------
# 6. RETRAIN ON FULL DATASET & SAVE
# ----------------------------------------------------------------------
print("   Retraining on full dataset...")
model.fit(X_df, y)

os.makedirs(OUT_DIR, exist_ok=True)

joblib.dump(model,    os.path.join(OUT_DIR, "model_gradient_boosting.pkl"))
joblib.dump(ord_enc,  os.path.join(OUT_DIR, "ordinal_encoder.pkl"))
joblib.dump(
    {col: df[col].value_counts(normalize=True).to_dict()
     for col in ["customer_city", "seller_city", "route"]},
    os.path.join(OUT_DIR, "frequency_encodings.pkl")
)
joblib.dump(imp,      os.path.join(OUT_DIR, "simple_imputer.pkl"))

print(f"✅ Model and preprocessors saved to {OUT_DIR}/")
