#!/usr/bin/env python3
"""
Generate demand forecast using the trained XGBoost model.
Reads the gold Delta table directly via Spark – no manual export needed.
"""

import sys, os
import pandas as pd
import numpy as np
import joblib

# ----------------------------------------------------------------------
# 1. Initialise Spark to read the gold Delta table
# ----------------------------------------------------------------------
from pyspark.sql import SparkSession

spark = SparkSession.builder \
    .appName("XGBoost_Forecast_Generator") \
    .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension") \
    .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog") \
    .config("spark.jars.packages", "io.delta:delta-spark_2.12:3.2.0") \
    .config("spark.driver.memory", "2g") \
    .master("local[*]") \
    .getOrCreate()
spark.sparkContext.setLogLevel("WARN")

GOLD_DELTA_PATH = "hdfs://retail-master:9000/retail_project/data/gold_new/daily_sales_by_category"
MODEL_PATH      = "/home/master/retail-intelligence-platform/data/xgboost.pkl"
OUTPUT_PATH     = "/home/master/retail-intelligence-platform/data/forecast_weekly_demand.parquet"

print("📂 Reading daily_sales_by_category from Delta...")
df_spark = spark.read.format("delta").load(GOLD_DELTA_PATH)

# The FeatureEngineering class expects columns: sale_date, category_english, num_orders, total_revenue, total_freight
# Our gold table already has those exact names, so we can simply convert to pandas.
print("   Converting to pandas...")
pdf = df_spark.toPandas()
spark.stop()   # no longer needed

# ----------------------------------------------------------------------
# 2. Feed pandas DataFrame to the member's FeatureEngineering pipeline
# ----------------------------------------------------------------------
# The FeatureEngineering class expects to be loaded with load_data(parquet_path) or load_data(csv_path).
# We'll bypass load_data and directly assign the cleaned DataFrame to self.df after basic cleaning.
# The member's clean_data() method renames columns and does basic filtering – we'll replicate that here
# so we can inject the already-loaded pandas DataFrame.

sys.path.insert(0, os.path.dirname(__file__))
from feature_engineering import FeatureEngineering

fe = FeatureEngineering()

# Perform the same cleaning that clean_data() does, but on our pandas DataFrame
df = pdf.copy()
rename_dict = {
    "sale_date": "purchase_date",
    "category_english": "product_category",
    "num_orders": "total_items_sold",
    "total_freight": "total_freight_revenue",
}
for old, new in rename_dict.items():
    if old in df.columns:
        df.rename(columns={old: new}, inplace=True)

df["purchase_date"] = pd.to_datetime(df["purchase_date"], errors="coerce")
df = df.drop_duplicates().dropna(subset=["purchase_date"])
for c in ["total_items_sold", "total_revenue", "total_freight_revenue"]:
    if c in df.columns:
        df[c] = df[c].fillna(0)
df = df[(df["total_items_sold"] >= 0) & (df["total_revenue"] >= 0)]
df = df.sort_values(["purchase_date", "product_category"]).reset_index(drop=True)

fe.df = df   # inject cleaned daily data

print("🔧 Creating weekly features...")
fe.create_weekly_features()

# ----------------------------------------------------------------------
# 3. Load XGBoost model & generate 12‑week forecast
# ----------------------------------------------------------------------
print("🤖 Loading XGBoost model...")
model = joblib.load(MODEL_PATH)

print("🔮 Generating 12‑week forecast...")
forecast_df = fe.predict_next_12_weeks(model)

# ----------------------------------------------------------------------
# 4. Add confidence bounds (±20%) and rename columns
# ----------------------------------------------------------------------
forecast_df["yhat_lower"] = forecast_df["Predicted_Quantity"] * 0.8
forecast_df["yhat_upper"] = forecast_df["Predicted_Quantity"] * 1.2

forecast_df = forecast_df.rename(columns={
    "product_category":   "category_english",
    "week_start":         "ds",
    "Predicted_Quantity": "yhat"
})

output_df = forecast_df[["category_english", "ds", "yhat", "yhat_lower", "yhat_upper"]]

# ----------------------------------------------------------------------
# 5. Save
# ----------------------------------------------------------------------
output_df.to_parquet(OUTPUT_PATH, index=False)
print(f"✅ Forecast saved to {OUTPUT_PATH} with {len(output_df)} rows")
