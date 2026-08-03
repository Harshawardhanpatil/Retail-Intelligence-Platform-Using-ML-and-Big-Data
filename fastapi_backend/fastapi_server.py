#!/usr/bin/env python3
"""
FastAPI backend for the Retail Intelligence Platform.
Serves gold Delta tables, Redis live data, the demand forecast,
and a shipment delay prediction model.
Uses the system Spark installation for large tables; pandas for small ones.
"""

import sys, os

# ----------------------------------------------------------------------
# Use system Spark (no pip pyspark required)
# ----------------------------------------------------------------------
SPARK_HOME = "/opt/spark"
sys.path.insert(0, os.path.join(SPARK_HOME, "python"))
sys.path.insert(0, os.path.join(SPARK_HOME, "python", "lib", "pyspark.zip"))
sys.path.insert(0, os.path.join(SPARK_HOME, "python", "lib", "py4j-0.10.9.7-src.zip"))

os.environ["HADOOP_CONF_DIR"] = "/opt/hadoop/etc/hadoop"
os.environ["SPARK_HOME"]      = SPARK_HOME

from fastapi import FastAPI, Query
from fastapi.responses import JSONResponse
from pyspark.sql import SparkSession
import redis, json, joblib, numpy as np, pandas as pd
from datetime import datetime, timedelta

# ----------------------------------------------------------------------
# CONFIGURATION
# ----------------------------------------------------------------------
GOLD_BASE      = "hdfs://retail-master:9000/retail_project/data/gold_new"
REDIS_HOST     = "localhost"
REDIS_PORT     = 6379

# Path to the forecast file (local file)
FORECAST_PATH  = "/home/master/retail-intelligence-platform/data/forecast_weekly_demand.parquet"

# ----------------------------------------------------------------------
# INIT SPARK (lazy)
# ----------------------------------------------------------------------
spark = None

def get_spark():
    global spark
    if spark is None:
        spark = SparkSession.builder \
            .appName("FastAPI_Backend") \
            .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension") \
            .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog") \
            .config("spark.jars.packages", "io.delta:delta-spark_2.12:3.2.0") \
            .config("spark.driver.memory", "2g") \
            .master("local[*]") \
            .getOrCreate()
        spark.sparkContext.setLogLevel("WARN")
    return spark

# ----------------------------------------------------------------------
# REDIS CLIENT
# ----------------------------------------------------------------------
r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=True)

# ----------------------------------------------------------------------
# LOAD SHIPMENT DELAY MODEL & PREPROCESSORS (once at startup)
# ----------------------------------------------------------------------
MODEL_DIR = "/home/master/retail-intelligence-platform/data"
try:
    delay_model = joblib.load(f"{MODEL_DIR}/model_gradient_boosting.pkl")
    ordinal_enc = joblib.load(f"{MODEL_DIR}/ordinal_encoder.pkl")
    freq_encodings = joblib.load(f"{MODEL_DIR}/frequency_encodings.pkl")
    imputer = joblib.load(f"{MODEL_DIR}/simple_imputer.pkl")
    MODEL_LOADED = True
except Exception as e:
    print(f"⚠️ Could not load shipment delay model: {e}")
    MODEL_LOADED = False

# ----------------------------------------------------------------------
# FASTAPI APP
# ----------------------------------------------------------------------
app = FastAPI(title="Retail Intelligence Platform API")

@app.on_event("shutdown")
def shutdown_spark():
    global spark
    if spark:
        spark.stop()

# ----------------------------------------------------------------------
# ENDPOINT 1: Sales Overview
# ----------------------------------------------------------------------
@app.get("/api/sales/overview")
def sales_overview(category: str = None, days: int = None,
                   start_date: str = None, end_date: str = None):
    """Return daily sales data filtered by date range or last N days."""
    s = get_spark()
    df = s.read.format("delta").load(f"{GOLD_BASE}/daily_sales_by_category")

    if start_date and end_date:
        pass
    elif days is not None:
        max_date = df.agg({"sale_date": "max"}).collect()[0][0]
        start_date = (max_date - timedelta(days=days)).strftime("%Y-%m-%d")
        end_date   = max_date.strftime("%Y-%m-%d")
    else:
        max_date = df.agg({"sale_date": "max"}).collect()[0][0]
        start_date = (max_date - timedelta(days=30)).strftime("%Y-%m-%d")
        end_date   = max_date.strftime("%Y-%m-%d")

    recent = df.filter(
        (df.sale_date >= start_date) & (df.sale_date <= end_date)
    )
    if category:
        recent = recent.filter(df.category_english == category)

    result = recent.groupBy("sale_date") \
                  .agg({"total_revenue": "sum", "num_orders": "sum"}) \
                  .orderBy("sale_date") \
                  .toPandas()
    result["sale_date"] = result["sale_date"].astype(str)
    return JSONResponse(content=result.to_dict(orient="records"))

# ----------------------------------------------------------------------
# ENDPOINT 2: Demand Forecast
# ----------------------------------------------------------------------
@app.get("/api/forecast/demand")
def demand_forecast(category: str = None):
    """Return the 12‑week demand forecast, optionally filtered by category."""
    if not os.path.exists(FORECAST_PATH):
        return JSONResponse(content={"error": "Forecast file not found."}, status_code=404)
    try:
        df = pd.read_parquet(FORECAST_PATH)
    except Exception as e:
        return JSONResponse(content={"error": f"Failed to read forecast: {str(e)}"}, status_code=500)

    df = df.rename(columns={
        "Category": "category_english",
        "Forecast_Week": "ds",
        "Predicted_Quantity": "yhat",
        "lower_bound": "yhat_lower",
        "upper_bound": "yhat_upper"
    })
    if category:
        df = df[df["category_english"] == category]
    if "ds" in df.columns:
        df["ds"] = df["ds"].astype(str)
    df = df.sort_values("ds")
    return JSONResponse(content=df.to_dict(orient="records"))

# ----------------------------------------------------------------------
# ENDPOINT 3: Live Alerts
# ----------------------------------------------------------------------
@app.get("/api/alerts")
def live_alerts(limit: int = 20):
    """Return the most recent anomaly alerts."""
    alerts = r.lrange("recent_anomalies", 0, limit - 1)
    parsed = [json.loads(a) for a in alerts]
    return JSONResponse(content=parsed)

# ----------------------------------------------------------------------
# ENDPOINT 4: Real‑time Aggregates
# ----------------------------------------------------------------------
@app.get("/api/aggregates")
def realtime_aggregates():
    """Return today's order count and revenue."""
    today = datetime.now().strftime("%Y-%m-%d")
    count = r.hget("stream_aggregates", f"orders:{today}") or 0
    revenue = r.hget("stream_aggregates", f"revenue:{today}") or 0
    return JSONResponse(content={
        "date": today,
        "total_orders": int(count),
        "total_revenue": float(revenue)
    })

# ----------------------------------------------------------------------
# ENDPOINT 5: Shipment Delay Prediction
# ----------------------------------------------------------------------
@app.get("/api/predict/delay")
def predict_delay(
    estimated_delivery_days: int = 10,
    product_weight_g: int = 500,
    is_weekend_order: int = 0,
    seller_state: str = "SP",
    customer_state: str = "MG",
    total_items_in_order: int = 1,
    purchase_month: int = 7,
    purchase_weekday: int = 3,
    purchase_hour: int = 14
):
    """Predict shipment delay using the trained Gradient Boosting model."""
    if not MODEL_LOADED:
        return JSONResponse(content={"error": "Shipment delay model not loaded."}, status_code=500)

    raw = {
        "is_same_state": 1 if seller_state == customer_state else 0,
        "customer_state": customer_state,
        "seller_state": seller_state,
        "customer_city": "unknown",
        "seller_city": "unknown",
        "product_weight_g": product_weight_g,
        "weight_per_item": product_weight_g / max(total_items_in_order, 1),
        "product_volume": 3000,
        "freight_per_item": 15.0,
        "freight_price_ratio": 0.15,
        "estimated_delivery_days": estimated_delivery_days,
        "purchase_month": purchase_month,
        "is_weekend_order": is_weekend_order,
        "purchase_weekday": purchase_weekday,
        "purchase_hour": purchase_hour,
        "total_items_in_order": total_items_in_order,
        "route": f"{seller_state}_{customer_state}"           # <-- route last, as training
    }

    df = pd.DataFrame([raw])

    for col in ["customer_city", "seller_city", "route"]:
        freq = freq_encodings.get(col, {})
        df[col] = df[col].map(freq).fillna(0)

    try:
        df[["customer_state", "seller_state"]] = ordinal_enc.transform(df[["customer_state", "seller_state"]])
    except:
        df[["customer_state", "seller_state"]] = -1

    # Feature order exactly matches training (route is last)
    feature_order = [
        "is_same_state", "customer_state", "seller_state",
        "customer_city", "seller_city", "product_weight_g",
        "weight_per_item", "product_volume", "freight_per_item",
        "freight_price_ratio", "estimated_delivery_days",
        "purchase_month", "is_weekend_order", "purchase_weekday",
        "purchase_hour", "total_items_in_order", "route"
    ]

    X = df[feature_order].values.astype(np.float32)

    # The imputer expects the exact same column names and order as fit
    X_df = pd.DataFrame(X, columns=feature_order)
    X_imputed = imputer.transform(X_df)

    pred_days = float(delay_model.predict(X_imputed)[0])

    if pred_days <= -5:
        status = "Early Delivery"
    elif pred_days <= 0:
        status = "Near Schedule"
    elif pred_days <= 2:
        status = "Slight Delay"
    else:
        status = "High Delay Risk"

    return JSONResponse(content={
        "predicted_delay_days": round(pred_days, 2),
        "status": status
    })

# ----------------------------------------------------------------------
# HEALTH CHECK
# ----------------------------------------------------------------------
@app.get("/api/health")
def health():
    return {"status": "ok", "timestamp": datetime.now().isoformat()}
