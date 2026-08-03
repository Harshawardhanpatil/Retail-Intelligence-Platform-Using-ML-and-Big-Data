#!/usr/bin/env python3
"""
Export all Gold Delta tables to plain Parquet (and CSV) for external consumption.
"""

from pyspark.sql import SparkSession

spark = SparkSession.builder \
    .appName("Export_All_Gold") \
    .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension") \
    .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog") \
    .getOrCreate()

# Gold Delta base path
GOLD_BASE = "hdfs://retail-master:9000/retail_project/data/gold_new"
EXPORT_BASE = f"{GOLD_BASE}/export"

# All Gold Delta tables that need to be exported
tables = {
    "daily_sales_by_category":    f"{GOLD_BASE}/daily_sales_by_category",
    "order_features_for_pricing": f"{GOLD_BASE}/order_features_for_pricing",
    "ml_feature_store_v2":        f"{GOLD_BASE}/ml_feature_store_v2",
    "customer_spending_profile":  f"{GOLD_BASE}/customer_spending_profile",
    "sales_with_anomaly_flags":   f"{GOLD_BASE}/sales_with_anomaly_flags",
}

for name, path in tables.items():
    print(f"📤 Exporting {name}...")
    df = spark.read.format("delta").load(path)

    # Parquet – coalesce to a reasonable number (fast, compressed)
    parquet_path = f"{EXPORT_BASE}/parquet/{name}"
    df.coalesce(4).write.mode("overwrite") \
        .option("overwriteSchema", "true") \
        .parquet(parquet_path)
    print(f"  ✅ Parquet → {parquet_path}")

    # CSV – single file for quick preview
    csv_path = f"{EXPORT_BASE}/csv/{name}"
    df.coalesce(1).write.mode("overwrite") \
        .option("overwriteSchema", "true") \
        .option("header", "true") \
        .csv(csv_path)
    print(f"  ✅ CSV     → {csv_path}")

print("✅ All gold tables exported.")
spark.stop()
