#!/usr/bin/env python3
"""
Gold Layer ETL: Silver Delta → Business‑aggregated & ML‑ready Delta Tables.
"""

from pyspark.sql import SparkSession, functions as F, Window

SILVER_PATH = "hdfs://retail-master:9000/retail_project/data/silver"
GOLD_PATH   = "hdfs://retail-master:9000/retail_project/data/gold_new"

spark = SparkSession.builder \
    .appName("Gold_ETL") \
    .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension") \
    .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog") \
    .getOrCreate()
spark.sparkContext.setLogLevel("WARN")

print("📂 Reading Silver Delta tables...")
# Load both fact tables
fact_historical = spark.read.format("delta").load(f"{SILVER_PATH}/fact_order_items")
fact_streaming  = spark.read.format("delta").load(f"{SILVER_PATH}/fact_order_items_streaming")

# Cast streaming columns and compute missing ones to match historical schema exactly
fact_streaming = fact_streaming.select(
    F.col("order_id"),
    F.col("order_item_id").cast("int"),
    F.col("product_id"),
    F.col("seller_id"),
    F.col("customer_id"),
    F.col("order_status"),
    F.col("order_purchase_timestamp"),
    F.to_date("order_purchase_timestamp").alias("order_purchase_date"),
    F.col("order_approved_at"),
    F.col("order_delivered_carrier_date"),
    F.col("order_delivered_customer_date"),
    F.col("order_estimated_delivery_date"),
    F.col("price").cast("double"),
    F.col("freight_value").cast("double"),
    F.when(F.col("price") > 0, F.col("freight_value") / F.col("price")).otherwise(0).cast("double").alias("freight_ratio"),
    F.datediff(F.col("order_delivered_customer_date"), F.col("order_purchase_timestamp")).cast("int").alias("delivery_days"),
    F.datediff(F.col("order_delivered_customer_date"), F.col("order_estimated_delivery_date")).cast("double").alias("estimated_vs_actual_delivery"),
    F.col("product_category_name"),
    F.col("customer_unique_id")
)

fact = fact_historical.union(fact_streaming)

dim_product = spark.read.format("delta").load(f"{SILVER_PATH}/dim_product")
dim_customer = spark.read.format("delta").load(f"{SILVER_PATH}/dim_customer")
dim_seller = spark.read.format("delta").load(f"{SILVER_PATH}/dim_seller")
fact_payment = spark.read.format("delta").load(f"{SILVER_PATH}/fact_payment")

# ── 1. Daily Sales by Category ─────────────────────────────────────────────
print("📊 Building gold.daily_sales_by_category...")
daily_sales = fact.filter(F.col("order_status").isin("delivered", "shipped", "invoiced", "processing", "approved")) \
    .join(dim_product.select("product_id", "category_english"), "product_id", "left") \
    .groupBy(F.col("order_purchase_date").alias("sale_date"), "category_english") \
    .agg(
        F.countDistinct("order_id").alias("num_orders"),
        F.sum("price").alias("total_revenue"),
        F.sum("freight_value").alias("total_freight"),
        F.avg("delivery_days").alias("avg_delivery_days"),
        F.avg("estimated_vs_actual_delivery").alias("avg_estimated_vs_actual")
    )

daily_sales.write.mode("overwrite").format("delta").option("overwriteSchema", "true") \
    .partitionBy("sale_date").save(f"{GOLD_PATH}/daily_sales_by_category")

'''
# ── 2. Order Features for Pricing (LightGBM) ───────────────────────────────

print("💲 Building gold.order_features_for_pricing...")
# We need one row per order item with price, freight, and item attributes.
pricing_features = fact.join(dim_product.select(
        "product_id", "product_weight_g", "product_length_cm", "product_height_cm", "product_width_cm"
    ), "product_id", "left") \
    .join(dim_customer.select("customer_id", "customer_state"), "customer_id", "left") \
    .withColumn("order_hour", F.hour("order_purchase_timestamp")) \
    .withColumn("order_dayofweek", F.dayofweek("order_purchase_timestamp")) \
    .select(
        "order_id", "product_id", "price", "freight_value", "freight_ratio",
        "delivery_days", "estimated_vs_actual_delivery",
        "product_weight_g", "product_length_cm", "product_height_cm", "product_width_cm",
        "customer_state", "order_hour", "order_dayofweek"
    )
pricing_features.write.mode("overwrite").format("delta").option("overwriteSchema", "true") \
    .save(f"{GOLD_PATH}/order_features_for_pricing")
'''
# ── 3. ML Feature Store V2 (Shipment Delay Prediction) ───────────────────
print("🚚 Building gold.ml_feature_store_v2...")
# Filter only delivered orders with valid target
base = fact.filter(
    (F.col("order_status") == "delivered") &
    F.col("order_delivered_customer_date").isNotNull()
)

# Join dimensions
ml_features = base.join(dim_product.select(
        "product_id", "product_weight_g", "product_length_cm", "product_height_cm",
        "product_width_cm", "product_photos_qty", "product_name_lenght",
        "product_description_lenght"
    ), "product_id", "left") \
    .join(dim_customer.select("customer_id", "customer_state", "customer_city"), "customer_id", "left") \
    .join(dim_seller.select("seller_id", "seller_state", "seller_city"), "seller_id", "left") \
    .join(fact_payment.select("order_id", "primary_payment_type", "max_installments", "total_payment"),
          "order_id", "left")

# Compute interaction features and additional columns
# total_items_in_order per order
order_items_count = base.groupBy("order_id").agg(F.count("order_item_id").alias("total_items_in_order"))

ml_features = ml_features.join(order_items_count, "order_id", "left")

ml_features = ml_features.withColumn("estimated_delivery_days",
    F.datediff(F.col("order_estimated_delivery_date"), F.col("order_purchase_timestamp"))) \
    .withColumn("purchase_month", F.month("order_purchase_timestamp")) \
    .withColumn("purchase_day", F.dayofmonth("order_purchase_timestamp")) \
    .withColumn("purchase_weekday", F.dayofweek("order_purchase_timestamp")) \
    .withColumn("purchase_hour", F.hour("order_purchase_timestamp")) \
    .withColumn("is_weekend_order",
        F.when(F.dayofweek("order_purchase_timestamp").isin(1, 7), 1).otherwise(0)) \
    .withColumn("product_volume",
        F.col("product_length_cm") * F.col("product_height_cm") * F.col("product_width_cm")) \
    .withColumn("is_same_state",
        (F.col("customer_state") == F.col("seller_state")).cast("int")) \
    .withColumn("price_per_item", F.col("price")) \
    .withColumn("freight_per_item", F.col("freight_value")) \
    .withColumn("total_order_value", F.col("price") * F.col("total_items_in_order")) \
    .withColumn("freight_price_ratio", F.col("freight_ratio")) \
    .withColumn("weight_per_item", F.col("product_weight_g")) \
    .withColumn("delay_vs_estimate_days", F.col("estimated_vs_actual_delivery"))

# Select exactly the requested columns (target included)
ml_feature_store = ml_features.select(
    "estimated_delivery_days", "purchase_month", "purchase_day",
    "purchase_weekday", "purchase_hour", "is_weekend_order",
    "product_weight_g", "product_length_cm", "product_width_cm",
    "product_height_cm", "product_volume", "product_photos_qty",
    "product_name_lenght", "product_description_lenght",
    "customer_state", "customer_city",
    "seller_state", "seller_city",
    "is_same_state",
    "price_per_item", "freight_per_item", "total_items_in_order",
    "primary_payment_type", "max_installments", "total_payment",
    "total_order_value", "freight_price_ratio", "weight_per_item",
    "delay_vs_estimate_days"  # target
)

ml_feature_store.write.mode("overwrite").format("delta").option("overwriteSchema", "true") \
    .partitionBy("purchase_month").save(f"{GOLD_PATH}/ml_feature_store_v2")

'''
# ── 4. Customer Spending Profile ───────────────────────────────────────────
print("👤 Building gold.customer_spending_profile...")
# Join fact with dim_customer to get customer_state
fact_with_cust = fact.join(dim_customer.select("customer_id", "customer_state"), "customer_id", "left")
cust_profile = fact_with_cust.groupBy("customer_unique_id").agg(
    F.avg("price").alias("avg_order_value"),
    F.stddev("price").alias("std_order_value"),
    F.countDistinct("order_id").alias("total_orders"),
    F.max("order_purchase_timestamp").alias("last_order_date"),
    F.last("customer_state").alias("last_state")
)
cust_profile.write.mode("overwrite").format("delta").option("overwriteSchema", "true") \
    .save(f"{GOLD_PATH}/customer_spending_profile")
'''

# ── 5. Sales with Anomaly Flags (if anomalies exist) ───────────────────────
try:
    anomalies = spark.read.format("delta").load(f"{SILVER_PATH}/anomalies")
    print("🔴 Found silver.anomalies, building gold.sales_with_anomaly_flags...")
    # Anomalies table must have order_id and order_purchase_date (or can join with fact)
    anom_orders = anomalies.select("order_id").distinct()
    anom_count = fact.join(anom_orders, "order_id", "left") \
        .withColumn("is_anomaly", F.when(F.col("order_id").isNotNull(), 1).otherwise(0)) \
        .groupBy(F.col("order_purchase_date").alias("sale_date")) \
        .agg(F.count("is_anomaly").alias("anomaly_count"),
             F.avg("is_anomaly").alias("anomaly_rate"))
    # Join with daily_sales to enrich
    sales_with_anom = daily_sales.join(anom_count, "sale_date", "left") \
        .na.fill(0, ["anomaly_count", "anomaly_rate"])
    sales_with_anom.write.mode("overwrite").format("delta").option("overwriteSchema", "true") \
        .partitionBy("sale_date").save(f"{GOLD_PATH}/sales_with_anomaly_flags")
except Exception as e:
    print("ℹ️ No silver.anomalies table found – skipping sales_with_anomaly_flags.")

print("✅ Gold layer built successfully.")
spark.stop()
