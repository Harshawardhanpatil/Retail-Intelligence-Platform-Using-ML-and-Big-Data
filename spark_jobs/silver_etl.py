#!/usr/bin/env python3
"""
Silver Layer ETL: Bronze CSV → Cleaned & Joined Delta Tables.
"""

from pyspark.sql import SparkSession, functions as F, types as T
from pyspark.sql.window import Window
import sys

BRONZE_PATH = "hdfs://retail-master:9000/retail_project/data/bronze_full"
SILVER_PATH = "hdfs://retail-master:9000/retail_project/data/silver"

spark = SparkSession.builder \
    .appName("Silver_ETL") \
    .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension") \
    .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog") \
    .getOrCreate()
spark.sparkContext.setLogLevel("WARN")

print("🔹 Reading bronze CSV files...")

# Read each CSV as a single file (header is present)
customers = spark.read.option("header", "true").csv(f"{BRONZE_PATH}/olist_customers_dataset.csv")
orders = spark.read.option("header", "true").csv(f"{BRONZE_PATH}/olist_orders_dataset.csv")
items = spark.read.option("header", "true").csv(f"{BRONZE_PATH}/olist_order_items_dataset.csv")
products = spark.read.option("header", "true").csv(f"{BRONZE_PATH}/olist_products_dataset.csv")
sellers = spark.read.option("header", "true").csv(f"{BRONZE_PATH}/olist_sellers_dataset.csv")
payments = spark.read.option("header", "true").csv(f"{BRONZE_PATH}/olist_order_payments_dataset.csv")
reviews = spark.read.option("header", "true").csv(f"{BRONZE_PATH}/olist_order_reviews_dataset.csv")
geo = spark.read.option("header", "true").csv(f"{BRONZE_PATH}/olist_geolocation_dataset.csv")
cat_trans = spark.read.option("header", "true").csv(f"{BRONZE_PATH}/product_category_name_translation.csv")

# ── 1. Dimension: Customer ─────────────────────────────────────────────────
print("👤 Building dim_customer...")
dim_customer = customers.select(
    "customer_id", "customer_unique_id", "customer_zip_code_prefix",
    "customer_city", "customer_state"
).distinct()

# ── 2. Dimension: Product (with English category name) ─────────────────────
print("📦 Building dim_product...")
dim_product = products.join(cat_trans, "product_category_name", "left") \
    .select(
        "product_id", "product_category_name",
        F.coalesce("product_category_name_english", "product_category_name").alias("category_english"),
        "product_name_lenght", "product_description_lenght", "product_photos_qty",
        "product_weight_g", "product_length_cm", "product_height_cm", "product_width_cm"
    )
# Handle missing numeric: fill with median (we'll compute later if needed; for now just cast)
for c in ["product_name_lenght", "product_description_lenght", "product_photos_qty",
          "product_weight_g", "product_length_cm", "product_height_cm", "product_width_cm"]:
    dim_product = dim_product.withColumn(c, F.col(c).cast("int"))

# ── 3. Dimension: Seller ───────────────────────────────────────────────────
print("🏪 Building dim_seller...")
dim_seller = sellers.select("seller_id", "seller_zip_code_prefix", "seller_city", "seller_state").distinct()

# ── 4. Dimension: Geolocation ──────────────────────────────────────────────
print("🌍 Building dim_geolocation...")
dim_geo = geo.select("geolocation_zip_code_prefix", "geolocation_lat", "geolocation_lng",
                      "geolocation_city", "geolocation_state").distinct()

# ── 5. Dimension: Date (from orders) ───────────────────────────────────────
print("📅 Building dim_date...")
# Extract all distinct dates from order timestamps
date_cols = ["order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date",
             "order_delivered_customer_date", "order_estimated_delivery_date"]
all_dates = None
for c in date_cols:
    dt_col = F.to_date(F.col(c), "dd-MM-yyyy HH:mm")
    if all_dates is None:
        all_dates = orders.select(dt_col.alias("date")).where(F.col("date").isNotNull())
    else:
        all_dates = all_dates.union(orders.select(dt_col.alias("date")).where(F.col("date").isNotNull()))
all_dates = all_dates.distinct()
dim_date = all_dates.select(
    F.col("date"),
    F.year("date").alias("year"),
    F.month("date").alias("month"),
    F.dayofmonth("date").alias("day"),
    F.dayofweek("date").alias("dayofweek"),
    F.date_format("date", "EEEE").alias("day_name"),
    F.weekofyear("date").alias("week_of_year"),
    F.quarter("date").alias("quarter")
)

# ── 6. Fact table: fact_order_items ────────────────────────────────────────
print("🛒 Building fact_order_items...")
# Join orders, items, and enrich with dimension keys
# Parse dates in orders
orders_parsed = orders
for col_name in date_cols:
    orders_parsed = orders_parsed.withColumn(col_name,
	F.coalesce(
            F.to_timestamp(F.col(col_name), "yyyy-MM-dd HH:mm:ss"),
            F.to_timestamp(F.col(col_name), "dd-MM-yyyy HH:mm")
        ))


# Join items with orders, products, customers, sellers
fact = items.join(orders_parsed, "order_id", "left") \
    .join(customers.select("customer_id", "customer_unique_id"), "customer_id", "left") \
    .join(products.select("product_id", "product_category_name"), "product_id", "left") \
    .join(sellers.select("seller_id"), "seller_id", "left")

# Add derived columns
fact = fact.withColumn("delivery_days",
    F.datediff(F.col("order_delivered_customer_date"), F.col("order_purchase_timestamp")))
fact = fact.withColumn("estimated_vs_actual_delivery",
    F.datediff(F.col("order_delivered_customer_date"), F.col("order_estimated_delivery_date")))
fact = fact.withColumn("freight_ratio",
    F.when(F.col("price") > 0, F.col("freight_value") / F.col("price")).otherwise(0))

# Extract date partition key from purchase timestamp
fact = fact.withColumn("order_purchase_date", F.to_date(F.col("order_purchase_timestamp")))

# Select final columns for fact table
fact_order_items = fact.select(
    "order_id", "order_item_id",
    "product_id", "seller_id", "customer_id",
    "order_status", "order_purchase_timestamp", "order_purchase_date",
    "order_approved_at", "order_delivered_carrier_date",
    "order_delivered_customer_date", "order_estimated_delivery_date",
    "price", "freight_value", "freight_ratio",
    "delivery_days", "estimated_vs_actual_delivery",
    "product_category_name", "customer_unique_id"
)

# ── 7. Aggregate payments and reviews to order level (optional) ────────────
# For silver, we can keep separate fact_payment and fact_review, but you can also join them into fact.
# We'll keep them as separate Delta tables for cleanliness.

print("💳 Building fact_payment...")
payments_agg = payments.groupBy("order_id").agg(
    F.sum("payment_value").alias("total_payment"),
    F.first("payment_type").alias("primary_payment_type"),
    F.max("payment_installments").alias("max_installments")
)

print("⭐ Building fact_review...")
# Just clean up reviews
reviews_clean = reviews.select(
    "review_id", "order_id", "review_score", "review_comment_title", "review_comment_message",
    F.to_timestamp(F.col("review_creation_date"), "dd-MM-yyyy HH:mm").alias("review_creation_date"),
    F.to_timestamp(F.col("review_answer_timestamp"), "dd-MM-yyyy HH:mm").alias("review_answer_timestamp")
)

# ── 8. Write Delta tables to HDFS ──────────────────────────────────────────
print("💾 Writing Delta tables to Silver layer...")

# Dimensions
dim_customer.write.mode("overwrite").format("delta").save(f"{SILVER_PATH}/dim_customer")
dim_product.write.mode("overwrite").format("delta").save(f"{SILVER_PATH}/dim_product")
dim_seller.write.mode("overwrite").format("delta").save(f"{SILVER_PATH}/dim_seller")
dim_geo.write.mode("overwrite").format("delta").save(f"{SILVER_PATH}/dim_geolocation")
dim_date.write.mode("overwrite").format("delta").save(f"{SILVER_PATH}/dim_date")

# Fact tables with partitioning
fact_order_items.write.mode("overwrite").format("delta") \
    .partitionBy("order_purchase_date") \
    .save(f"{SILVER_PATH}/fact_order_items")

payments_agg.write.mode("overwrite").format("delta") \
    .save(f"{SILVER_PATH}/fact_payment")

reviews_clean.write.mode("overwrite").format("delta") \
    .save(f"{SILVER_PATH}/fact_review")

print("✅ Silver layer built successfully.")
spark.stop()
