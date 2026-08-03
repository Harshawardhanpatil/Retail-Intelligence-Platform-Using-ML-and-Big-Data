#!/usr/bin/env python3
"""Load customer spending profile into Redis for streaming amount anomaly."""

from pyspark.sql import SparkSession
import redis

GOLD_PROFILE = "hdfs://retail-master:9000/retail_project/data/gold_new/customer_spending_profile"
REDIS_HOST   = "localhost"
REDIS_PORT   = 6379

spark = SparkSession.builder \
    .appName("Upload_Profile_To_Redis") \
    .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension") \
    .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog") \
    .config("spark.jars.packages", "io.delta:delta-spark_2.12:3.2.0") \
    .master("local[*]") \
    .getOrCreate()

r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=True)

print("📊 Reading customer spending profile from Delta...")
df = spark.read.format("delta").load(GOLD_PROFILE) \
    .select("customer_unique_id", "avg_order_value", "std_order_value")

# Convert to Pandas (the profile is ~735k rows, fits in memory)
pdf = df.toPandas()

print(f"Uploading {len(pdf)} customer profiles to Redis...")
for _, row in pdf.iterrows():
    uid = row["customer_unique_id"]
    avg = row["avg_order_value"]
    std = row["std_order_value"]
    if avg is not None and std is not None:
        r.hset(f"cust_profile:{uid}", mapping={"avg": avg, "std": std})

print("✅ Customer profiles uploaded to Redis.")
spark.stop()
