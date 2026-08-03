#!/usr/bin/env python3
"""
Real‑time streaming pipeline – Rule‑Based Anomaly Detection (6 types incl. amount via Redis).
Writes clean orders to silver/fact_order_items_streaming, alerts to Redis.
"""

from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import StructType, StructField, StringType, DoubleType, IntegerType, ArrayType
import redis, json
from datetime import datetime

# ----------------------------------------------------------------------
# CONFIGURATION (cluster production)
# ----------------------------------------------------------------------
KAFKA_BOOTSTRAP = "localhost:9092"
TOPIC_STREAM    = "olist_orders_stream"

SILVER_PATH     = "hdfs://retail-master:9000/retail_project/data/silver"
GOLD_PATH       = "hdfs://retail-master:9000/retail_project/data/gold_new"

REDIS_HOST      = "localhost"
REDIS_PORT      = 6379
REDIS_ALERT_KEY = "recent_anomalies"
REDIS_AGG_KEY   = "stream_aggregates"

GEO_TIME_HOURS           = 4
VELOCITY_LIMIT           = 5
FIRST_ORDER_HIGH_VALUE   = 1000
OFF_HOURS_START          = 1
OFF_HOURS_END            = 5
OFF_HOURS_HIGH_VALUE     = 1000

FAR_PAIRS = {("SP","AM"),("SP","PA"),("RJ","AM"),("MG","AC"),("SP","RR"),("PR","AP"),("RS","AM"),("SP","AC")}

# ----------------------------------------------------------------------
# INIT SPARK
# ----------------------------------------------------------------------
spark = SparkSession.builder \
    .appName("Streaming_Pipeline_Rules") \
    .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension") \
    .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog") \
    .getOrCreate()
spark.sparkContext.setLogLevel("WARN")

# ----------------------------------------------------------------------
# JSON SCHEMA
# ----------------------------------------------------------------------
items_schema = ArrayType(StructType([
    StructField("order_item_id", IntegerType()),
    StructField("product_id", StringType()),
    StructField("seller_id", StringType()),
    StructField("price", DoubleType()),
    StructField("freight_value", DoubleType()),
    StructField("product_category", StringType())
]))

order_schema = StructType([
    StructField("order_id", StringType()),
    StructField("customer_id", StringType()),
    StructField("customer_unique_id", StringType()),
    StructField("customer_state", StringType()),
    StructField("customer_city", StringType()),
    StructField("order_status", StringType()),
    StructField("order_purchase_timestamp", StringType()),
    StructField("order_approved_at", StringType()),
    StructField("order_delivered_carrier_date", StringType()),
    StructField("order_delivered_customer_date", StringType()),
    StructField("order_estimated_delivery_date", StringType()),
    StructField("items", items_schema),
    StructField("payment_type", StringType()),
    StructField("payment_installments", IntegerType()),
    StructField("total_payment_value", DoubleType()),
    StructField("injected_anomaly", StructType([
        StructField("amount_anomaly", StringType()),
        StructField("geo_anomaly", StringType())
    ]))
])

# ----------------------------------------------------------------------
# PROCESS EACH MICRO-BATCH
# ----------------------------------------------------------------------
def process_batch(df, epoch_id):
    r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=True)
    if df.isEmpty():
        return

    parsed = df.select(F.from_json(F.col("value").cast("string"), order_schema).alias("data")).select("data.*")
    valid = parsed.filter(F.col("order_id").isNotNull() & F.col("customer_id").isNotNull())
    if valid.isEmpty():
        return

    valid = valid.withColumn("items_count", F.size("items")) \
                 .withColumn("first_item_price", F.col("items")[0]["price"]) \
                 .withColumn("first_item_freight", F.col("items")[0]["freight_value"]) \
                 .withColumn("purchase_hour", F.hour(F.to_timestamp("order_purchase_timestamp", "dd-MM-yyyy HH:mm")))

    off_hours_cond = (
        (F.col("purchase_hour") >= OFF_HOURS_START) &
        (F.col("purchase_hour") < OFF_HOURS_END) &
        (F.col("total_payment_value") > OFF_HOURS_HIGH_VALUE)
    )
    valid = valid.withColumn("is_off_hours", F.when(off_hours_cond, True).otherwise(False))

    # Per-row checks via Redis (amount, geo, velocity, first‑order, freight)
    rows = valid.select("order_id", "customer_unique_id", "customer_state",
                         "order_purchase_timestamp", "first_item_freight", "total_payment_value").collect()

    anomaly_alerts = 0
    for row in rows:
        cust_id = row["customer_unique_id"]
        state = row["customer_state"]
        ts_str = row["order_purchase_timestamp"]
        first_freight = row["first_item_freight"]
        total_val = row["total_payment_value"]
        try:
            ts = datetime.strptime(ts_str, "%d-%m-%Y %H:%M")
        except:
            continue

        # --- Amount anomaly (Redis‑based) ---
        profile = r.hgetall(f"cust_profile:{cust_id}")
        if profile and "avg" in profile and "std" in profile:
            avg = float(profile["avg"])
            std = float(profile["std"])
            if std > 0 and total_val > avg + 3 * std:
                r.lpush(REDIS_ALERT_KEY, json.dumps({
                    "order_id": row["order_id"], "type": "amount", "score": (total_val - avg) / std,
                    "details": f"Value {total_val} exceeds avg+3*std (avg={avg:.2f}, std={std:.2f})"
                }))
                anomaly_alerts += 1

        # Geo-velocity
        last_state = r.hget(f"cust:{cust_id}", "last_state")
        last_time_str = r.hget(f"cust:{cust_id}", "last_purchase_ts")
        if last_state and last_time_str:
            try:
                last_ts = datetime.strptime(last_time_str, "%Y-%m-%d %H:%M:%S")
                diff_hours = (ts - last_ts).total_seconds() / 3600.0
                if diff_hours < GEO_TIME_HOURS and state != last_state and ((state, last_state) in FAR_PAIRS or (last_state, state) in FAR_PAIRS):
                    r.lpush(REDIS_ALERT_KEY, json.dumps({
                        "order_id": row["order_id"], "type": "geo_velocity", "score": 1.0,
                        "details": f"State jump {last_state}->{state} in {diff_hours:.1f}h"
                    }))
                    anomaly_alerts += 1
            except:
                pass
        r.hset(f"cust:{cust_id}", mapping={"last_state": state, "last_purchase_ts": ts.strftime("%Y-%m-%d %H:%M:%S")})

        # First order high value
        if not r.sismember("cust_seen", cust_id):
            if total_val > FIRST_ORDER_HIGH_VALUE:
                r.lpush(REDIS_ALERT_KEY, json.dumps({
                    "order_id": row["order_id"], "type": "first_order_high_value", "score": 1.0,
                    "details": f"First order value {total_val} exceeds {FIRST_ORDER_HIGH_VALUE}"
                }))
                anomaly_alerts += 1
            r.sadd("cust_seen", cust_id)

        # Velocity check
        order_count = r.incr(f"cust:{cust_id}:order_count")
        r.expire(f"cust:{cust_id}:order_count", 3600)
        if order_count > VELOCITY_LIMIT:
            r.lpush(REDIS_ALERT_KEY, json.dumps({
                "order_id": row["order_id"], "type": "velocity", "score": 1.0,
                "details": f"{order_count} orders in 1 hour"
            }))
            anomaly_alerts += 1

        # Freight mismatch
        if first_freight > 100:
            r.lpush(REDIS_ALERT_KEY, json.dumps({
                "order_id": row["order_id"], "type": "freight_mismatch", "score": 1.0,
                "details": f"Freight {first_freight} unusually high"
            }))
            anomaly_alerts += 1

    # Off-hours anomalies
    df_alerts = valid.filter(F.col("is_off_hours") == True).collect()
    for row in df_alerts:
        r.lpush(REDIS_ALERT_KEY, json.dumps({
            "order_id": row["order_id"], "type": "off_hours", "score": 1.0,
            "details": f"Order at {row['purchase_hour']}h value {row['total_payment_value']}"
        }))
        anomaly_alerts += 1

    r.ltrim(REDIS_ALERT_KEY, 0, 99)
    if anomaly_alerts > 0:
        print(f"  🚨 Batch {epoch_id}: {anomaly_alerts} anomalies pushed to Redis")

    # Write clean orders to Delta
    fact_rows = valid.withColumn("item", F.explode("items")) \
        .select(
            F.col("order_id"),
            F.col("item.order_item_id").cast("int").alias("order_item_id"),
            F.col("item.product_id").alias("product_id"),
            F.col("item.seller_id").alias("seller_id"),
            F.col("customer_id"),
            F.col("order_status"),
            F.to_timestamp("order_purchase_timestamp", "dd-MM-yyyy HH:mm").alias("order_purchase_timestamp"),
            F.to_timestamp("order_approved_at", "dd-MM-yyyy HH:mm").alias("order_approved_at"),
            F.to_timestamp("order_delivered_carrier_date", "dd-MM-yyyy HH:mm").alias("order_delivered_carrier_date"),
            F.to_timestamp("order_delivered_customer_date", "dd-MM-yyyy HH:mm").alias("order_delivered_customer_date"),
            F.to_timestamp("order_estimated_delivery_date", "dd-MM-yyyy HH:mm").alias("order_estimated_delivery_date"),
            F.col("item.price").cast("double").alias("price"),
            F.col("item.freight_value").cast("double").alias("freight_value"),
            F.col("item.product_category").alias("product_category_name"),
            F.col("customer_unique_id")
        )
    fact_rows.write.format("delta").mode("append") \
        .option("overwriteSchema", "true") \
        .save(f"{SILVER_PATH}/fact_order_items_streaming")

    agg = fact_rows.agg(
        F.sum(F.col("price") + F.col("freight_value")).alias("revenue"),
        F.count("*").alias("cnt")
    ).collect()[0]
    today_str = datetime.now().strftime("%Y-%m-%d")
    r.hincrbyfloat(REDIS_AGG_KEY, f"revenue:{today_str}", float(agg["revenue"] or 0))
    r.hincrby(REDIS_AGG_KEY, f"orders:{today_str}", int(agg["cnt"]))

# ----------------------------------------------------------------------
# START STREAMING
# ----------------------------------------------------------------------
df_kafka = spark.readStream \
    .format("kafka") \
    .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP) \
    .option("subscribe", TOPIC_STREAM) \
    .option("startingOffsets", "latest") \
    .option("failOnDataLoss", "false") \
    .load()

query = df_kafka.writeStream \
    .foreachBatch(process_batch) \
    .outputMode("append") \
    .trigger(processingTime="10 seconds") \
    .option("checkpointLocation", "/tmp/spark_checkpoint/streaming_rules_v2") \
    .start()

print("✅ Real‑time streaming pipeline (Redis‑based amount anomaly) started. Waiting for orders...")
query.awaitTermination()
