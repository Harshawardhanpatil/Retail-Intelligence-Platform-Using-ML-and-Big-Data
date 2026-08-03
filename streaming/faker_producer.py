import json
import time
import random
import uuid
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from kafka import KafkaProducer
from faker import Faker
from pathlib import Path

# ---- Configuration ----
KAFKA_BROKER = "localhost:9092"
TOPIC = "olist_orders_stream"
SLEEP_INTERVAL = 5          # seconds
ANOMALY_AMOUNT_RATE = 0.05
ANOMALY_GEO_RATE = 0.05
REPEAT_CUSTOMER_RATE = 0.50    # 50% chance to use an existing customer

# Paths to reference CSVs (download from HDFS first)
REF_DIR = Path("/home/master/retail-intelligence-platform/augmented_bronze")
PRODUCTS_CSV = REF_DIR / "olist_products_dataset.csv"
SELLERS_CSV  = REF_DIR / "olist_sellers_dataset.csv"
CUSTOMERS_CSV = REF_DIR / "olist_customers_dataset.csv"

# ---- Load Reference Data ----
print("Loading reference data...")
products = pd.read_csv(PRODUCTS_CSV)
sellers = pd.read_csv(SELLERS_CSV)
customers = pd.read_csv(CUSTOMERS_CSV)

# Valid ID pools
product_ids = products['product_id'].tolist()
seller_ids = sellers['seller_id'].tolist()
existing_customer_unique_ids = customers['customer_unique_id'].unique().tolist()

# State distribution (from customers)
state_freq = customers['customer_state'].value_counts(normalize=True)
states = state_freq.index.tolist()
state_weights = state_freq.values.tolist()

# Category distribution (from products)
category_freq = products['product_category_name'].value_counts(normalize=True)
categories = category_freq.index.tolist()
cat_weights = category_freq.values.tolist()

# Far state pairs for geo anomaly (keep as fallback)
FAR_STATE_PAIRS = [("SP","AM"),("SP","PA"),("RJ","AM"),("MG","AC"),
                   ("SP","RR"),("PR","AP"),("RS","AM"),("SP","AC")]

fake = Faker('pt_BR')
print("Reference data loaded successfully.")

# ---- Kafka Producer ----
producer = KafkaProducer(
    bootstrap_servers=KAFKA_BROKER,
    value_serializer=lambda v: json.dumps(v).encode('utf-8')
)

# State tracking for geo anomaly
cust_last_state = {}
cust_last_time = {}

print(f"Starting producer → {KAFKA_BROKER}, topic '{TOPIC}'")

while True:
    try:
        # Customer: repeat or new
        if random.random() < REPEAT_CUSTOMER_RATE and existing_customer_unique_ids:
            customer_unique_id = random.choice(existing_customer_unique_ids)
            # Fetch the customer's original state (simplified: use random state for demo)
            state = random.choices(states, weights=state_weights, k=1)[0]
        else:
            customer_unique_id = uuid.uuid4().hex[:32]
            state = random.choices(states, weights=state_weights, k=1)[0]
        customer_id = uuid.uuid4().hex[:32]
        city = fake.city().lower()

        # Order metadata
        order_id = uuid.uuid4().hex[:32]
        status = random.choices(
            ["delivered","shipped","canceled","invoiced"],
            weights=[0.7,0.15,0.1,0.05]
        )[0]

        purchase_ts = datetime.utcnow() - timedelta(days=random.randint(0,2))
        approved_ts = purchase_ts + timedelta(hours=random.randint(1,12))
        carrier_ts = approved_ts + timedelta(days=random.randint(1,3))
        delivered_ts = carrier_ts + timedelta(days=random.randint(2,15))
        estimated_ts = purchase_ts + timedelta(days=random.randint(7,25))

        # Items (use real product & seller IDs)
        num_items = random.choices([1,2,3], weights=[0.7,0.2,0.1])[0]
        items = []
        for i in range(num_items):
            product_id = random.choice(product_ids)
            seller_id = random.choice(seller_ids)
            cat = random.choices(categories, weights=cat_weights, k=1)[0]
            price = round(max(5.0, np.random.lognormal(mean=4.0, sigma=1.2)), 2)
            freight = round(np.random.uniform(5,30), 2)
            items.append({
                "order_item_id": i+1,
                "product_id": product_id,
                "seller_id": seller_id,
                "price": price,
                "freight_value": freight,
                "product_category": cat
            })

        total_value = sum(i["price"]+i["freight_value"] for i in items)

        # Amount anomaly injection
        if random.random() < ANOMALY_AMOUNT_RATE:
            items[0]["price"] = round(np.random.uniform(5000, 20000), 2)
            total_value = sum(i["price"]+i["freight_value"] for i in items)

        # Geo-velocity anomaly injection
        is_geo_anomaly = False
        if random.random() < ANOMALY_GEO_RATE and customer_unique_id in cust_last_state:
            last_state = cust_last_state[customer_unique_id]
            far_options = [pair[1] for pair in FAR_STATE_PAIRS if pair[0]==last_state]
            if not far_options:
                far_options = [pair[0] for pair in FAR_STATE_PAIRS if pair[1]==last_state]
            if far_options:
                state = random.choice(far_options)
                is_geo_anomaly = True

        # Update tracking
        cust_last_state[customer_unique_id] = state
        cust_last_time[customer_unique_id] = purchase_ts

        order = {
            "order_id": order_id,
            "customer_id": customer_id,
            "customer_unique_id": customer_unique_id,
            "customer_state": state,
            "customer_city": city,
            "order_status": status,
            "order_purchase_timestamp": purchase_ts.strftime("%d-%m-%Y %H:%M"),
            "order_approved_at": approved_ts.strftime("%d-%m-%Y %H:%M") if status != "canceled" else "",
            "order_delivered_carrier_date": carrier_ts.strftime("%d-%m-%Y %H:%M") if status == "delivered" else "",
            "order_delivered_customer_date": delivered_ts.strftime("%d-%m-%Y %H:%M") if status == "delivered" else "",
            "order_estimated_delivery_date": estimated_ts.strftime("%d-%m-%Y %H:%M"),
            "items": items,
            "payment_type": random.choice(["credit_card","boleto","voucher","debit_card"]),
            "payment_installments": random.randint(1,12),
            "total_payment_value": round(total_value, 2),
            "injected_anomaly": {
                "amount_anomaly": items[0]["price"] > 1000,
                "geo_anomaly": is_geo_anomaly
            }
        }

        producer.send(TOPIC, value=order)
        print(f"Sent order {order_id} | total={total_value:.2f} | geo_anomaly={is_geo_anomaly} | state={state}")

    except Exception as e:
        print(f"Error: {e}")

    time.sleep(SLEEP_INTERVAL)
