# Retail Intelligence Platform

A cloud‑native Big Data & AI platform for mid‑sized e‑commerce businesses.
It ingests historical batch data from AWS S3 and real‑time streaming orders via Apache Kafka,
processes them through a Delta Lake medallion architecture (bronze → silver → gold) on a Hadoop‑Spark cluster,
and delivers live insights through a FastAPI backend and Streamlit dashboard.

## Architecture
- **Batch Layer:** Spark ETL jobs aggregate and enrich historical data into gold‑layer analytical tables.
- **Speed Layer:** Spark Structured Streaming performs real‑time anomaly detection using Redis‑based state and pushes alerts/aggregates to Redis.
- **Serving Layer:** FastAPI queries gold Delta tables and Redis; a Streamlit dashboard visualises everything.
- **Orchestration:** Cron jobs run the gold ETL daily and ML retraining weekly.

## Tech Stack
| Category          | Tools                                                      |
|-------------------|------------------------------------------------------------|
| Storage           | HDFS (Hadoop 3.3.6), AWS S3, Delta Lake 3.2.0              |
| Processing        | Apache Spark 3.5.1 (batch + streaming)                     |
| Streaming         | Apache Kafka 3.7.0, Spark Structured Streaming             |
| Speed Layer       | Redis 7                                                    |
| ML                | XGBoost, Gradient Boosting                                 |
| Backend           | FastAPI (Python)                                           |
| Dashboard         | Streamlit + Plotly                                         |
| Orchestration     | Cron (Airflow evaluated)                                   |
| Infrastructure    | 2‑node VirtualBox cluster (4 GB RAM each)                  |

## Folder Structure
retail-intelligence-platform/
├── spark_jobs/ # All PySpark batch & streaming jobs
├── streaming/ # Faker producer for live order generation
├── fastapi_backend/ # FastAPI server
├── dashboard/ # Streamlit dashboard (5 pages)
├── docs/ # Architecture, rules, project memory
├── models/ # Reference for trained model storage
│ ├── demand_forecasting/
│ └── shipment_delay/
├── .gitignore
└── README.md


## Startup Sequence (on the cluster)
1. `start-dfs.sh`
2. `$SPARK_HOME/sbin/start-all.sh`
3. Start Kafka, Redis, Faker producer, and the streaming pipeline
4. `uvicorn fastapi_server:app --host 0.0.0.0 --port 8000 --reload`
5. `streamlit run dashboard.py`

## Cron Jobs (Automation)
| Schedule         | Job                                 |
|------------------|-------------------------------------|
| Daily 6 AM       | Gold ETL                            |
| Monday 7 AM      | Customer profile upload to Redis    |
| Monday 8 AM      | XGBoost demand forecast             |
| Monday 9 AM      | Shipment delay model retraining     |
| Every 5 min      | Streaming pipeline health‑check     |

## Team Contributions
- **Data Engineering & Streaming:** Medallion architecture, Kafka integration, real‑time anomaly detection
- **Machine Learning:** Demand forecasting (XGBoost), shipment delay prediction (Gradient Boosting)
- **Backend & Dashboard:** FastAPI endpoints, Streamlit interactive dashboard
- **Infrastructure:** Cluster setup, cron automation, GitHub repository

## Model Files
Trained models and preprocessors are stored on the cluster at `~/retail-intelligence-platform/data/`.
See `models/README.md` for details.

## Orchestration (Airflow Ready)
For the demo, cron is used due to memory constraints on the 4 GB cluster.
The platform is **Airflow‑ready** – see the `airflow/` folder for a complete
production DAG and the migration explanation.