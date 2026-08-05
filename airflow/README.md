# Apache Airflow Integration

This folder contains a production‑grade Airflow DAG that orchestrates the
Retail Intelligence Platform’s recurring jobs.

**Why Airflow is NOT used in the demo:**
The demo cluster has only 4 GB of RAM per node. Running a full Airflow
installation (scheduler + webserver + database) alongside Spark and Kafka
causes out‑of‑memory issues. For the demo, we use **cron**, which provides
the same scheduling with zero memory overhead.

**How Airflow would be used in production:**
1. Install Apache Airflow 2.8.1 on a dedicated edge node or container.
2. Place `retail_dag.py` in the DAGs folder.
3. Configure the Airflow connection to submit Spark jobs to the cluster.
4. Benefit from a web UI, retries, logging, and dependency management.

**Migration path from cron → Airflow:**
- Export cron entries as Airflow `BashOperator` tasks (already done in the DAG).
- Add task dependencies (gold → profile → forecast → retraining).
- Use Airflow’s `SparkSubmitOperator` for native Spark job submission.