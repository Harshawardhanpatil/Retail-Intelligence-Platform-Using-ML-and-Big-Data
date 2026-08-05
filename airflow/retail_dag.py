from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.bash import BashOperator

default_args = {
    'owner': 'retail',
    'depends_on_past': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

with DAG(
    dag_id='retail_platform_production',
    default_args=default_args,
    description='Production DAG for the Retail Intelligence Platform',
    schedule_interval=None,          # can be set to cron expressions
    start_date=datetime(2026, 1, 1),
    catchup=False,
    tags=['retail', 'production'],
) as dag:

    gold_etl = BashOperator(
        task_id='gold_etl',
        bash_command='spark-submit --master spark://retail-master:7077 '
                     '--deploy-mode client --driver-memory 2g --executor-memory 2g '
                     '--total-executor-cores 4 --packages io.delta:delta-spark_2.12:3.2.0 '
                     '/home/master/retail-intelligence-platform/spark_jobs/gold_etl.py',
    )

    profile_upload = BashOperator(
        task_id='upload_profile_to_redis',
        bash_command='spark-submit --master local[*] --packages io.delta:delta-spark_2.12:3.2.0 '
                     '/home/master/retail-intelligence-platform/spark_jobs/upload_profile_to_redis.py',
    )

    demand_forecast = BashOperator(
        task_id='xgb_forecast',
        bash_command='python3 /home/master/retail-intelligence-platform/spark_jobs/generate_xgb_forecast.py',
    )

    delay_retraining = BashOperator(
        task_id='retrain_delay_model',
        bash_command='rm -rf /tmp/ml_feature_store_v2 && '
                     'hdfs dfs -get /retail_project/data/gold_new/ml_feature_store_v2 /tmp/ && '
                     'python3 /home/master/retail-intelligence-platform/spark_jobs/retrain_delay_model.py && '
                     'rm -rf /tmp/ml_feature_store_v2',
    )

    # Dependencies: profile must be refreshed before the forecast uses it
    gold_etl >> profile_upload >> demand_forecast >> delay_retraining