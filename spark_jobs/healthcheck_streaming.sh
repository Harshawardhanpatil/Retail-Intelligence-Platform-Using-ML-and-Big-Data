#!/bin/bash
source ~/spark_env.sh
if ! ps aux | grep -v grep | grep streaming_pipeline_rules > /dev/null; then
  echo "$(date) - Streaming pipeline down, restarting..." >> ~/streaming_healthcheck.log
  nohup spark-submit --master spark://retail-master:7077 --deploy-mode client \
    --driver-memory 1g --executor-memory 1g --total-executor-cores 4 \
    --conf spark.sql.shuffle.partitions=10 --conf spark.streaming.kafka.maxRatePerPartition=5 \
    --packages io.delta:delta-spark_2.12:3.2.0,org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.1 \
    ~/retail-intelligence-platform/spark_jobs/streaming_pipeline_rules.py >> ~/streaming_rules.log 2>&1 &
fi
