"""DAG diamonds_monitoring : analyse le journal ; réentraîne seulement en cas d'alerte."""
import os
from datetime import datetime

from airflow import DAG
from airflow.operators.python import PythonOperator, ShortCircuitOperator
from airflow.operators.trigger_dagrun import TriggerDagRunOperator


def analyse() -> bool:
    os.chdir("/opt/airflow")
    from src.monitoring import run

    return run()


def should_retrain(ti) -> bool:
    return bool(ti.xcom_pull(task_ids="monitor"))


with DAG(
    dag_id="diamonds_monitoring",
    start_date=datetime(2026, 11, 1),
    schedule="@daily",
    catchup=False,
    max_active_runs=1,
    tags=["diamonds", "monitoring"],
) as dag:
    monitor = PythonOperator(task_id="monitor", python_callable=analyse)
    gate = ShortCircuitOperator(task_id="should_retrain", python_callable=should_retrain)
    trigger = TriggerDagRunOperator(task_id="trigger_pipeline", trigger_dag_id="diamonds_pipeline")
    monitor >> gate >> trigger