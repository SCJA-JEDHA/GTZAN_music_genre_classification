import os
from datetime import datetime

import boto3
from airflow import DAG
from airflow.operators.python import PythonOperator
from musicai_retraining_report import build_report, format_report


def _report():
    bucket = os.getenv("AWS_BUCKET")
    if not bucket:
        raise ValueError("AWS_BUCKET doit être renseigné")
    report = build_report(boto3.client("s3"), bucket)
    print(format_report(report))
    return report  # visible dans Admin > XComs


with DAG(
    dag_id="03_retraining_dataset_report_musicAI",
    start_date=datetime(2026, 1, 1),
    schedule=None,
    catchup=False,
    max_active_runs=1,
    description="Nombre de morceaux de production utilisés ou disponibles pour le réentraînement",
    tags=["MusicAI", "retraining"],
) as dag:
    PythonOperator(task_id="count_retraining_tracks", python_callable=_report)
