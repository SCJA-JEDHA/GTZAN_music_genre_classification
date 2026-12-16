import io
import os
import tempfile
from datetime import datetime, timezone

import boto3
import pandas as pd
from botocore.exceptions import ClientError
from airflow import DAG
from airflow.operators.empty import EmptyOperator
from airflow.operators.python import PythonOperator, BranchPythonOperator


S3_BUCKET = os.getenv("AWS_BUCKET")
REFERENCE_CSV_PATH = "music-database/gtzan-dataset-music-genre-classification/Data/features_30_sec.csv"
OUTPUT_KEY_FEATURES = "MUSIC_USER/output/concatenated_features2.csv"
OUTPUT_KEY_SPECTRO = "MUSIC_USER/output/concatenated_spectro2.csv"


OUTPUT_MONITORING = "MUSIC_USER/monitoring"
MLFLOW_MONITORING_EXPERIMENT = "music_monitoring"
MIN_CURRENT_ROWS = 50
N_LAST_ROWS = 100
DATA_DRIFT_THRESHOLD = 0.50
MODEL_AGREEMENT_THRESHOLD = 0.80
FEATURE_COLUMNS = [    # tes 57 colonnes numériques GTZAN
    'chroma_stft_mean', 'chroma_stft_var',
    'rms_mean', 'rms_var', 
    'spectral_centroid_mean', 'spectral_centroid_var',
    'spectral_bandwidth_mean', 'spectral_bandwidth_var', 
    'rolloff_mean','rolloff_var',
    'zero_crossing_rate_mean', 'zero_crossing_rate_var',
    'harmony_mean', 'harmony_var', 
    'perceptr_mean', 'perceptr_var',
    'tempo',
    'mfcc1_mean', 'mfcc1_var', 
    'mfcc2_mean', 'mfcc2_var', 
    'mfcc3_mean','mfcc3_var',
    'mfcc4_mean', 'mfcc4_var',
    'mfcc5_mean', 'mfcc5_var',
    'mfcc6_mean', 'mfcc6_var',
    'mfcc7_mean', 'mfcc7_var',
    'mfcc8_mean','mfcc8_var',
    'mfcc9_mean', 'mfcc9_var',
    'mfcc10_mean', 'mfcc10_var',
    'mfcc11_mean', 'mfcc11_var',
    'mfcc12_mean', 'mfcc12_var',
    'mfcc13_mean','mfcc13_var',
    'mfcc14_mean', 'mfcc14_var', 
    'mfcc15_mean', 'mfcc15_var',
    'mfcc16_mean', 'mfcc16_var', 
    'mfcc17_mean', 'mfcc17_var',
    'mfcc18_mean','mfcc18_var',
    'mfcc19_mean', 'mfcc19_var',
    'mfcc20_mean', 'mfcc20_var',
]

def _load_recent_batches(s3):
    """Lit la fenêtre produite par l'ETL, sans filtrer les prédictions historiques."""
    try:
        obj = s3.get_object(Bucket=S3_BUCKET, Key=OUTPUT_KEY_FEATURES)
    except ClientError as exc:
        if exc.response["Error"]["Code"] not in ("404", "NoSuchKey"):
            raise
        print("Catalogue utilisateur absent : monitoring non évalué")
        return pd.DataFrame()
    return pd.read_csv(io.BytesIO(obj["Body"].read())).tail(N_LAST_ROWS)


def _run_drift_check(s3, current, report_path):
    if current.empty:
        return {"status": "skipped", "n_current": 0}
    missing = [column for column in FEATURE_COLUMNS if column not in current.columns]
    if missing:
        raise ValueError(f"Colonnes GTZAN manquantes dans {OUTPUT_KEY_FEATURES} : {missing}")
    current_df = current[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce").dropna()
    if len(current_df) < MIN_CURRENT_ROWS:
        return {"status": "skipped", "n_current": len(current_df)}

    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    obj = s3.get_object(Bucket=S3_BUCKET, Key=REFERENCE_CSV_PATH)
    reference_df = pd.read_csv(io.BytesIO(obj["Body"].read()))[FEATURE_COLUMNS]
    schema = DataDefinition(numerical_columns=FEATURE_COLUMNS)
    reference = Dataset.from_pandas(reference_df, data_definition=schema)
    recent = Dataset.from_pandas(current_df, data_definition=schema)
    snapshot = Report([DataDriftPreset()]).run(recent, reference)
    metrics = snapshot.dict()["metrics"]
    drift_metric = next(
        (metric for metric in metrics if metric["metric_name"].startswith("DriftedColumnsCount")),
        None,
    )
    if drift_metric is None:
        raise ValueError("Métrique Evidently DriftedColumnsCount absente du rapport")
    count = drift_metric["value"]["count"]
    share = drift_metric["value"]["share"]

    snapshot.save_html(report_path)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    report_key = f"{OUTPUT_MONITORING}/reports/drift_{timestamp}.html"
    s3.upload_file(report_path, S3_BUCKET, report_key)
    return {
        "status": "alert" if share >= DATA_DRIFT_THRESHOLD else "ok",
        "n_current": len(current_df),
        "drifted_columns": count,
        "drift_share": share,
        "report_path": report_path,
        "report_key": report_key,
    }


def _model_agreement(current, prediction_column):
    required = ("genre_user", prediction_column)
    if current.empty or any(column not in current.columns for column in required):
        return {"status": "skipped", "n_current": 0}
    pairs = current[list(required)].dropna().astype(str).apply(lambda col: col.str.strip())
    pairs = pairs[(pairs["genre_user"] != "") & (pairs[prediction_column] != "")]
    count = len(pairs)
    if count < MIN_CURRENT_ROWS:
        return {"status": "skipped", "n_current": count}
    agreement = (pairs["genre_user"].str.casefold() == pairs[prediction_column].str.casefold()).mean()
    return {
        "status": "alert" if agreement < MODEL_AGREEMENT_THRESHOLD else "ok",
        "n_current": count,
        "agreement": float(agreement),
    }


def _log_to_mlflow(results):
    import mlflow

    mlflow.set_tracking_uri(os.environ["MLFLOW_URI"])
    mlflow.set_experiment(MLFLOW_MONITORING_EXPERIMENT)
    with mlflow.start_run(run_name="drift_check"):
        mlflow.set_tag("trigger_source", "airflow_monitoring")
        mlflow.log_param("window_size", N_LAST_ROWS)
        mlflow.log_param("minimum_rows", MIN_CURRENT_ROWS)
        mlflow.log_param("data_drift_threshold", DATA_DRIFT_THRESHOLD)
        mlflow.log_param("model_agreement_threshold", MODEL_AGREEMENT_THRESHOLD)
        for name, result in results.items():
            mlflow.set_tag(f"{name}_status", result["status"])
            mlflow.log_metric(f"{name}_n_current", result["n_current"])
            for key in ("drifted_columns", "drift_share", "agreement"):
                if key in result:
                    mlflow.log_metric(f"{name}_{key}", result[key])
            if "report_key" in result:
                mlflow.set_tag(f"{name}_report_s3_key", result["report_key"])
                mlflow.log_artifact(result["report_path"])


def _decide(results):
    return "alert" if any(result["status"] == "alert" for result in results.values()) else "no_action"


def _monitoring_drift_and_decide():
    s3 = boto3.client("s3")
    current = _load_recent_batches(s3)
    with tempfile.TemporaryDirectory(prefix="musicai_drift_") as report_dir:
        results = {
            "data": _run_drift_check(s3, current, os.path.join(report_dir, "drift_report.html")),
            "svm": _model_agreement(current, "genre_pred_feat"),
            "cnn": _model_agreement(current, "genre_pred_CNN"),
        }
        for name, result in results.items():
            print(f"Monitoring {name}: {result}")
        _log_to_mlflow(results)
        return _decide(results)


def _alert():
    print("Alerte de monitoring : consulter les métriques et statuts dans MLflow. Aucun réentraînement automatique.")


def _no_action():
    print("Aucune alerte ; vérifier dans MLflow si certains contrôles n'ont pas été évalués.")

## ======================== DAG ===================================

default_args = {
    "owner": "airflow",
    "start_date": datetime(2026, 1, 1),
}

with DAG(
    dag_id="02_monitoring_drift_musicAI_cyril",
    default_args=default_args,
    schedule="*/5 * * * *",
    start_date=datetime(2026, 7, 19),
    catchup=False,
    max_active_runs=1,
    description="DAG 2 MusicAI Monitoring drift",
    tags=["MusicAI", "etl"],
) as dag:

    start = EmptyOperator(task_id="start")
    
    monitoring_drift_and_decide = BranchPythonOperator(
        task_id="monitoring_drift_and_decide", python_callable=_monitoring_drift_and_decide)
    
    alert = PythonOperator(task_id="alert", python_callable=_alert)
        
    
    no_action = PythonOperator(
        task_id = "no_action",python_callable = _no_action)
    
    end = EmptyOperator(task_id="end", trigger_rule="none_failed_min_one_success")

    

    start >> monitoring_drift_and_decide >> [alert, no_action] >> end