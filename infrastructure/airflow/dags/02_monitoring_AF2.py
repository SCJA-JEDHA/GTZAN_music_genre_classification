import io
import json
import os
import re
import tempfile
from datetime import datetime, timezone

import boto3
import numpy as np
import pandas as pd
from airflow import DAG
from airflow.operators.empty import EmptyOperator
from airflow.operators.python import PythonOperator, BranchPythonOperator, ShortCircuitOperator
from botocore.exceptions import ClientError
from musicai_catalog import (
    LIST_GENRES, MUSIC_DATABASE_PREFIX, SPECTRO_USER_PREFIX, USER_CATALOG_LATEST_KEY,
    collect_user_catalog_features,
)
from musicai_run_checkpoint import read_checkpoint, write_checkpoint


S3_BUCKET = os.getenv("AWS_BUCKET")
REFERENCE_CSV_PATH = MUSIC_DATABASE_PREFIX + "features_30_sec.csv"

# Features suivies pour le drift (le reste est volontairement désactivé)
FEATURE_COLUMNS = [
    "chroma_stft_mean", "chroma_stft_var",
    "rms_mean", "rms_var",
    "spectral_centroid_mean", "spectral_centroid_var",
    # "spectral_bandwidth_mean", "spectral_bandwidth_var",
    # "rolloff_mean", "rolloff_var",
    # "zero_crossing_rate_mean", "zero_crossing_rate_var",
    "harmony_mean", "harmony_var",
    # "perceptr_mean", "perceptr_var",
    "tempo",
    "mfcc1_mean", "mfcc1_var",
    "mfcc2_mean", "mfcc2_var",
    "mfcc3_mean", "mfcc3_var",
    "mfcc4_mean", "mfcc4_var",
    "mfcc5_mean", "mfcc5_var",
    # "mfcc6_mean", "mfcc6_var", "mfcc7_mean", "mfcc7_var",
    # "mfcc8_mean", "mfcc8_var", "mfcc9_mean", "mfcc9_var",
    # "mfcc10_mean", "mfcc10_var", "mfcc11_mean", "mfcc11_var",
    # "mfcc12_mean", "mfcc12_var", "mfcc13_mean", "mfcc13_var",
    # "mfcc14_mean", "mfcc14_var", "mfcc15_mean", "mfcc15_var",
    # "mfcc16_mean", "mfcc16_var", "mfcc17_mean", "mfcc17_var",
    # "mfcc18_mean", "mfcc18_var", "mfcc19_mean", "mfcc19_var",
    # "mfcc20_mean", "mfcc20_var",
]


OUTPUT_MONITORING = "MUSIC_USER/monitoring"
CHECKPOINT_KEY = f"{OUTPUT_MONITORING}/last_execution.json"
MLFLOW_MONITORING_EXPERIMENT = "music_monitoring"
MIN_CURRENT_ROWS = 25
N_LAST_ROWS = 100
DATA_DRIFT_THRESHOLD = 0.50
MODEL_AGREEMENT_THRESHOLD = 0.80
PREDICTION_DRIFT_P_VALUE = 0.01
SPECTROGRAM_BANDS = 8
CNN_REFERENCE_STEP = 10  # 1 spectrogramme GTZAN sur 10 par genre
CNN_REFERENCE_KEY = f"{OUTPUT_MONITORING}/cnn_reference_descriptors.csv"


def _published_snapshot(s3):
    try:
        body = s3.get_object(Bucket=S3_BUCKET, Key=USER_CATALOG_LATEST_KEY)["Body"].read()
    except ClientError as exc:
        if exc.response["Error"]["Code"] in ("404", "NoSuchKey"):
            return None
        raise
    manifest = json.loads(body)
    snapshot = manifest.get("snapshot_id") if isinstance(manifest, dict) else None
    if not isinstance(snapshot, str) or not re.fullmatch(r"[0-9a-f]{64}", snapshot):
        raise ValueError("Identifiant du snapshot utilisateur invalide")
    return snapshot


def _check_for_updates(**context):
    s3 = boto3.client("s3")
    snapshot = _published_snapshot(s3)
    if snapshot is None:
        print("Aucun catalogue utilisateur publié : monitoring ignoré")
        return False
    checkpoint = read_checkpoint(s3, S3_BUCKET, CHECKPOINT_KEY)
    dag_run = context.get("dag_run")
    force = bool(dag_run and dag_run.conf and dag_run.conf.get("force") is True)
    if not force and checkpoint == {"status": "success", "signature": snapshot}:
        print("Catalogue utilisateur inchangé : monitoring ignoré")
        return False
    write_checkpoint(s3, S3_BUCKET, CHECKPOINT_KEY, "in_progress", snapshot)
    context["ti"].xcom_push(key="input_signature", value=snapshot)
    return True


def _load_recent_batches(s3):
    """Lit les dernières versions du catalogue publié, y compris les reprises."""
    features = collect_user_catalog_features(s3, S3_BUCKET)
    if features.empty:
        print("Aucun morceau utilisateur publié : monitoring non évalué")
        return features
    if "date" not in features:
        raise ValueError("Catalogue utilisateur publié : colonne date ETL manquante")
    dates = pd.to_datetime(features["date"], format="mixed", utc=True, errors="coerce")
    if dates.isna().any():
        raise ValueError("Catalogue utilisateur publié : date ETL invalide ou manquante")
    return (
        features.assign(date=dates)
        .sort_values(["date", "track_id"], kind="mergesort")
        .tail(N_LAST_ROWS)
        .reset_index(drop=True)
    )


def _evidently_drift(reference_df, current_df, columns, report_path, s3, report_name):
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset

    schema = DataDefinition(numerical_columns=list(columns))
    reference = Dataset.from_pandas(reference_df[columns], data_definition=schema)
    recent = Dataset.from_pandas(current_df[columns], data_definition=schema)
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
    report_key = f"{OUTPUT_MONITORING}/reports/{report_name}_{timestamp}.html"
    s3.upload_file(report_path, S3_BUCKET, report_key)
    return {
        "status": "alert" if share >= DATA_DRIFT_THRESHOLD else "ok",
        "n_current": len(current_df),
        "drifted_columns": count,
        "drift_share": share,
        "report_path": report_path,
        "report_key": report_key,
    }


def _run_drift_check(s3, current, report_path):
    if current.empty:
        return {"status": "skipped", "n_current": 0}
    missing = [column for column in FEATURE_COLUMNS if column not in current.columns]
    if missing:
        raise ValueError(f"Colonnes GTZAN manquantes dans le catalogue publié : {missing}")
    current_df = current[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce").dropna()
    if len(current_df) < MIN_CURRENT_ROWS:
        return {"status": "skipped", "n_current": len(current_df)}

    obj = s3.get_object(Bucket=S3_BUCKET, Key=REFERENCE_CSV_PATH)
    reference_df = pd.read_csv(io.BytesIO(obj["Body"].read()))[FEATURE_COLUMNS]
    return _evidently_drift(reference_df, current_df, FEATURE_COLUMNS, report_path, s3, "drift")


def _cnn_prediction_drift(current):
    """Test du χ² des classes prédites par le CNN contre la répartition uniforme de GTZAN."""
    if current.empty or "genre_pred_CNN" not in current.columns:
        return {"status": "skipped", "n_current": 0}
    predicted = current["genre_pred_CNN"].dropna().astype(str).str.strip().str.casefold()
    predicted = predicted[predicted.isin(LIST_GENRES)]
    count = len(predicted)
    if count < MIN_CURRENT_ROWS:
        return {"status": "skipped", "n_current": count}
    from scipy.stats import chisquare

    observed = predicted.value_counts().reindex(LIST_GENRES, fill_value=0).to_numpy()
    statistic, p_value = chisquare(observed)
    return {
        "status": "alert" if p_value < PREDICTION_DRIFT_P_VALUE else "ok",
        "n_current": count,
        "chi2": float(statistic),
        "p_value": float(p_value),
    }


def _spectrogram_descriptors(content, prefix):
    from PIL import Image

    with Image.open(io.BytesIO(content)) as image:
        pixels = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    values = {f"{prefix}_mean": float(pixels.mean()), f"{prefix}_std": float(pixels.std())}
    for index, band in enumerate(np.array_split(pixels, SPECTROGRAM_BANDS, axis=0)):
        values[f"{prefix}_band{index}"] = float(band.mean())
    return values


def _descriptors_from_keys(s3, harmo_key, percu_key):
    values = {}
    for prefix, key in (("harmo", harmo_key), ("percu", percu_key)):
        try:
            content = s3.get_object(Bucket=S3_BUCKET, Key=key)["Body"].read()
        except ClientError as exc:
            if exc.response["Error"]["Code"] in ("404", "NoSuchKey"):
                return None
            raise
        values.update(_spectrogram_descriptors(content, prefix))
    return values


def _reference_spectrogram_descriptors(s3):
    """Descripteurs d'un échantillon GTZAN, calculés une fois puis mis en cache sur S3."""
    try:
        return pd.read_csv(io.BytesIO(s3.get_object(Bucket=S3_BUCKET, Key=CNN_REFERENCE_KEY)["Body"].read()))
    except ClientError as exc:
        if exc.response["Error"]["Code"] not in ("404", "NoSuchKey"):
            raise
    rows = []
    for label in LIST_GENRES:
        for number in range(0, 100, CNN_REFERENCE_STEP):
            name = f"{label}{number:05d}.png"
            values = _descriptors_from_keys(
                s3,
                f"{MUSIC_DATABASE_PREFIX}img_harmo/{label}/{name}",
                f"{MUSIC_DATABASE_PREFIX}img_percu/{label}/{name}",
            )
            if values is not None:
                rows.append(values)
    reference = pd.DataFrame(rows)
    if len(reference) < MIN_CURRENT_ROWS:
        raise ValueError("Échantillon de spectrogrammes GTZAN de référence insuffisant")
    s3.put_object(Bucket=S3_BUCKET, Key=CNN_REFERENCE_KEY, Body=reference.to_csv(index=False).encode("utf-8"))
    return reference


def _cnn_input_drift(s3, current, report_path):
    """Drift des spectrogrammes de production via des statistiques simples (moyenne, écart-type, énergie par bande)."""
    if current.empty or "track_id" not in current.columns:
        return {"status": "skipped", "n_current": 0}
    rows = []
    for track_id in current["track_id"].dropna().astype(str):
        values = _descriptors_from_keys(
            s3, f"{SPECTRO_USER_PREFIX}{track_id}_harmo.png", f"{SPECTRO_USER_PREFIX}{track_id}_percu.png",
        )
        if values is not None:
            rows.append(values)
    current_df = pd.DataFrame(rows)
    if len(current_df) < MIN_CURRENT_ROWS:
        return {"status": "skipped", "n_current": len(current_df)}
    reference_df = _reference_spectrogram_descriptors(s3)
    columns = list(current_df.columns)
    return _evidently_drift(reference_df, current_df, columns, report_path, s3, "cnn_input_drift")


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
            for key in ("drifted_columns", "drift_share", "agreement", "chi2", "p_value"):
                if key in result:
                    mlflow.log_metric(f"{name}_{key}", result[key])
            if "report_key" in result:
                mlflow.set_tag(f"{name}_report_s3_key", result["report_key"])
                mlflow.log_artifact(result["report_path"])


def _decide(results):
    return "alert" if any(result["status"] == "alert" for result in results.values()) else "no_action"


def _monitoring_drift_and_decide(**context):
    s3 = boto3.client("s3")
    snapshot = context["ti"].xcom_pull(task_ids="check_for_updates", key="input_signature")
    if not isinstance(snapshot, str) or not re.fullmatch(r"[0-9a-f]{64}", snapshot):
        raise ValueError("Snapshot du monitoring absent ou invalide")
    if _published_snapshot(s3) != snapshot:
        raise ValueError("Le catalogue utilisateur a changé avant le monitoring ; réessayer")
    current = _load_recent_batches(s3)
    if _published_snapshot(s3) != snapshot:
        raise ValueError("Le catalogue utilisateur a changé pendant sa lecture ; réessayer")
    with tempfile.TemporaryDirectory(prefix="musicai_drift_") as report_dir:
        results = {
            "data": _run_drift_check(s3, current, os.path.join(report_dir, "drift_report.html")),
            "svm": _model_agreement(current, "genre_pred_feat"),
            "cnn": _model_agreement(current, "genre_pred_CNN"),
            "cnn_prediction_drift": _cnn_prediction_drift(current),
            "cnn_input_drift": _cnn_input_drift(s3, current, os.path.join(report_dir, "cnn_input_drift_report.html")),
        }
        for name, result in results.items():
            print(f"Monitoring {name}: {result}")
        _log_to_mlflow(results)
        decision = _decide(results)
        write_checkpoint(s3, S3_BUCKET, CHECKPOINT_KEY, "success", snapshot)
        return decision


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

    check = ShortCircuitOperator(task_id="check_for_updates", python_callable=_check_for_updates)

    monitoring_drift_and_decide = BranchPythonOperator(
        task_id="monitoring_drift_and_decide", python_callable=_monitoring_drift_and_decide)
    
    alert = PythonOperator(task_id="alert", python_callable=_alert)
        
    
    no_action = PythonOperator(
        task_id = "no_action",python_callable = _no_action)
    
    end = EmptyOperator(task_id="end", trigger_rule="none_failed_min_one_success")

    

    start >> check >> monitoring_drift_and_decide >> [alert, no_action] >> end