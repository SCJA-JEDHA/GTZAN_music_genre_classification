# dags/monitoring_drift_musicai.py
from datetime import datetime
import pandas as pd
import boto3
import io
import os
# evidently version 0.7.21 
from evidently import Report
# from evidently.test_preset import DataQualityPreset  # ou un preset adapté
# from evidently.test_preset import DataDriftPreset
# from evidently.tests import ShareOfDriftedColumns  # test individuel
#from evidently.tests import ColumnDriftTest  # test valide dans 0.7.x
from evidently import Dataset
from evidently import DataDefinition
from evidently import Report
from evidently.presets import DataDriftPreset, DataSummaryPreset 

# from evidently.test_suite import TestSuite
# from evidently.tests import TestShareOfDriftedColumns
from airflow import DAG
from airflow.operators.empty import EmptyOperator
from airflow.operators.python import PythonOperator, BranchPythonOperator


S3_BUCKET = os.getenv("AWS_BUCKET")
REFERENCE_CSV_PATH = "music-database/gtzan-dataset-music-genre-classification/Data/features_30_sec.csv"
OUTPUT_KEY_FEATURES = "MUSIC_USER/output/concatenated_features2.csv"
OUTPUT_KEY_SPECTRO = "MUSIC_USER/output/concatenated_spectro2.csv"


OUTPUT_MONITORING = "MUSIC_USER/monitoring"
MLFLOW_MONITORING_EXPERIMENT = "music_monitoring"
MIN_CURRENT_ROWS = 20        # en dessous, trop peu de morceaux utilisateur pour mesurer un drift
N_LAST_ROWS = 100            # fenêtre glissante des derniers morceaux analysés
GITHUB_TRAIN_WORKFLOW = "train_model.yml"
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

def _load_reference(s3):
    obj = s3.get_object(Bucket=S3_BUCKET, Key=REFERENCE_CSV_PATH)
    df = pd.read_csv(io.BytesIO(obj["Body"].read()))
    return df[FEATURE_COLUMNS].to_dict()

def _load_recent_batches(s3):
    """Features des derniers morceaux uploadés par les utilisateurs (sortie du DAG 01b)."""
    obj = s3.get_object(Bucket=S3_BUCKET, Key=OUTPUT_KEY_FEATURES)
    df_features = pd.read_csv(io.BytesIO(obj["Body"].read()))
    missing = [c for c in FEATURE_COLUMNS if c not in df_features.columns]
    if missing:
        raise ValueError(f"Colonnes GTZAN manquantes dans {OUTPUT_KEY_FEATURES} : {missing[:5]}...")
    df_last = df_features[FEATURE_COLUMNS].dropna().tail(N_LAST_ROWS)
    return df_last.to_dict() if not df_last.empty else {}

def _run_drift_check(s3,reference: dict, current: dict) -> dict:
    reference_df = pd.DataFrame(reference)[FEATURE_COLUMNS]
    current_df = pd.DataFrame(current)

    if len(current_df) < MIN_CURRENT_ROWS:
        print(f"Seulement {len(current_df)} morceau(x) récent(s) (< {MIN_CURRENT_ROWS}) : drift non évalué")
        return {"all_passed": True, "skipped": True, "n_current": len(current_df)}
    current_df = current_df[FEATURE_COLUMNS]

    # ancien code evidently 0.4.2 :
    # tests = TestSuite(tests=[TestShareOfDriftedColumns(lt=0.3)])
    # tests.run(reference_data=reference_df, current_data=current_df)
    # result = tests.as_dict()
    # tests.save_html("/tmp/drift_report.html")
    
    # Créer un rapport avec un test spécifique
    #report = Report(tests=[ShareOfDriftedColumns(lt=0.3)])
    # Evidently 0.7.21 :
    # map columns types :
    schema = DataDefinition(numerical_columns = FEATURE_COLUMNS)
    
    # Create Evidently Datasets to work with:

    eval_ref_data = Dataset.from_pandas(reference_df,data_definition=schema)
    eval_current_data = Dataset.from_pandas(current_df,data_definition=schema)

    report = Report([DataDriftPreset() ])

    
    # Exécuter le rapport sur les données de référence et courantes
    # (current, reference)
    snapshot = report.run(eval_current_data, eval_ref_data)
    
    #report.run(reference_data=reference_df, current_data=current_df)

    # Récupérer le résultat sous forme de dictionnaire
    #result = my_eval.as_dict()

    # Sauvegarder le rapport au format HTML
    snapshot.save_html("/tmp/drift_report.html")


    s3.upload_file(
        "/tmp/drift_report.html", S3_BUCKET,
        f"{OUTPUT_MONITORING}/reports/drift_{datetime.now():%Y%m%d_%H%M%S}.html",
    )
    
    data = snapshot.dict()   # <--- c’est ça qu’il faut utiliser

    # # df = report.as_snapshot().to_pandas()
    # global_drift = data["metrics"][0]["result"]["dataset_drift"]

    # print("=== DEBUG EVIDENTLY ===")
    # print(data)
    

    # Chercher la métrique DriftedColumnsCount
    drift_metric = next(
        m for m in data["metrics"]
        if m["metric_name"].startswith("DriftedColumnsCount")
    )

    count = drift_metric["value"]["count"]
    share = drift_metric["value"]["share"]

    # Le threshold est dans metric_name → on l'extrait
    # Exemple: "DriftedColumnsCount(drift_share=0.5)"
    name = drift_metric["metric_name"]
    threshold = float(name.split("drift_share=")[1].rstrip(")"))

    global_drift = share > threshold

    return {
        "all_passed": not global_drift,
        "drifted_columns": count,
        "drift_share": share,
        "threshold": threshold,
        "n_current": len(current_df),
        "report_path": "/tmp/drift_report.html",
    }


def _log_to_mlflow(summary: dict):
    """Trace le contrôle de drift dans MLflow (Space HF)."""
    import mlflow
    mlflow.set_tracking_uri(os.environ["MLFLOW_URI"])
    mlflow.set_experiment(MLFLOW_MONITORING_EXPERIMENT)
    with mlflow.start_run(run_name="drift_check"):
        mlflow.log_metric("all_tests_passed", int(summary.get("all_passed", True)))
        mlflow.log_metric("skipped", int(summary.get("skipped", False)))
        mlflow.log_metric("n_current", summary.get("n_current", 0))
        for key in ("drifted_columns", "drift_share", "threshold"):
            if key in summary:
                mlflow.log_metric(key, summary[key])
        if summary.get("report_path") and os.path.exists(summary["report_path"]):
            mlflow.log_artifact(summary["report_path"])
        mlflow.set_tag("trigger_source", "airflow_monitoring")

def _decide(summary: dict) -> str:
    if summary.get("skipped"):
        return "no_action"
    return "trigger_retrain" if not summary["all_passed"] else "no_action"

def _trigger_retrain():
    """Lance le workflow GitHub Actions d'entraînement (train_model.yml) : le modèle
    est entraîné puis promu en production seulement s'il dépasse le modèle actuel."""
    import requests

    repo = os.getenv("GITHUB_REPO")      # ex. "SCJA-JEDHA/GTZAN_music_genre_classification"
    token = os.getenv("GITHUB_TOKEN")    # token avec le droit "actions: write"
    ref = os.getenv("GITHUB_REF_TRAIN", "main")
    if not repo or not token:
        print("Drift détecté, mais GITHUB_REPO / GITHUB_TOKEN absents : retrain à lancer à la main")
        return

    resp = requests.post(
        f"https://api.github.com/repos/{repo}/actions/workflows/{GITHUB_TRAIN_WORKFLOW}/dispatches",
        headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
        json={"ref": ref},
        timeout=30,
    )
    resp.raise_for_status()
    print(f"Drift détecté → workflow {GITHUB_TRAIN_WORKFLOW} lancé sur {repo}@{ref}")

def _no_action():
    print("Pas de drift significatif")


def _monitoring_drift_and_decide():
    s3 = boto3.client("s3")
    ref = _load_reference(s3)
    cur = _load_recent_batches(s3)
    summary = _run_drift_check(s3,ref, cur)
    _log_to_mlflow(summary)
    
    branch_id = _decide(summary)
    return branch_id
        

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
    description="DAG 2 MusicAI Monitoring drift",
    tags=["MusicAI", "etl"],
) as dag:

    start = EmptyOperator(task_id="start")
    
    monitoring_drift_and_decide = BranchPythonOperator(
        task_id="monitoring_drift_and_decide", python_callable=_monitoring_drift_and_decide)
    
    trigger_retrain = PythonOperator(
        task_id="trigger_retrain", python_callable=_trigger_retrain)
        
    
    no_action = PythonOperator(
        task_id = "no_action",python_callable = _no_action)
    
    end = EmptyOperator(task_id="end")

    

    start >> monitoring_drift_and_decide >> [trigger_retrain, no_action] >> end