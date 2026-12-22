# dags/01b_etl_concat_csv2.py
import io
import os
import re
from datetime import datetime, timezone

import boto3
import pandas as pd
from botocore.exceptions import ClientError
from airflow import DAG
from airflow.operators.empty import EmptyOperator
from airflow.operators.python import PythonOperator
from musicai_catalog import (
    FEATURES_USER_PREFIX, SPECTRO_CSV_PREFIX, INGESTION_COMMIT_PREFIX,
    OUTPUT_KEY_FEATURES, OUTPUT_KEY_SPECTRO, publish_user_catalog,
)

S3_BUCKET = os.getenv("AWS_BUCKET")
INPUT_PREFIX_FEATURES = FEATURES_USER_PREFIX
INPUT_PREFIX_SPECTRO = SPECTRO_CSV_PREFIX
COMMIT_PREFIX = INGESTION_COMMIT_PREFIX

# Ne traiter que les fichiers déposés à partir de cette date
PROCESS_SINCE = datetime(2026, 7, 19, tzinfo=timezone.utc)

FEATURES_FILENAME_RE = re.compile(r"^features_track_(?P<track_id>[0-9a-f-]{36})\.csv$")
SPECTRO_FILENAME_RE = re.compile(r"^spectro_track_(?P<track_id>[0-9a-f-]{36})\.csv$")


def _list_matching_files(s3, prefix: str, name_re: re.Pattern) -> list:
    """Liste les objets sous `prefix` dont le nom matche `name_re` et dont LastModified >= PROCESS_SINCE."""
    paginator = s3.get_paginator("list_objects_v2")
    matches = []
    for page in paginator.paginate(Bucket=S3_BUCKET, Prefix=prefix):
        for obj in page.get("Contents", []):
            filename = obj["Key"].rsplit("/", 1)[-1]
            match = name_re.fullmatch(filename)
            if not match:
                continue
            if obj["LastModified"] < PROCESS_SINCE:
                continue
            try:
                s3.head_object(Bucket=S3_BUCKET, Key=f"{COMMIT_PREFIX}{match.group('track_id')}.json")
            except ClientError as e:
                if e.response["Error"]["Code"] in ("404", "NoSuchKey"):
                    continue
                raise
            matches.append({"key": obj["Key"], "filename": filename, "last_modified": obj["LastModified"]})
    return matches


def _load_existing_output(s3, output_key: str):
    """Charge le CSV de sortie déjà présent sur S3, ou None s'il n'existe pas encore (1er run)."""
    try:
        obj = s3.get_object(Bucket=S3_BUCKET, Key=output_key)
        return pd.read_csv(io.BytesIO(obj["Body"].read()))
    except ClientError as e:
        if e.response["Error"]["Code"] in ("404", "NoSuchKey"):
            return None
        raise


def _filter_unprocessed(files: list, existing_df) -> list:
    """Ne traite que les objets dont la version n'est pas encore présente en sortie."""
    if existing_df is None or "source_key" not in existing_df.columns or "date" not in existing_df.columns:
        return files

    existing_df = existing_df.copy()
    existing_df["date"] = pd.to_datetime(existing_df["date"], format="mixed", utc=True, errors="coerce")
    last_seen = existing_df.groupby("source_key")["date"].max().to_dict()

    unprocessed = []
    for f in files:
        if f["key"] not in last_seen or f["last_modified"] > last_seen[f["key"]]:
            unprocessed.append(f)
    return unprocessed


def _merge_and_dedup(existing_df, new_files: list, s3):
    """Conserve les lignes historiques et remplace les versions d'un même morceau."""
    new_dfs = []
    for f in new_files:
        obj = s3.get_object(Bucket=S3_BUCKET, Key=f["key"])
        df = pd.read_csv(io.BytesIO(obj["Body"].read()))
        expected_id = f["filename"].removesuffix(".csv").split("_track_", 1)[1]
        if len(df) != 1 or "track_id" not in df.columns or str(df.iloc[0]["track_id"]) != expected_id:
            raise ValueError(f"Catalogue invalide : {f['key']}")
        df["source_key"] = f["key"]
        df["date"] = f["last_modified"].astimezone(timezone.utc)
        new_dfs.append(df)

    if not new_dfs:
        return existing_df  # rien de neuf, on garde l'existant tel quel

    parts = ([existing_df] if existing_df is not None else []) + new_dfs
    combined = pd.concat(parts, ignore_index=True)

    combined["date"] = pd.to_datetime(combined["date"], format="mixed", utc=True, errors="coerce")
    identified = combined["track_id"].notna() & combined["track_id"].astype(str).ne("")
    historic = combined[~identified]
    latest = combined[identified].sort_values("date").drop_duplicates(subset=["track_id"], keep="last")
    return pd.concat([historic, latest], ignore_index=True)


def _run_incremental_concat(input_prefix: str, name_re: re.Pattern, output_key: str, label: str):
    s3 = boto3.client("s3")

    existing_df = _load_existing_output(s3, output_key)
    all_files = _list_matching_files(s3, input_prefix, name_re)
    new_files = _filter_unprocessed(all_files, existing_df)

    if not new_files:
        print(f"[{label}] Aucun fichier nouveau ou modifié — sortie inchangée")
        return

    result = _merge_and_dedup(existing_df, new_files, s3)
    if result is None or result.empty:
        print(f"[{label}] Aucune donnée à écrire")
        return

    buffer = io.StringIO()
    result.to_csv(buffer, index=False)
    s3.put_object(Bucket=S3_BUCKET, Key=output_key, Body=buffer.getvalue())
    print(f"[{label}] {len(new_files)} fichier(s) nouveau(x)/modifié(s) intégré(s) "
          f"→ {result.shape[0]} lignes au total (après dédup) → s3://{S3_BUCKET}/{output_key}")


def _concat_features():
    _run_incremental_concat(INPUT_PREFIX_FEATURES, FEATURES_FILENAME_RE,
                             OUTPUT_KEY_FEATURES, label="features")


def _concat_spectro():
    _run_incremental_concat(INPUT_PREFIX_SPECTRO, SPECTRO_FILENAME_RE,
                             OUTPUT_KEY_SPECTRO, label="spectro")


def _process_production(**context):
    if os.getenv("MUSICAI_PRODUCTION_ETL_ENABLED", "false").lower() != "true":
        print("ETL de production désactivé : MUSICAI_PRODUCTION_ETL_ENABLED != true")
        return
    import musicai_production_etl

    musicai_production_etl.run(boto3.client("s3"), S3_BUCKET, context["run_id"])


def _publish_catalog():
    publish_user_catalog(boto3.client("s3"), S3_BUCKET)


default_args = {
    "owner": "airflow",
    "start_date": datetime(2026, 1, 1),
}

with DAG(
    dag_id="01b_etl_csv_musicAI2",
    default_args=default_args,
    schedule="*/5 * * * *",
    start_date=datetime(2026, 7, 19),
    catchup=False,
    max_active_runs=1,
    description="ETL MusicAI concat csv tables (incrémental)",
    tags=["MusicAI", "etl"],
) as dag:

    start = EmptyOperator(task_id="start")

    concat_features = PythonOperator(task_id="concat_features", python_callable=_concat_features)
    concat_spectro = PythonOperator(task_id="concat_spectro", python_callable=_concat_spectro)
    catalog = PythonOperator(task_id="publish_catalog", python_callable=_publish_catalog)

    production = PythonOperator(task_id="process_production", python_callable=_process_production)

    end = EmptyOperator(task_id="end")

    start >> [concat_features, concat_spectro] >> catalog >> production >> end