"""Entraîne un SVM challenger sur GTZAN et le catalogue production validé."""

import argparse
import io
import json
import os
from urllib.parse import urlsplit

import boto3
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

from training.shared_dataset import _load_shared_manifest


MODEL_NAME = "MGC_features_SVM_baseline"
ALLOWED_DEDUP_STATUSES = {"clear", "reviewed_distinct"}


def _s3_object(uri):
    parsed = urlsplit(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.strip("/") or parsed.query or parsed.fragment:
        raise ValueError(f"URI S3 invalide : {uri}")
    return parsed.netloc, parsed.path.lstrip("/")


def _read_csv(location):
    if not location.startswith("s3://"):
        return pd.read_csv(location)
    bucket, key = _s3_object(location)
    obj = boto3.client("s3").get_object(Bucket=bucket, Key=key)
    return pd.read_csv(io.BytesIO(obj["Body"].read()))


def _production_from_manifest(uri):
    bucket, key = _s3_object(uri)
    obj = boto3.client("s3").get_object(Bucket=bucket, Key=key)
    manifest = json.loads(obj["Body"].read())
    feature_key = manifest["features"]
    if not feature_key.startswith("MUSIC_PROD/features/catalogs/") or not feature_key.endswith(".csv"):
        raise ValueError("Clé de catalogue features invalide dans le manifeste")
    return _read_csv(f"s3://{bucket}/{feature_key}"), manifest


def prepare_data(reference: pd.DataFrame, production: pd.DataFrame):
    required_reference = {"filename", "length", "label"}
    missing = required_reference - set(reference.columns)
    if missing:
        raise ValueError(f"Colonnes GTZAN manquantes : {sorted(missing)}")
    feature_columns = [column for column in reference.columns if column not in required_reference]
    if not feature_columns:
        raise ValueError("Aucune feature dans le jeu GTZAN")

    required_production = {"track_id", "session_id", "label", "dedup_status", *feature_columns}
    missing = required_production - set(production.columns)
    if missing:
        raise ValueError(f"Colonnes production manquantes : {sorted(missing)}")
    if reference.empty or production.empty:
        raise ValueError("GTZAN et le catalogue production doivent contenir des lignes")
    for column in ("track_id", "session_id", "label", "dedup_status"):
        if production[column].isna().any() or production[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"Valeurs production manquantes : {column}")
    if production["track_id"].duplicated().any():
        raise ValueError("track_id dupliqué dans le catalogue production")
    invalid_statuses = set(production["dedup_status"]) - ALLOWED_DEDUP_STATUSES
    if invalid_statuses:
        raise ValueError(f"Statuts de déduplication non admissibles : {sorted(invalid_statuses)}")
    if reference["label"].isna().any():
        raise ValueError("Labels GTZAN manquants")
    if reference["filename"].isna().any() or reference["filename"].astype(str).str.strip().eq("").any():
        raise ValueError("Noms de fichiers GTZAN manquants")
    unknown_labels = set(production["label"]) - set(reference["label"])
    if unknown_labels:
        raise ValueError(f"Genres production absents de GTZAN : {sorted(unknown_labels)}")

    combined = pd.concat(
        [reference[feature_columns + ["label"]], production[feature_columns + ["label"]]],
        ignore_index=True,
    )
    features = combined[feature_columns].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(features.to_numpy(dtype=float)).all():
        raise ValueError("Les features doivent être numériques et finies")
    sources = pd.Series(["gtzan"] * len(reference) + ["production"] * len(production))
    return features, combined["label"], sources


def train(reference: pd.DataFrame, production: pd.DataFrame, manifest: dict, *, random_state: int):
    from training.shared_dataset import validate_manifest

    validate_manifest(manifest, reference, production)
    features, labels, sources = prepare_data(reference, production)
    partitions = {split: [row["combined_row"] for row in manifest["rows"] if row["split"] == split]
                  for split in ("train", "validation", "test")}
    X_train = features.loc[partitions["train"]]
    y_train = labels.loc[partitions["train"]]
    encoder = LabelEncoder()
    y_train_encoded = encoder.fit_transform(y_train)
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=random_state)),
    ])
    model.fit(X_train, y_train_encoded)
    metrics = {}
    for split in ("validation", "test"):
        indices = partitions[split]
        encoded = encoder.transform(labels.loc[indices])
        predictions = model.predict(features.loc[indices])
        metrics[f"{split}_accuracy_score"] = accuracy_score(encoded, predictions)
        metrics[f"{split}_F1"] = f1_score(encoded, predictions, average="weighted")
        if split == "test":
            test_predictions = predictions
            for source in ("gtzan", "production"):
                mask = sources.loc[indices].to_numpy() == source
                if mask.any():
                    metrics[f"test_accuracy_{source}"] = accuracy_score(encoded[mask], predictions[mask])
                    metrics[f"test_rows_{source}"] = int(mask.sum())
    return model, encoder, X_train, test_predictions, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gtzan", required=True, help="CSV GTZAN local ou S3")
    production_input = parser.add_mutually_exclusive_group(required=True)
    production_input.add_argument("--production", help="CSV production dédupliqué local ou S3")
    production_input.add_argument("--production-manifest", help="Manifeste S3 du catalogue de production")
    parser.add_argument("--shared-manifest", required=True, help="Manifeste commun local ou s3://bucket/clé")
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()

    tracking_uri = os.environ["MLFLOW_TRACKING_URI"]
    reference = _read_csv(args.gtzan)
    if args.production_manifest:
        production, manifest = _production_from_manifest(args.production_manifest)
    else:
        production, manifest = _read_csv(args.production), None
    shared_manifest = _load_shared_manifest(args.shared_manifest)
    model, encoder, X_train, predictions, metrics = train(reference, production, shared_manifest, random_state=args.random_state)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("audio_classifier")
    with mlflow.start_run() as run:
        mlflow.log_params({
            "dataset": "GTZAN + production",
            "gtzan_rows": len(reference),
            "production_rows": len(production),
            "shared_manifest": args.shared_manifest,
            "random_state": args.random_state,
            "gtzan_input": args.gtzan,
            "production_input": args.production_manifest or args.production,
        })
        mlflow.log_metrics(metrics)
        mlflow.log_dict({label: int(index) for index, label in enumerate(encoder.classes_)}, "label_mapping.json")
        mlflow.log_dict(
            {**shared_manifest, "run_id": run.info.run_id},
            "training_data_manifest.json",
        )
        if manifest is not None:
            mlflow.log_dict(manifest, "production_manifest.json")
        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            registered_model_name=MODEL_NAME,
            signature=infer_signature(X_train, predictions),
            input_example=X_train.head(5),
        )
        MlflowClient().set_registered_model_alias(MODEL_NAME, "challenger", model_info.registered_model_version)
        print(f"Modèle challenger enregistré : {MODEL_NAME}, version {model_info.registered_model_version}")
        print(f"Métriques : {metrics}")


if __name__ == "__main__":
    main()
