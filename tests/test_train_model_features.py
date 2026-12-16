import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


path = Path(__file__).resolve().parent.parent / "training" / "svm" / "train_model_features.py"
spec = importlib.util.spec_from_file_location("train_model_features_test", path)
trainer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trainer)


@pytest.fixture
def datasets():
    rng = np.random.default_rng(42)
    labels = ["rock"] * 20 + ["jazz"] * 20
    reference = pd.DataFrame({
        "filename": [f"{i}.wav" for i in range(40)],
        "length": [100] * 40,
        "feature_a": rng.normal(size=40),
        "feature_b": rng.normal(size=40),
        "label": labels,
    })
    production = pd.DataFrame({
        "track_id": [f"id-{i}" for i in range(20)],
        "session_id": ["session-1"] * 20,
        "dedup_status": ["clear"] * 19 + ["reviewed_distinct"],
        "feature_a": rng.normal(size=20),
        "feature_b": rng.normal(size=20),
        "label": ["rock"] * 10 + ["jazz"] * 10,
        "genre_pred_feat": ["unrelated metadata"] * 20,
    })
    return reference, production


def test_training_combines_datasets_without_metadata(datasets):
    reference, production = datasets
    model, encoder, X_train, _, metrics = trainer.train(
        reference, production, test_size=0.25, random_state=42,
    )
    assert list(X_train.columns) == ["feature_a", "feature_b"]
    assert len(X_train) == 45
    assert set(encoder.classes_) == {"rock", "jazz"}
    assert len(model.predict(X_train.head())) == 5
    assert metrics["test_rows_gtzan"] + metrics["test_rows_production"] == 15


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda data: data.assign(dedup_status="pending"), "déduplication"),
        (lambda data: data.assign(track_id="same"), "track_id dupliqué"),
        (lambda data: data.assign(label="unknown"), "absents de GTZAN"),
        (lambda data: data.assign(feature_a=np.inf), "finies"),
        (lambda data: data.drop(columns=["session_id"]), "manquantes"),
    ],
)
def test_invalid_production_is_rejected(datasets, change, message):
    reference, production = datasets
    with pytest.raises(ValueError, match=message):
        trainer.prepare_data(reference, change(production))


def test_cli_registers_challenger_without_promoting(datasets, tmp_path):
    from mlflow import MlflowClient

    reference, production = datasets
    reference_path = tmp_path / "gtzan.csv"
    production_path = tmp_path / "production.csv"
    reference.to_csv(reference_path, index=False)
    production.to_csv(production_path, index=False)
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    result = subprocess.run(
        [sys.executable, str(path), "--gtzan", str(reference_path), "--production", str(production_path)],
        env={**os.environ, "MLFLOW_TRACKING_URI": uri},
        cwd=tmp_path, capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    client = MlflowClient(uri)
    challenger = client.get_model_version_by_alias(trainer.MODEL_NAME, "challenger")
    assert client.get_run(challenger.run_id).data.params["production_rows"] == "20"
    assert "production_classifier" not in client.get_registered_model(trainer.MODEL_NAME).aliases


def test_loads_published_production_catalog_from_manifest(datasets, s3_mock):
    _, production = datasets
    key = "MUSIC_PROD/features/catalogs/snapshot.csv"
    s3_mock.put_object(Bucket="test-bucket", Key=key, Body=production.to_csv(index=False))
    s3_mock.put_object(
        Bucket="test-bucket", Key="MUSIC_PROD/latest.json",
        Body=json.dumps({"features": key}),
    )
    result, manifest = trainer._production_from_manifest("s3://test-bucket/MUSIC_PROD/latest.json")
    pd.testing.assert_frame_equal(result, production)
    assert manifest["features"] == key


def test_manifest_rejects_unexpected_catalog_key(s3_mock):
    s3_mock.put_object(
        Bucket="test-bucket", Key="MUSIC_PROD/latest.json",
        Body=json.dumps({"features": "MUSIC_USER/features/unsafe.csv"}),
    )
    with pytest.raises(ValueError, match="Clé de catalogue"):
        trainer._production_from_manifest("s3://test-bucket/MUSIC_PROD/latest.json")
