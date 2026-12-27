"""
Tests de training/svm/train.py et training/svm/promote.py sur un MLflow local
(SQLite + artefacts dans un dossier temporaire) et le CSV de test_data/ : pas de S3.
"""
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import mlflow
import pytest
from mlflow import MlflowClient

REPO_ROOT = Path(__file__).resolve().parent.parent
TRAIN = REPO_ROOT / "training" / "svm" / "train.py"
PROMOTE = REPO_ROOT / "training" / "svm" / "promote.py"
FEATURES_CSV = REPO_ROOT / "tests" / "test_data" / "features_30_sec.csv"

MODEL_NAME = "MGC_features_SVM_baseline"


def _load_promote():
    spec = importlib.util.spec_from_file_location("promote_under_test", PROMOTE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


promote_mod = _load_promote()


def _run_train(workdir, tracking_uri, *extra):
    env = {**os.environ, "MLFLOW_TRACKING_URI": tracking_uri}
    return subprocess.run(
        [sys.executable, str(TRAIN), "--data", str(FEATURES_CSV), *extra],
        cwd=workdir, env=env, capture_output=True, text=True, timeout=600,
    )


@pytest.fixture(scope="module")
def trained_store(tmp_path_factory):
    """Un entraînement réel de train.py : version 1 du modèle avec l'alias challenger."""
    if not FEATURES_CSV.exists():
        pytest.skip(f"{FEATURES_CSV} introuvable")
    root = tmp_path_factory.mktemp("train")
    uri = f"sqlite:///{(root / 'mlflow.db').as_posix()}"
    proc = _run_train(root, uri)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return {"uri": uri, "root": root, "client": MlflowClient(uri)}


def test_train_registers_model_with_challenger_alias(trained_store):
    mv = trained_store["client"].get_model_version_by_alias(MODEL_NAME, "challenger")
    assert str(mv.version) == "1"


def test_train_logs_metrics_and_label_mapping(trained_store):
    client = trained_store["client"]
    mv = client.get_model_version_by_alias(MODEL_NAME, "challenger")
    metrics = client.get_run(mv.run_id).data.metrics
    assert 0.5 < metrics["test_accuracy_score"] <= 1.0
    assert 0.5 < metrics["test_F1"] <= 1.0
    artifacts = [a.path for a in client.list_artifacts(mv.run_id)]
    assert "label_mapping.json" in artifacts


def test_trained_model_is_loadable_and_predicts(trained_store):
    import pandas as pd

    mlflow.set_tracking_uri(trained_store["uri"])
    model = mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@challenger")
    X = pd.read_csv(FEATURES_CSV).drop(columns=["filename", "label", "length"]).head(5)
    assert len(model.predict(X)) == 5


def test_promote_first_model_without_production(trained_store):
    client = trained_store["client"]
    res = promote_mod.promote(client, min_accuracy=0.5)
    assert res["promoted"] is True
    assert str(client.get_model_version_by_alias(MODEL_NAME, "production_classifier").version) == "1"


def test_promote_is_idempotent_when_already_in_production(trained_store):
    res = promote_mod.promote(trained_store["client"], min_accuracy=0.5)
    assert res["promoted"] is False
    assert "déjà en production" in res["reason"]


def test_promote_rejects_below_threshold(trained_store):
    client = trained_store["client"]
    client.delete_registered_model_alias(MODEL_NAME, "production_classifier")
    try:
        res = promote_mod.promote(client, min_accuracy=1.01)
        assert res["promoted"] is False and "seuil" in res["reason"]
        with pytest.raises(Exception):
            client.get_model_version_by_alias(MODEL_NAME, "production_classifier")
    finally:
        client.set_registered_model_alias(MODEL_NAME, "production_classifier", "1")


def test_promote_keeps_production_when_challenger_is_worse(trained_store):
    """Une 2e version moins bonne (C minuscule) ne doit pas remplacer la production."""
    client = trained_store["client"]
    proc = _run_train(trained_store["root"], trained_store["uri"], "--C", "1", "--kernel", "linear",
                      "--test_size", "0.9")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    challenger = client.get_model_version_by_alias(MODEL_NAME, "challenger")
    assert str(challenger.version) == "2"

    # on force un challenger nettement moins bon que la production
    prod_run = client.get_model_version_by_alias(MODEL_NAME, "production_classifier").run_id
    client.log_metric(challenger.run_id, "test_accuracy_score", 0.1)
    res = promote_mod.promote(client, min_accuracy=0.0)
    assert res["promoted"] is False
    assert client.get_model_version_by_alias(MODEL_NAME, "production_classifier").run_id == prod_run


def test_promote_better_challenger_replaces_production(trained_store):
    client = trained_store["client"]
    challenger = client.get_model_version_by_alias(MODEL_NAME, "challenger")
    client.log_metric(challenger.run_id, "test_accuracy_score", 1.0)
    res = promote_mod.promote(client, min_accuracy=0.5)
    assert res["promoted"] is True
    assert client.get_model_version_by_alias(MODEL_NAME, "production_classifier").version == challenger.version


def test_promote_without_challenger(tmp_path):
    client = MlflowClient(f"sqlite:///{(tmp_path / 'empty.db').as_posix()}")
    res = promote_mod.promote(client)
    assert res["promoted"] is False and "challenger" in res["reason"]
