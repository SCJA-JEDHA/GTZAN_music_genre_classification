"""
Tests composants MLflow de l'API (apps/api_predict_features/API_music_predict.py).

Un vrai serveur MLflow local (backend SQLite + artefacts dans un dossier temporaire)
remplace le Space HF : on y enregistre un petit modèle sklearn avec l'alias de
production, puis on vérifie les helpers MLflow et les endpoints FastAPI qui s'en servent.
Aucun réseau ni secret AWS n'est nécessaire.
"""
import importlib.util
import os
import sys
from pathlib import Path

import mlflow
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
API_FILE = REPO_ROOT / "apps" / "api_predict_features" / "API_music_predict.py"
FEATURES_CSV = REPO_ROOT / "tests" / "test_data" / "features_30_sec.csv"

MODEL_NAME = "MGC_features_SVM_baseline"
MODEL_ALIAS = "production_classifier"
DROPPED_COLS = ["filename", "length", "label"]


@pytest.fixture(scope="module")
def features_df():
    if not FEATURES_CSV.exists():
        pytest.skip(f"{FEATURES_CSV} introuvable")
    df = pd.read_csv(FEATURES_CSV)
    return df[df["label"].isin(["blues", "rock", "hiphop"])].reset_index(drop=True)


def _make_store(tmp_path_factory):
    root = tmp_path_factory.mktemp("mlflow")
    return f"sqlite:///{(root / 'mlflow.db').as_posix()}", (root / "artifacts").as_uri()


@pytest.fixture(scope="module")
def mlflow_store(tmp_path_factory, features_df):
    """Backend MLflow local avec un modèle enregistré et son alias de production."""
    uri, artifacts = _make_store(tmp_path_factory)
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(uri)

    X = features_df.drop(columns=DROPPED_COLS)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    model.fit(X, features_df["label"])

    exp_id = mlflow.create_experiment("test-exp", artifact_location=artifacts)
    with mlflow.start_run(experiment_id=exp_id):
        mlflow.sklearn.log_model(
            model, name="model", registered_model_name=MODEL_NAME,
            input_example=X.head(2),
        )
    mlflow.MlflowClient().set_registered_model_alias(MODEL_NAME, MODEL_ALIAS, "1")

    yield {"uri": uri, "model": model, "X": X}
    mlflow.set_tracking_uri(previous)


@pytest.fixture(scope="module")
def api(mlflow_store):
    """Importe l'API : le modèle est chargé depuis MLflow à l'import."""
    mp = pytest.MonkeyPatch()
    mp.setenv("MLFLOW_TRACKING_URI", mlflow_store["uri"])
    spec = importlib.util.spec_from_file_location("api_music_predict_under_test", API_FILE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop(spec.name, None)
        mp.undo()


@pytest.fixture(scope="module")
def client(api):
    return TestClient(api.app)


# ── helpers MLflow ────────────────────────────────────────────────────────────

def test_list_mlflow_models_returns_registered_model(api, mlflow_store):
    assert api.list_mlflow_models(mlflow_store["uri"]) == [MODEL_NAME]


def test_list_mlflow_models_empty_registry(api, tmp_path):
    empty_uri = f"sqlite:///{(tmp_path / 'empty.db').as_posix()}"
    previous = mlflow.get_tracking_uri()
    try:
        assert api.list_mlflow_models(empty_uri) == ["(aucun modèle trouvé)"]
    finally:
        mlflow.set_tracking_uri(previous)


def test_list_mlflow_models_unreachable_server_returns_error_message(api, mlflow_store, monkeypatch):
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_TIMEOUT", "2")
    previous = mlflow.get_tracking_uri()
    try:
        result = api.list_mlflow_models("http://127.0.0.1:9")
        assert len(result) == 1 and result[0].startswith("Erreur MLflow")
    finally:
        mlflow.set_tracking_uri(previous)


def test_s_production_model_resolves_alias_to_name_and_version(api, mlflow_store):
    mlflow.set_tracking_uri(mlflow_store["uri"])
    assert api.s_production_model() == f"{MODEL_NAME}/1"


def test_s_production_model_without_alias_raises(api, mlflow_store):
    client = mlflow.MlflowClient(mlflow_store["uri"])
    client.delete_registered_model_alias(MODEL_NAME, MODEL_ALIAS)
    try:
        mlflow.set_tracking_uri(mlflow_store["uri"])
        with pytest.raises(Exception):
            api.s_production_model()
    finally:
        client.set_registered_model_alias(MODEL_NAME, MODEL_ALIAS, "1")


def test_model_uri_builders(api):
    assert api.get_model_uri("m", stage="Production") == "models:/m@Production"
    assert api.detect_model_type("MGC_CNN_v1") == "image"
    assert api.detect_model_type("MGC_features_SVM") == "feature"
    assert api.detect_model_type("other") == "unknown"


# ── chargement du modèle ──────────────────────────────────────────────────────

def test_api_loads_production_model_from_mlflow(api):
    assert api.MODEL_ID == f"{MODEL_NAME}/1"
    assert api.FEATURE_MODEL is not None


def test_loaded_model_predicts_like_the_original(api, mlflow_store):
    X = mlflow_store["X"].head(10)
    expected = mlflow_store["model"].predict(X)
    assert list(api.FEATURE_MODEL.predict(X)) == list(expected)


# ── endpoints FastAPI ─────────────────────────────────────────────────────────

def test_health_does_not_need_mlflow(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok"}


def test_root_reports_loaded_model(client):
    r = client.get("/")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model": f"{MODEL_NAME}/1"}


def test_model_list_endpoint_lists_registry(client):
    r = client.get("/model_list_mlflow")
    assert r.status_code == 200
    assert r.json() == [MODEL_NAME]


def test_get_model_returns_dict(client):
    r = client.get("/get-model")
    assert r.status_code == 200
    assert "current_model_dict" in r.json()


@pytest.mark.parametrize("genre", ["blues", "rock", "hiphop"])
def test_predict_f_matches_mlflow_model_prediction(client, features_df, mlflow_store, genre):
    row = features_df[features_df["label"] == genre].iloc[0]
    expected = mlflow_store["model"].predict(mlflow_store["X"].loc[[row.name]])[0]
    r = client.post("/predict_f", json={"model_name": "dummy", "num_features": row.to_dict()})
    assert r.status_code == 200, r.text
    assert r.json()["prediction"] == [expected]


def test_predict_f_rejects_incomplete_payload(client, features_df):
    row = features_df.iloc[0].to_dict()
    row.pop("mfcc1_mean")
    r = client.post("/predict_f", json={"model_name": "dummy", "num_features": row})
    assert r.status_code == 422
