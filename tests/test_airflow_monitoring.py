import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from botocore.exceptions import ClientError

import musicai_catalog as catalog
from test_user_catalog import catalogue_inputs
from test_user_ingestion import _TaskInstance


@pytest.fixture
def monitoring(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent.parent / "infrastructure" / "airflow" / "dags"))
    class FakeAirflowObject:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def __rshift__(self, other):
            return self

    airflow = types.ModuleType("airflow")
    airflow.DAG = FakeAirflowObject
    operators = types.ModuleType("airflow.operators")
    empty = types.ModuleType("airflow.operators.empty")
    empty.EmptyOperator = FakeAirflowObject
    python = types.ModuleType("airflow.operators.python")
    python.PythonOperator = python.BranchPythonOperator = python.ShortCircuitOperator = FakeAirflowObject
    for name, module in (
        ("airflow", airflow), ("airflow.operators", operators),
        ("airflow.operators.empty", empty), ("airflow.operators.python", python),
    ):
        monkeypatch.setitem(sys.modules, name, module)

    path = Path(__file__).resolve().parent.parent / "infrastructure" / "airflow" / "dags" / "02_monitoring_AF2.py"
    spec = importlib.util.spec_from_file_location("musicai_monitoring_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_monitoring_only_recalculates_changed_snapshots_and_retries(monitoring, s3_mock, monkeypatch):
    ti = _TaskInstance()
    assert not monitoring._check_for_updates(ti=ti)
    first = "a" * 64
    s3_mock.put_object(
        Bucket=monitoring.S3_BUCKET, Key=catalog.USER_CATALOG_LATEST_KEY,
        Body=json.dumps({"snapshot_id": first}),
    )
    assert monitoring._check_for_updates(ti=ti)
    monkeypatch.setattr(monitoring, "_load_recent_batches", lambda s3: pd.DataFrame())
    monkeypatch.setattr(monitoring, "_run_drift_check", lambda *args: {"status": "skipped", "n_current": 0})
    monkeypatch.setattr(monitoring, "_model_agreement", lambda *args: {"status": "skipped", "n_current": 0})

    def fail(results):
        raise RuntimeError("MLflow indisponible")

    monkeypatch.setattr(monitoring, "_log_to_mlflow", fail)
    with pytest.raises(RuntimeError, match="MLflow indisponible"):
        monitoring._monitoring_drift_and_decide(ti=ti)
    assert monitoring._check_for_updates(ti=ti)
    monkeypatch.setattr(monitoring, "_log_to_mlflow", lambda results: None)
    assert monitoring._monitoring_drift_and_decide(ti=ti) == "no_action"
    assert not monitoring._check_for_updates(ti=ti)
    assert monitoring._check_for_updates(ti=ti, dag_run=types.SimpleNamespace(conf={"force": True}))
    assert monitoring._monitoring_drift_and_decide(ti=ti) == "no_action"

    s3_mock.put_object(
        Bucket=monitoring.S3_BUCKET, Key=catalog.USER_CATALOG_LATEST_KEY,
        Body=json.dumps({"snapshot_id": "b" * 64}),
    )
    assert monitoring._check_for_updates(ti=ti)


def test_monitoring_retries_if_catalog_changes_during_read(monitoring, s3_mock, monkeypatch):
    ti = _TaskInstance()
    def publish(snapshot):
        s3_mock.put_object(
            Bucket=monitoring.S3_BUCKET, Key=catalog.USER_CATALOG_LATEST_KEY,
            Body=json.dumps({"snapshot_id": snapshot}),
        )
    publish("a" * 64)
    assert monitoring._check_for_updates(ti=ti)

    def load(s3):
        publish("b" * 64)
        return pd.DataFrame()
    monkeypatch.setattr(monitoring, "_load_recent_batches", load)
    with pytest.raises(ValueError, match="changé pendant sa lecture"):
        monitoring._monitoring_drift_and_decide(ti=ti)
    assert monitoring._check_for_updates(ti=ti)


@pytest.mark.parametrize(
    ("count", "mismatches", "expected"),
    [(24, 0, "skipped"), (25, 5, "ok"), (25, 6, "alert")],
)
def test_agreement_threshold_and_minimum(monitoring, count, mismatches, expected):
    df = pd.DataFrame({
        "genre_user": [" Rock "] * count,
        "genre_pred_feat": ["jazz"] * mismatches + ["rock"] * (count - mismatches),
    })
    result = monitoring._model_agreement(df, "genre_pred_feat")
    assert result["status"] == expected
    assert result["n_current"] == count


def test_model_comparisons_ignore_missing_values_independently(monitoring):
    df = pd.DataFrame({
        "genre_user": ["rock"] * 30,
        "genre_pred_feat": ["rock"] * 24 + [None] * 6,
        "genre_pred_CNN": ["jazz"] * 30,
    })
    assert monitoring._model_agreement(df, "genre_pred_feat") == {"status": "skipped", "n_current": 24}
    assert monitoring._model_agreement(df, "genre_pred_CNN")["status"] == "alert"
    assert monitoring._model_agreement(df.drop(columns="genre_pred_CNN"), "genre_pred_CNN")["status"] == "skipped"


def test_absent_catalog_is_skipped_and_other_s3_errors_propagate(monitoring, s3_mock):
    assert monitoring._load_recent_batches(s3_mock).empty
    monitoring.S3_BUCKET = "nonexistent-bucket"
    with pytest.raises(ClientError) as exc:
        monitoring._load_recent_batches(s3_mock)
    assert exc.value.response["Error"]["Code"] == "NoSuchBucket"


def test_window_uses_most_recent_etl_dates_not_snapshot_order(monitoring, s3_mock, monkeypatch):
    dates = pd.date_range("2026-01-01", periods=120, freq="h", tz="UTC")
    df = pd.DataFrame({
        "track_id": [f"{i:08d}-0000-4000-8000-000000000000" for i in range(120)],
        "date": dates.astype(str), "sequence": range(120),
    }).sample(frac=1, random_state=42)
    monkeypatch.setattr(monitoring, "collect_user_catalog_features", lambda s3, bucket: df)
    current = monitoring._load_recent_batches(s3_mock)
    assert len(current) == 100
    assert current["sequence"].tolist() == list(range(20, 120))


@pytest.mark.parametrize("date", [None, "invalid"])
def test_invalid_published_etl_date_fails_explicitly(monitoring, s3_mock, monkeypatch, date):
    frame = pd.DataFrame({"track_id": ["id"], "date": [date]})
    monkeypatch.setattr(monitoring, "collect_user_catalog_features", lambda s3, bucket: frame)
    with pytest.raises(ValueError, match="date"):
        monitoring._load_recent_batches(s3_mock)


def test_monitoring_reads_only_valid_published_tracks(monitoring, s3_mock, catalogue_inputs):
    features, images = catalogue_inputs
    features["date"] = ["2026-01-01", "2026-12-17T10:00:00Z", "2026-12-16T10:00:00Z"]
    features["genre_pred_feat"] = ["blues", "rock", "jazz"]
    features["genre_pred_CNN"] = ["blues", "jazz", "rock"]
    for key, frame in ((catalog.OUTPUT_KEY_FEATURES, features), (catalog.OUTPUT_KEY_SPECTRO, images)):
        s3_mock.put_object(Bucket=monitoring.S3_BUCKET, Key=key, Body=frame.to_csv(index=False))
    catalog.publish_user_catalog(s3_mock, monitoring.S3_BUCKET)
    s3_mock.put_object(Bucket=monitoring.S3_BUCKET, Key=catalog.OUTPUT_KEY_FEATURES, Body=b"unpublished")

    current = monitoring._load_recent_batches(s3_mock)
    assert current["track_id"].tolist() == [features.loc[2, "track_id"], features.loc[1, "track_id"]]
    assert current["genre_pred_feat"].tolist() == ["jazz", "rock"]
    assert current["genre_pred_CNN"].tolist() == ["rock", "jazz"]
    assert current["genre_user"].tolist() == ["rock", "rock"]

    manifest = json.loads(s3_mock.get_object(Bucket=monitoring.S3_BUCKET, Key=catalog.USER_CATALOG_LATEST_KEY)["Body"].read())
    s3_mock.put_object(Bucket=monitoring.S3_BUCKET, Key=manifest["features"], Body=b"corrupted")
    with pytest.raises(ValueError, match="Integrite"):
        monitoring._load_recent_batches(s3_mock)


def test_small_sample_does_not_report_success(monitoring, s3_mock, tmp_path):
    short = pd.DataFrame({column: [1.0] * 24 for column in monitoring.FEATURE_COLUMNS})
    assert monitoring._run_drift_check(s3_mock, short, str(tmp_path / "report.html")) == {
        "status": "skipped", "n_current": 24,
    }


@pytest.mark.parametrize(("share", "expected"), [(0.49, "ok"), (0.50, "alert")])
def test_data_drift_boundary(monitoring, s3_mock, tmp_path, monkeypatch, share, expected):
    class Snapshot:
        def dict(self):
            return {"metrics": [{"metric_name": "DriftedColumnsCount", "value": {"count": 28, "share": share}}]}

        def save_html(self, path):
            Path(path).write_text("report", encoding="utf-8")

    class Dataset:
        @staticmethod
        def from_pandas(data, data_definition):
            return data

    class Report:
        def __init__(self, presets):
            pass

        def run(self, current, reference):
            return Snapshot()

    evidently = types.ModuleType("evidently")
    evidently.DataDefinition = lambda **kwargs: kwargs
    evidently.Dataset = Dataset
    evidently.Report = Report
    presets = types.ModuleType("evidently.presets")
    presets.DataDriftPreset = lambda: None
    monkeypatch.setitem(sys.modules, "evidently", evidently)
    monkeypatch.setitem(sys.modules, "evidently.presets", presets)
    frame = pd.DataFrame({column: [1.0] * 25 for column in monitoring.FEATURE_COLUMNS})
    s3_mock.put_object(Bucket=monitoring.S3_BUCKET, Key=monitoring.REFERENCE_CSV_PATH, Body=frame.to_csv(index=False))
    result = monitoring._run_drift_check(s3_mock, frame, str(tmp_path / "report.html"))
    assert result["status"] == expected


def test_data_drift_report_with_real_evidently(monitoring, s3_mock, tmp_path):
    rng = np.random.default_rng(42)
    reference = pd.DataFrame(rng.normal(size=(120, len(monitoring.FEATURE_COLUMNS))), columns=monitoring.FEATURE_COLUMNS)
    s3_mock.put_object(
        Bucket=monitoring.S3_BUCKET, Key=monitoring.REFERENCE_CSV_PATH,
        Body=reference.to_csv(index=False),
    )
    current = reference.iloc[:100] + 100
    result = monitoring._run_drift_check(s3_mock, current, str(tmp_path / "report.html"))
    assert result["status"] == "alert"
    assert result["drift_share"] >= 0.5
    assert result["n_current"] == 100
    assert s3_mock.get_object(Bucket=monitoring.S3_BUCKET, Key=result["report_key"])["ContentLength"] > 0


def test_mlflow_records_skips_separately_and_never_dispatches(monitoring, monkeypatch, tmp_path):
    import mlflow

    monkeypatch.setenv("MLFLOW_URI", "sqlite:///" + (tmp_path / "mlflow.db").as_posix())
    results = {
        "data": {"status": "skipped", "n_current": 0},
        "svm": {"status": "alert", "n_current": 50, "agreement": 0.7},
        "cnn": {"status": "ok", "n_current": 50, "agreement": 0.9},
    }
    monitoring._log_to_mlflow(results)
    runs = mlflow.search_runs(experiment_names=[monitoring.MLFLOW_MONITORING_EXPERIMENT])
    assert runs.iloc[0]["tags.data_status"] == "skipped"
    assert runs.iloc[0]["tags.svm_status"] == "alert"
    assert runs.iloc[0]["metrics.svm_agreement"] == 0.7
    assert monitoring._decide(results) == "alert"
    assert monitoring._decide({"data": results["data"]}) == "no_action"
