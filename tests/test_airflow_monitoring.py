import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from botocore.exceptions import ClientError


@pytest.fixture
def monitoring(monkeypatch):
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
    python.PythonOperator = python.BranchPythonOperator = FakeAirflowObject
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


@pytest.mark.parametrize(
    ("count", "mismatches", "expected"),
    [(49, 0, "skipped"), (50, 10, "ok"), (50, 11, "alert")],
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
        "genre_user": ["rock"] * 60,
        "genre_pred_feat": ["rock"] * 49 + [None] * 11,
        "genre_pred_CNN": ["jazz"] * 60,
    })
    assert monitoring._model_agreement(df, "genre_pred_feat") == {"status": "skipped", "n_current": 49}
    assert monitoring._model_agreement(df, "genre_pred_CNN")["status"] == "alert"
    assert monitoring._model_agreement(df.drop(columns="genre_pred_CNN"), "genre_pred_CNN")["status"] == "skipped"


def test_absent_catalog_is_skipped_and_other_s3_errors_propagate(monitoring, s3_mock):
    assert monitoring._load_recent_batches(s3_mock).empty
    monitoring.S3_BUCKET = "nonexistent-bucket"
    with pytest.raises(ClientError) as exc:
        monitoring._load_recent_batches(s3_mock)
    assert exc.value.response["Error"]["Code"] == "NoSuchBucket"


def test_window_and_small_sample_do_not_report_success(monitoring, s3_mock, tmp_path):
    df = pd.DataFrame({"genre_user": ["rock"] * 120, "genre_pred_feat": ["rock"] * 120, "sequence": range(120)})
    s3_mock.put_object(Bucket=monitoring.S3_BUCKET, Key=monitoring.OUTPUT_KEY_FEATURES, Body=df.to_csv(index=False))
    current = monitoring._load_recent_batches(s3_mock)
    assert len(current) == 100
    assert current["sequence"].tolist() == list(range(20, 120))
    short = pd.DataFrame({column: [1.0] * 49 for column in monitoring.FEATURE_COLUMNS})
    assert monitoring._run_drift_check(s3_mock, short, str(tmp_path / "report.html")) == {
        "status": "skipped", "n_current": 49,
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
    frame = pd.DataFrame({column: [1.0] * 50 for column in monitoring.FEATURE_COLUMNS})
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
