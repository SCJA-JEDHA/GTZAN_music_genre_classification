import json
from types import SimpleNamespace

import pytest
from mlflow import MlflowClient

from training import monitoring_retraining as retraining


BUCKET = "test-bucket"


class Page(list):
    def __init__(self, values, token=None):
        super().__init__(values)
        self.token = token


class Client:
    def __init__(self, pages):
        self.pages = pages

    def get_experiment_by_name(self, name):
        assert name == "music_monitoring"
        return SimpleNamespace(experiment_id="1")

    def search_runs(self, experiment_ids, filter_string, max_results, page_token):
        assert experiment_ids == ["1"]
        assert "attributes.status = 'FINISHED'" in filter_string
        assert "tags.trigger_source = 'airflow_monitoring'" in filter_string
        return self.pages[page_token]


def run(run_id, data="ok", svm="ok", cnn="ok"):
    return SimpleNamespace(
        info=SimpleNamespace(run_id=run_id * 32),
        data=SimpleNamespace(tags={"data_status": data, "svm_status": svm, "cnn_status": cnn}),
    )


def test_alert_mapping_pagination_and_no_alert(s3_mock):
    retraining._activation(s3_mock, BUCKET, 1000)
    client = Client({
        None: Page([run("a", svm="alert"), run("b", cnn="alert")], "next"),
        "next": Page([run("c", data="alert"), run("d", data="skipped")]),
    })
    plan, uri = retraining.poll(client, s3_mock, BUCKET, "10", "1", 2000)
    assert plan == {"svm": ["a" * 32, "c" * 32], "cnn": ["b" * 32, "c" * 32]}
    assert uri.endswith("/plans/10-1.json")

    empty, uri = retraining.poll(Client({None: Page([run("d")])}), s3_mock, BUCKET, "11", "1", 2000)
    assert empty == {"svm": [], "cnn": []}
    assert uri == ""


def test_success_deduplicates_and_failure_retries_after_24_hours(s3_mock):
    retraining._activation(s3_mock, BUCKET, 1000)
    client = Client({None: Page([run("a", data="alert")])})
    plan, uri = retraining.poll(client, s3_mock, BUCKET, "10", "1", 2000)
    assert plan["svm"] == plan["cnn"] == ["a" * 32]
    retraining.begin(s3_mock, BUCKET, "svm", uri, "10", "1", 3000)
    retraining.begin(s3_mock, BUCKET, "cnn", uri, "10", "1", 3000)
    retraining.complete(s3_mock, BUCKET, "svm", uri, "10", "1")

    plan, _ = retraining.poll(client, s3_mock, BUCKET, "11", "1", 3000 + retraining.COOLDOWN_MS - 1)
    assert plan == {"svm": [], "cnn": []}
    plan, retry = retraining.poll(client, s3_mock, BUCKET, "12", "1", 3000 + retraining.COOLDOWN_MS)
    assert plan == {"svm": [], "cnn": ["a" * 32]}
    retraining.begin(s3_mock, BUCKET, "cnn", retry, "12", "1", 3000 + retraining.COOLDOWN_MS)
    retraining.complete(s3_mock, BUCKET, "cnn", retry, "12", "1")
    plan, _ = retraining.poll(client, s3_mock, BUCKET, "13", "1", 3000 + 2 * retraining.COOLDOWN_MS)
    assert plan == {"svm": [], "cnn": []}


def test_new_alert_waits_for_model_cooldown(s3_mock):
    retraining._activation(s3_mock, BUCKET, 1000)
    first = Client({None: Page([run("a", svm="alert")])})
    _, uri = retraining.poll(first, s3_mock, BUCKET, "10", "1", 2000)
    retraining.begin(s3_mock, BUCKET, "svm", uri, "10", "1", 3000)
    retraining.complete(s3_mock, BUCKET, "svm", uri, "10", "1")
    second = Client({None: Page([run("a", svm="alert"), run("b", svm="alert")])})
    assert not retraining.poll(second, s3_mock, BUCKET, "11", "1", 4000)[0]["svm"]
    assert retraining.poll(second, s3_mock, BUCKET, "12", "1", 3000 + retraining.COOLDOWN_MS)[0]["svm"] == ["b" * 32]


def test_invalid_status_or_state_fails_instead_of_skipping(s3_mock):
    retraining._activation(s3_mock, BUCKET, 1000)
    with pytest.raises(ValueError, match="Statuts de monitoring invalides"):
        retraining.poll(Client({None: Page([run("a", data="unknown")])}), s3_mock, BUCKET, "1", "1", 2000)
    s3_mock.put_object(Bucket=BUCKET, Key=f"{retraining.PREFIX}/state/svm.json", Body=json.dumps({"last_attempt_ms": "bad"}))
    with pytest.raises(ValueError, match="État de réentraînement invalide"):
        retraining.poll(Client({None: Page([])}), s3_mock, BUCKET, "1", "1", 2000)


def test_missing_experiment_fails_without_losing_activation_time(s3_mock):
    class MissingExperiment:
        def get_experiment_by_name(self, name):
            return None

    with pytest.raises(ValueError, match="introuvable"):
        retraining.poll(MissingExperiment(), s3_mock, BUCKET, "1", "1", 1000)
    assert retraining._activation(s3_mock, BUCKET, 2000) == 1000


def test_plan_must_match_current_run_and_cooldown_is_rechecked(s3_mock):
    retraining._activation(s3_mock, BUCKET, 1000)
    _, uri = retraining.poll(Client({None: Page([run("a", svm="alert")])}), s3_mock, BUCKET, "10", "1", 2000)
    with pytest.raises(ValueError, match="Plan de monitoring invalide"):
        retraining.begin(s3_mock, BUCKET, "svm", uri, "11", "1", 3000)
    retraining.begin(s3_mock, BUCKET, "svm", uri, "10", "1", 3000)
    with pytest.raises(ValueError, match="Limite de 24 heures"):
        retraining.begin(s3_mock, BUCKET, "svm", uri, "10", "1", 4000)


def test_real_mlflow_search_ignores_historical_and_unfinished_runs(tmp_path, s3_mock, monkeypatch):
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    client = MlflowClient(tracking_uri=(tmp_path / "mlruns").as_uri())
    experiment = client.create_experiment("music_monitoring")

    def create(start, status):
        item = client.create_run(
            experiment,
            start_time=start,
            tags={"trigger_source": "airflow_monitoring", "data_status": "ok",
                  "svm_status": "alert", "cnn_status": "ok"},
        )
        if status:
            client.set_terminated(item.info.run_id, status=status, end_time=start + 1)
        return item.info.run_id

    create(500, "FINISHED")
    retraining._activation(s3_mock, BUCKET, 1000)
    expected = create(1500, "FINISHED")
    create(1600, None)
    create(1700, "FAILED")
    plan, _ = retraining.poll(client, s3_mock, BUCKET, "10", "1", 2000)
    assert plan == {"svm": [expected], "cnn": []}
