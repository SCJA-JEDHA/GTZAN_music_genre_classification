"""Opt-in Docker checks, without production credentials, tunnels or host ports."""

import json
import os
import secrets
import subprocess
import time
import uuid
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
AIRFLOW = ROOT / "infrastructure" / "airflow"
IMAGE = os.environ.get("MUSICAI_AIRFLOW_TEST_IMAGE")
pytestmark = pytest.mark.skipif(not IMAGE, reason="Set MUSICAI_AIRFLOW_TEST_IMAGE to a built image")


def docker(*args, check=True, timeout=180, env=None):
    result = subprocess.run(
        ["docker", *args], capture_output=True, text=True, timeout=timeout, env=env,
    )
    if check and result.returncode:
        pytest.fail(f"Docker command failed:\n{result.stdout}\n{result.stderr}")
    return result


@pytest.fixture
def compose_env(tmp_path):
    empty = tmp_path / "empty.env"
    empty.write_text("", encoding="utf-8")
    return {
        **os.environ,
        "ENV_FILE_PATH": str(empty),
        "AIRFLOW_PROJ_DIR": str(tmp_path),
        "AIRFLOW_UID": "50000",
        "POSTGRES_PASSWORD": "test-only",
        "AIRFLOW__DATABASE__SQL_ALCHEMY_CONN": "postgresql+psycopg2://airflow:test-only@postgres/airflow",
        "AIRFLOW__CELERY__RESULT_BACKEND": "db+postgresql://airflow:test-only@postgres/airflow",
        "AIRFLOW__CORE__FERNET_KEY": "test-only",
        "AIRFLOW__WEBSERVER__SECRET_KEY": "test-only",
    }


def test_compose_keeps_tunnel_opt_in_and_ports_local(compose_env):
    args = [
        "compose", "--env-file", compose_env["ENV_FILE_PATH"],
        "-f", str(AIRFLOW / "docker-compose.yaml"),
    ]
    config = json.loads(docker(*args, "config", "--format", "json", env=compose_env).stdout)
    services = config["services"]
    assert services["postgres"]["image"] == "postgres:16"
    for service in services.values():
        for port in service.get("ports", []):
            assert port["host_ip"] == "127.0.0.1"
    enabled = docker(*args, "config", "--services", env={**compose_env, "COMPOSE_PROFILES": ""}).stdout.splitlines()
    assert "ngrok" not in enabled
    missing_key = {**compose_env, "AIRFLOW__CORE__FERNET_KEY": ""}
    result = docker(*args, "config", "--quiet", env=missing_key, check=False)
    assert result.returncode != 0
    assert "Fernet" in result.stderr


def test_image_dependencies_and_real_dag_imports():
    docker("run", "--rm", "--entrypoint", "python", IMAGE, "-m", "pip", "check")
    code = """
from airflow.models import DagBag
from airflow.configuration import conf
assert conf.get('core', 'executor') == 'CeleryExecutor'
bag = DagBag('/opt/airflow/dags', include_examples=False)
assert not bag.import_errors, bag.import_errors
assert '01b_etl_csv_musicAI2' in bag.dags, bag.dags.keys()
assert set(bag.dags) == {'01b_etl_csv_musicAI2', '02_monitoring_drift_musicAI_cyril', '03_retraining_dataset_report_musicAI'}, bag.dags.keys()
assert 'process_production' in bag.dags['01b_etl_csv_musicAI2'].task_ids
catalog = bag.dags['01b_etl_csv_musicAI2'].get_task('publish_catalog')
assert catalog.upstream_task_ids == {'concat_features', 'concat_spectro'}
assert catalog.downstream_task_ids == {'process_production'}
assert bag.dags['01b_etl_csv_musicAI2'].get_task('check_for_updates').downstream_task_ids == {'concat_features', 'concat_spectro'}
assert bag.dags['01b_etl_csv_musicAI2'].get_task('process_production').downstream_task_ids == {'mark_execution_success'}
assert bag.dags['02_monitoring_drift_musicAI_cyril'].get_task('check_for_updates').downstream_task_ids == {'monitoring_drift_and_decide'}
print('Real DAGs imported successfully')
"""
    docker(
        "run", "--rm", "--network", "none",
        "--env", "AIRFLOW__CORE__LOAD_EXAMPLES=False",
        "--env", "AIRFLOW__CORE__EXECUTOR=CeleryExecutor",
        "--env", "AWS_EC2_METADATA_DISABLED=true",
        "--mount", f"type=bind,source={AIRFLOW / 'dags'},target=/opt/airflow/dags,readonly",
        "--mount", f"type=bind,source={ROOT / 'apps' / 'frontend' / 'audio_pipeline.py'},target=/opt/airflow/plugins/audio_pipeline.py,readonly",
        "--mount", f"type=bind,source={ROOT / 'apps' / 'frontend' / 'musicai_catalog.py'},target=/opt/airflow/plugins/musicai_catalog.py,readonly",
        "--entrypoint", "python", IMAGE, "-c", code,
    )


def test_incremental_catalog_dates_with_runtime_pandas():
    code = """
import io
import runpy
from datetime import datetime, timedelta, timezone
from dateutil.tz import tzlocal
import pandas as pd
etl = runpy.run_path('/opt/airflow/dags/01b_etl_concat_csv2.py')
track_id = '11111111-1111-4111-8111-111111111111'
modified = datetime(2026, 12, 17, 14, 0, 1, 654321, tzinfo=tzlocal())
previous = (modified.astimezone(timezone.utc) - timedelta(seconds=1)).isoformat()
existing = pd.DataFrame([
    {'filename': 'historic.wav', 'label': 'blues', 'date': '2026-01-01 00:00:00+00:00'},
    {'track_id': track_id, 'label': 'rock', 'date': previous, 'source_key': 'track.csv'},
])
files = [{'key': 'track.csv', 'filename': f'features_track_{track_id}.csv', 'last_modified': modified}]
assert etl['_filter_unprocessed'](files, existing) == files
class S3:
    def get_object(self, **kwargs):
        body = pd.DataFrame([{'track_id': track_id, 'label': 'jazz'}]).to_csv(index=False).encode()
        return {'Body': io.BytesIO(body)}
merged = etl['_merge_and_dedup'](existing, files, S3())
assert len(merged) == 2, merged
assert merged.loc[merged['filename'] == 'historic.wav', 'label'].tolist() == ['blues']
latest = merged.loc[merged['track_id'] == track_id].iloc[0]
assert latest['label'] == 'jazz', merged
assert latest['date'] == pd.Timestamp(modified.astimezone(timezone.utc)), merged
assert merged['date'].notna().all(), merged
reloaded = pd.read_csv(io.StringIO(merged.to_csv(index=False)))
assert etl['_filter_unprocessed'](files, reloaded) == []
print(f'UTC merge and incremental dates validated with pandas {pd.__version__}')
"""
    docker(
        "run", "--rm", "--network", "none",
        "--env", "AWS_EC2_METADATA_DISABLED=true",
        "--mount", f"type=bind,source={AIRFLOW / 'dags'},target=/opt/airflow/dags,readonly",
        "--mount", f"type=bind,source={ROOT / 'apps' / 'frontend' / 'musicai_catalog.py'},target=/opt/airflow/plugins/musicai_catalog.py,readonly",
        "--entrypoint", "python", IMAGE, "-c", code,
    )


def test_image_publishes_and_collects_user_catalog():
    code = """
import pandas as pd
import musicai_catalog as catalog
track_id = '11111111-1111-4111-8111-111111111111'
features = pd.DataFrame([{
    **{column: 1.0 for column in catalog.FEATURE_COLUMNS},
    'track_id': track_id, 'original_name': 'song.wav', 'label': 'rock', 'genre_user': 'rock',
}])
spectro = pd.DataFrame([{
    'track_id': track_id, 'label': 'rock',
    'path_wav': f'{catalog.MUSIC_FILES_PREFIX}{track_id}.wav',
    'path_harmo': f'{catalog.SPECTRO_USER_PREFIX}{track_id}_harmo.png',
    'path_percu': f'{catalog.SPECTRO_USER_PREFIX}{track_id}_percu.png',
    'path': f'{catalog.SPECTRO_USER_PREFIX}{track_id}_disp.png',
}])
class S3:
    def __init__(self):
        self.bodies = {}
    def get_object(self, Bucket, Key):
        import io
        from botocore.exceptions import ClientError
        if Key not in self.bodies:
            raise ClientError({'Error': {'Code': 'NoSuchKey'}}, 'GetObject')
        return {'Body': io.BytesIO(self.bodies[Key])}
    def put_object(self, Bucket, Key, Body, **kwargs):
        self.bodies[Key] = Body.encode() if isinstance(Body, str) else Body
    def head_object(self, Bucket, Key):
        assert Key in self.bodies, Key
s3 = S3()
for key, body in (
    (catalog.OUTPUT_KEY_FEATURES, features.to_csv(index=False)),
    (catalog.OUTPUT_KEY_SPECTRO, spectro.to_csv(index=False)),
    (catalog.INGESTION_COMMIT_PREFIX + track_id + '.json', '{}'),
    *((key, 'asset') for key in spectro.iloc[0][['path_wav','path_harmo','path_percu','path']]),
):
    s3.put_object(Bucket='test', Key=key, Body=body)
catalog.publish_user_catalog(s3, 'test')
tracks = catalog.collect_user_tracks(s3, 'test')
assert tracks['track_id'].tolist() == [track_id]
assert tracks['audio_key'].tolist() == [spectro.iloc[0]['path_wav']]
before = dict(s3.bodies)
catalog.publish_user_catalog(s3, 'test')
assert s3.bodies == before
print(f'User catalogue publication validated with pandas {pd.__version__}')
"""
    docker(
        "run", "--rm", "--network", "none",
        "--env", "PYTHONPATH=/opt/airflow/plugins",
        "--mount", f"type=bind,source={ROOT / 'apps' / 'frontend' / 'musicai_catalog.py'},target=/opt/airflow/plugins/musicai_catalog.py,readonly",
        "--entrypoint", "python", IMAGE, "-c", code,
    )


def test_image_can_evaluate_drift_and_reload_a_model():
    code = """
import tempfile
import numpy as np
import pandas as pd
import mlflow.sklearn
from sklearn.svm import SVC
from evidently import Dataset, DataDefinition, Report
from evidently.presets import DataDriftPreset
rng = np.random.default_rng(42)
frame = pd.DataFrame({'feature': rng.normal(size=100)})
definition = DataDefinition(numerical_columns=['feature'])
result = Report([DataDriftPreset()]).run(
    reference_data=Dataset.from_pandas(frame, data_definition=definition),
    current_data=Dataset.from_pandas(frame + 100, data_definition=definition),
).dict()
assert result['metrics'], result
model = SVC().fit(frame, [0] * 50 + [1] * 50)
with tempfile.TemporaryDirectory() as directory:
    path = directory + '/model'
    mlflow.sklearn.save_model(model, path)
    restored = mlflow.sklearn.load_model(path)
    np.testing.assert_array_equal(restored.predict(frame), model.predict(frame))
print('Evidently report and MLflow model round-trip succeeded')
"""
    docker(
        "run", "--rm", "--network", "none",
        "--env", "DO_NOT_TRACK=1", "--env", "EVIDENTLY_DISABLE_TELEMETRY=1",
        "--entrypoint", "python", IMAGE, "-c", code,
    )


def test_scheduler_executes_task_on_celery_worker(tmp_path, compose_env):
    suffix = uuid.uuid4().hex[:12]
    network = f"musicai-runtime-{suffix}"
    logs = f"musicai-runtime-logs-{suffix}"
    postgres = f"musicai-runtime-pg-{suffix}"
    redis = f"musicai-runtime-redis-{suffix}"
    scheduler = f"musicai-runtime-scheduler-{suffix}"
    worker = f"musicai-runtime-worker-{suffix}"
    password = secrets.token_hex(24)
    environment = {
        "AIRFLOW__DATABASE__SQL_ALCHEMY_CONN": f"postgresql+psycopg2://airflow:{password}@{postgres}/airflow",
        "AIRFLOW__CELERY__RESULT_BACKEND": f"db+postgresql://airflow:{password}@{postgres}/airflow",
        "AIRFLOW__CELERY__BROKER_URL": f"redis://{redis}:6379/0",
        "AIRFLOW__CORE__EXECUTOR": "CeleryExecutor",
        "AIRFLOW__CORE__LOAD_EXAMPLES": "False",
        "AIRFLOW__CORE__DAGS_ARE_PAUSED_AT_CREATION": "True",
        "AIRFLOW__CELERY__WORKER_CONCURRENCY": "1",
        "AIRFLOW__WEBSERVER__SECRET_KEY": secrets.token_hex(32),
        "AIRFLOW__SCHEDULER__MIN_FILE_PROCESS_INTERVAL": "5",
        "AIRFLOW__SCHEDULER__DAG_DIR_LIST_INTERVAL": "5",
        "AWS_EC2_METADATA_DISABLED": "true",
    }
    dag_dir = tmp_path / "dags"
    dag_dir.mkdir(mode=0o755)
    dag_dir.chmod(0o755)
    dag = dag_dir / "musicai_runtime_smoke.py"
    dag.write_text(
        "from datetime import datetime\n"
        "from airflow import DAG\n"
        "from airflow.operators.python import PythonOperator\n"
        "def compute():\n"
        "    return 42\n"
        "with DAG('musicai_runtime_smoke', start_date=datetime(2026, 1, 1), "
        "schedule=None, catchup=False) as dag:\n"
        "    PythonOperator(task_id='compute', python_callable=compute)\n",
        encoding="utf-8",
    )
    dag.chmod(0o644)
    common = ["--network", network, "--mount", f"type=volume,source={logs},target=/opt/airflow/logs"]
    common += ["--mount", f"type=bind,source={dag_dir},target=/opt/airflow/dags,readonly"]
    common += [
        "--mount",
        f"type=bind,source={ROOT / 'apps' / 'frontend' / 'audio_pipeline.py'},target=/opt/airflow/plugins/audio_pipeline.py,readonly",
        "--mount",
        f"type=bind,source={ROOT / 'apps' / 'frontend' / 'musicai_catalog.py'},target=/opt/airflow/plugins/musicai_catalog.py,readonly",
    ]
    for key, value in environment.items():
        common += ["--env", f"{key}={value}"]
    containers = []
    network_created = volume_created = False
    try:
        docker("network", "create", "--internal", network)
        network_created = True
        docker("volume", "create", logs)
        volume_created = True
        for name, options, image in (
            (postgres, ["--tmpfs", "/var/lib/postgresql/data:rw", "--env", "POSTGRES_USER=airflow",
                        "--env", f"POSTGRES_PASSWORD={password}", "--env", "POSTGRES_DB=airflow"], "postgres:16"),
            (redis, [], "redis:7.2-bookworm"),
        ):
            containers.append(name)
            docker("run", "--detach", "--name", name, "--network", network, *options, image)
        deadline = time.monotonic() + 60
        while docker("exec", postgres, "pg_isready", "-U", "airflow", check=False).returncode:
            assert time.monotonic() < deadline, "PostgreSQL 16 did not become ready"
            time.sleep(1)
        config = json.loads(docker(
            "compose", "--env-file", compose_env["ENV_FILE_PATH"],
            "-f", str(AIRFLOW / "docker-compose.yaml"), "config", "--format", "json", env=compose_env,
        ).stdout)
        # Compose config escapes literal dollars for reuse as a Compose file.
        init_command = [part.replace("$$", "$") for part in config["services"]["airflow-init"]["command"]]
        init_environment = config["services"]["airflow-init"]["environment"]
        docker(
            "run", "--rm", *common, "--user", "0:0",
            "--env", f"_AIRFLOW_DB_MIGRATE={init_environment['_AIRFLOW_DB_MIGRATE']}",
            "--env", f"_AIRFLOW_WWW_USER_CREATE={init_environment['_AIRFLOW_WWW_USER_CREATE']}",
            "--entrypoint", "/bin/bash", IMAGE, *init_command,
        )
        for name, command in ((scheduler, ["scheduler"]), (worker, ["celery", "worker"])):
            containers.append(name)
            docker("run", "--detach", "--name", name, *common, IMAGE, *command)
        docker(
            "exec", scheduler, "python", "-c",
            "from pathlib import Path; Path('/opt/airflow/dags/musicai_runtime_smoke.py').read_text()",
        )
        deadline = time.monotonic() + 120
        ready = (
            "from airflow.models.serialized_dag import SerializedDagModel; "
            "assert SerializedDagModel.get('musicai_runtime_smoke') is not None, "
            "'Synthetic DAG was not serialized by the scheduler'"
        )
        while True:
            result = docker("exec", scheduler, "python", "-c", ready, check=False)
            if result.returncode == 0:
                break
            assert time.monotonic() < deadline, result.stdout + result.stderr
            time.sleep(3)
        docker("exec", scheduler, "airflow", "dags", "unpause", "musicai_runtime_smoke")
        docker("exec", scheduler, "airflow", "dags", "trigger", "musicai_runtime_smoke", "--run-id", "runtime-check")
        verify = """
from airflow.models import DagRun, TaskInstance, XCom
from airflow.utils.session import create_session
with create_session() as session:
    run = session.query(DagRun).filter_by(dag_id='musicai_runtime_smoke', run_id='runtime-check').one()
    print('DAG state:', run.state)
    assert run.state == 'success', run.state
    task = session.query(TaskInstance).filter_by(dag_id=run.dag_id, run_id=run.run_id, task_id='compute').one()
    assert task.hostname, 'Task was not executed by a worker'
    assert XCom.get_one(dag_id=run.dag_id, run_id=run.run_id, task_id='compute', key='return_value', session=session) == 42
"""
        deadline = time.monotonic() + 180
        while True:
            result = docker("exec", scheduler, "python", "-c", verify, check=False)
            if result.returncode == 0:
                break
            assert time.monotonic() < deadline, result.stdout + result.stderr
            time.sleep(3)
    finally:
        if containers:
            for name in (scheduler, worker):
                if name in containers:
                    result = docker("logs", "--tail", "60", name, check=False)
                    print(f"{name}:\n{result.stdout}\n{result.stderr}")
            docker("rm", "--force", "--volumes", *containers)
        if volume_created:
            docker("volume", "rm", logs)
        if network_created:
            docker("network", "rm", network)
