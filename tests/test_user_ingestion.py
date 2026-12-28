import importlib.util
import io
import json
import queue
import sys
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from dateutil.tz import tzlocal, tzoffset


TRACK_ID = "11111111-1111-4111-8111-111111111111"
OTHER_ID = "22222222-2222-4222-8222-222222222222"


@pytest.fixture
def etl(monkeypatch, app):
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
    python.PythonOperator = python.ShortCircuitOperator = FakeAirflowObject
    for name, module in (
        ("airflow", airflow), ("airflow.operators", operators),
        ("airflow.operators.empty", empty), ("airflow.operators.python", python),
    ):
        monkeypatch.setitem(sys.modules, name, module)

    path = Path(__file__).resolve().parent.parent / "infrastructure" / "airflow" / "dags" / "01b_etl_concat_csv2.py"
    spec = importlib.util.spec_from_file_location("musicai_etl_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.PROCESS_SINCE = datetime(1970, 1, 1, tzinfo=timezone.utc)
    return module


class _TaskInstance:
    def __init__(self):
        self.values = {}

    def xcom_push(self, key, value):
        self.values[key] = value

    def xcom_pull(self, task_ids, key):
        return self.values.get(key)


@pytest.fixture
def fresh_queue(app, tmp_path):
    state = app.st.session_state
    state.user_name = "tester"
    state.session_id = None
    state.batch_temp_dir = str(tmp_path)
    state.df_user_music_temp = pd.DataFrame(
        columns=["name", "original_name", "track_id", "genre_pred_feat", "genre_pred_CNN", "genre_user"]
    )
    state.features_user_temp = pd.DataFrame()
    state.spectro_user = pd.DataFrame(columns=["name", "spectro_percu", "spectro_harmo", "spectro_disp"])
    state.batch_audio_cache = {}
    state.batch_features_cache = {}
    state.batch_display_spectro_cache = {}
    state.active_row_idx = 0


def test_production_etl_is_disabled_by_default(etl, monkeypatch):
    monkeypatch.delenv("MUSICAI_PRODUCTION_ETL_ENABLED", raising=False)
    monkeypatch.setattr(etl.boto3, "client", lambda *args: pytest.fail("S3 ne doit pas être appelé"))
    etl._process_production(run_id="run-1")


def test_production_etl_receives_airflow_run_id_when_enabled(etl, monkeypatch):
    calls = []
    production = types.ModuleType("musicai_production_etl")
    production.run = lambda s3, bucket, run_id: calls.append((s3, bucket, run_id))
    monkeypatch.setitem(sys.modules, "musicai_production_etl", production)
    monkeypatch.setenv("MUSICAI_PRODUCTION_ETL_ENABLED", "true")
    monkeypatch.setattr(etl.boto3, "client", lambda *args: "s3-client")
    etl._process_production(run_id="run-1")
    assert calls == [("s3-client", "test-bucket", "run-1")]


def test_etl_runs_for_committed_music_and_retries_until_success(etl, s3_mock, monkeypatch):
    monkeypatch.setenv("MUSICAI_PRODUCTION_ETL_ENABLED", "false")
    ti = _TaskInstance()
    assert not etl._check_for_updates(ti=ti)

    uncommitted = f"{etl.INPUT_PREFIX_FEATURES}features_track_{TRACK_ID}.csv"
    s3_mock.put_object(Bucket=etl.S3_BUCKET, Key=uncommitted, Body=b"pending")
    assert not etl._check_for_updates(ti=ti)
    s3_mock.put_object(Bucket=etl.S3_BUCKET, Key=f"{etl.COMMIT_PREFIX}{TRACK_ID}.json", Body="{}")
    assert etl._check_for_updates(ti=ti)
    assert etl._check_for_updates(ti=ti)
    etl._mark_execution_success(ti=ti)
    assert not etl._check_for_updates(ti=ti)
    assert etl._check_for_updates(ti=ti, dag_run=types.SimpleNamespace(conf={"force": True}))
    etl._mark_execution_success(ti=ti)
    assert not etl._check_for_updates(ti=ti)

    s3_mock.put_object(Bucket=etl.S3_BUCKET, Key=uncommitted, Body=b"updated")
    assert etl._check_for_updates(ti=ti)
    s3_mock.put_object(Bucket=etl.S3_BUCKET, Key=f"{etl.COMMIT_PREFIX}{OTHER_ID}.json", Body="{}")
    etl._mark_execution_success(ti=ti)
    assert etl._check_for_updates(ti=ti)


def test_etl_rechecks_when_production_is_enabled_or_reviewed(etl, s3_mock, monkeypatch):
    from musicai_production_etl import DECISION_PREFIX

    monkeypatch.setenv("MUSICAI_PRODUCTION_ETL_ENABLED", "false")
    ti = _TaskInstance()
    s3_mock.put_object(Bucket=etl.S3_BUCKET, Key=f"{etl.COMMIT_PREFIX}{TRACK_ID}.json", Body="{}")
    assert etl._check_for_updates(ti=ti)
    etl._mark_execution_success(ti=ti)

    monkeypatch.setenv("MUSICAI_PRODUCTION_ETL_ENABLED", "true")
    assert etl._check_for_updates(ti=ti)
    etl._mark_execution_success(ti=ti)
    assert not etl._check_for_updates(ti=ti)
    s3_mock.put_object(Bucket=etl.S3_BUCKET, Key=f"{DECISION_PREFIX}{TRACK_ID}.json", Body='{"decision":"duplicate"}')
    assert etl._check_for_updates(ti=ti)
    etl._mark_execution_success(ti=ti)
    assert not etl._check_for_updates(ti=ti)


def test_audio_requires_45_seconds_after_trim(app, monkeypatch, tmp_path):
    monkeypatch.setattr(app, "load_and_validate_audio", lambda *args, **kwargs: (np.ones(50), 1))
    monkeypatch.setattr(app, "trim_audio", lambda y, sr: y[:44])
    with pytest.raises(ValueError, match="45"):
        app._analyze_one_file("test.wav", tmp_path, tmp_path, queue.Queue())


def test_audio_accepts_exactly_45_seconds_after_trim(app, monkeypatch, tmp_path):
    monkeypatch.setattr(app, "load_and_validate_audio", lambda *args, **kwargs: (np.ones(45), 1))
    monkeypatch.setattr(app, "trim_audio", lambda y, sr: y)
    monkeypatch.setattr(app, "preprocess_and_extract_segment", lambda y, sr: (y[15:45], sr))
    monkeypatch.setattr(app, "compute_features", lambda y, sr, filename: pd.DataFrame([{"filename": filename}]))
    monkeypatch.setattr(app, "calcul_image_pour_CNN", lambda y, sr: ({"harmo_file": "", "percu_file": ""}, None))
    monkeypatch.setattr(app, "call_predict_api", lambda features: "rock")
    monkeypatch.setattr(app, "call_predict_api_CNN", lambda payload: "rock")
    monkeypatch.setattr(app, "fig_spectrogram", lambda *args: None)
    monkeypatch.setattr(app, "_fig_to_png", lambda figure: b"png")
    result = app._analyze_one_file("test.wav", tmp_path, tmp_path, queue.Queue())
    assert len(result["y_seg"]) == 30


def test_duplicate_upload_names_get_distinct_local_identifiers(app, monkeypatch, fresh_queue):
    class Uploaded(io.BytesIO):
        def __init__(self, name):
            super().__init__(b"audio")
            self.name = name

    def analyze(name, tmp_dir, out_dir, status):
        return {
            "name": name, "y_seg": np.ones(2), "sr_seg": 1,
            "feats_df": pd.DataFrame([{"filename": name}]),
            "genre_feat": "rock", "genre_cnn": "rock",
            "harmo_path": str(out_dir / f"{name}_h.png"),
            "percu_path": str(out_dir / f"{name}_p.png"),
            "disp_path": str(out_dir / f"{name}_d.png"), "disp_spect_png": b"png",
        }

    monkeypatch.setattr(app, "_analyze_one_file", analyze)
    app.st.session_state.user_name = "tester"
    app._process_loaded_files([Uploaded("mon titre.wav"), Uploaded("mon_titre.wav")])
    df = app.st.session_state.df_user_music_temp
    assert df["track_id"].nunique() == 2
    assert df["name"].nunique() == 2
    assert set(df["original_name"]) == {"mon titre.wav", "mon_titre.wav"}
def test_failed_analysis_does_not_lock_queue(app, monkeypatch, fresh_queue):
    class Uploaded(io.BytesIO):
        name = "bad.wav"

    def fail(*args):
        raise ValueError("fichier invalide")

    monkeypatch.setattr(app, "_analyze_one_file", fail)
    app._process_loaded_files([Uploaded(b"bad")])
    state = app.st.session_state
    assert state.df_user_music_temp.empty
    assert not state.load_locked
    assert "bad.wav" in state.analysis_errors[0]


def test_incomplete_upload_is_hidden_and_retry_is_idempotent(app, batch_session, s3_mock, etl, monkeypatch):
    state = app.st.session_state
    row = state.df_user_music_temp.iloc[0]
    original_put = s3_mock.put_object

    def fail_spectro(**kwargs):
        if kwargs["Key"].startswith(app.SPECTRO_CSV_PREFIX):
            raise RuntimeError("interruption")
        return original_put(**kwargs)

    monkeypatch.setattr(s3_mock, "put_object", fail_spectro)
    with pytest.raises(RuntimeError, match="interruption"):
        app._save_one_tagged_row(s3_mock, row, state.features_user_temp, state.spectro_user)
    assert etl._list_matching_files(
        s3_mock, etl.INPUT_PREFIX_FEATURES, etl.FEATURES_FILENAME_RE, etl._committed_track_ids(s3_mock),
    ) == []
    feature_key = f"{app.FEATURES_USER_PREFIX}features_track_{TRACK_ID}.csv"
    assert not app._is_committed_csv(s3_mock, feature_key)

    monkeypatch.setattr(s3_mock, "put_object", original_put)
    app._save_one_tagged_row(s3_mock, row, state.features_user_temp, state.spectro_user)
    app._save_one_tagged_row(s3_mock, row, state.features_user_temp, state.spectro_user)
    assert len(etl._list_matching_files(
        s3_mock, etl.INPUT_PREFIX_FEATURES, etl.FEATURES_FILENAME_RE, etl._committed_track_ids(s3_mock),
    )) == 1
    assert app._is_committed_csv(s3_mock, feature_key)
    saved = pd.read_csv(io.BytesIO(s3_mock.get_object(Bucket=app.BUCKET, Key=feature_key)["Body"].read()))
    assert len(saved) == 1
    assert saved.loc[0, "label"] == "rock"
    assert saved.loc[0, "track_id"] == TRACK_ID
    marker = json.loads(s3_mock.get_object(Bucket=app.BUCKET, Key=f"{app.INGESTION_COMMIT_PREFIX}{TRACK_ID}.json")["Body"].read())
    assert marker["features"] == feature_key
    assert marker["original"] == f"{app.ORIGINAL_MUSIC_PREFIX}{TRACK_ID}.wav"
    assert s3_mock.get_object(Bucket=app.BUCKET, Key=marker["original"])["Body"].read() == b"original audio"


def test_missing_original_fails_before_commit(app, batch_session, s3_mock, tmp_path):
    (tmp_path / batch_session["name"]).unlink()
    row = app.st.session_state.df_user_music_temp.iloc[0]
    with pytest.raises(FileNotFoundError, match="original"):
        app._save_one_tagged_row(s3_mock, row, app.st.session_state.features_user_temp, app.st.session_state.spectro_user)
    result = s3_mock.list_objects_v2(Bucket=app.BUCKET, Prefix=f"{app.INGESTION_COMMIT_PREFIX}{TRACK_ID}.json")
    assert result.get("KeyCount", 0) == 0


def test_legacy_marker_retry_uploads_original(app, batch_session, s3_mock):
    marker_key = f"{app.INGESTION_COMMIT_PREFIX}{TRACK_ID}.json"
    marker = {
        "track_id": TRACK_ID,
        "features": f"{app.FEATURES_USER_PREFIX}features_track_{TRACK_ID}.csv",
        "spectro": f"{app.SPECTRO_CSV_PREFIX}spectro_track_{TRACK_ID}.csv",
    }
    s3_mock.put_object(Bucket=app.BUCKET, Key=marker_key, Body=json.dumps(marker))
    state = app.st.session_state
    app._save_one_tagged_row(s3_mock, state.df_user_music_temp.iloc[0], state.features_user_temp, state.spectro_user)
    updated = json.loads(s3_mock.get_object(Bucket=app.BUCKET, Key=marker_key)["Body"].read())
    assert updated["original"] == f"{app.ORIGINAL_MUSIC_PREFIX}{TRACK_ID}.wav"
    assert s3_mock.get_object(Bucket=app.BUCKET, Key=updated["original"])["Body"].read() == b"original audio"


def test_save_failure_keeps_track_for_retry(app, batch_session, s3_mock, monkeypatch):
    state = app.st.session_state
    original_put = s3_mock.put_object
    errors = []
    monkeypatch.setattr(app.boto3, "client", lambda service: s3_mock)
    monkeypatch.setattr(app.st, "error", errors.append)

    def fail_spectro(**kwargs):
        if kwargs["Key"].startswith(app.SPECTRO_CSV_PREFIX):
            raise RuntimeError("interruption")
        return original_put(**kwargs)

    monkeypatch.setattr(s3_mock, "put_object", fail_spectro)
    app._save_tagged_rows()
    assert len(state.df_user_music_temp) == 1
    assert "interruption" in errors[0]
    monkeypatch.setattr(s3_mock, "put_object", original_put)
    app._save_tagged_rows()
    assert state.df_user_music_temp.empty
    assert app._is_committed_csv(s3_mock, f"{app.FEATURES_USER_PREFIX}features_track_{TRACK_ID}.csv")


def test_same_original_name_cannot_overwrite_another_track(app, batch_session, s3_mock):
    state = app.st.session_state
    row = state.df_user_music_temp.iloc[0].copy()
    app._save_one_tagged_row(s3_mock, row, state.features_user_temp, state.spectro_user)
    row["track_id"] = OTHER_ID
    row["genre_user"] = "jazz"
    app._save_one_tagged_row(s3_mock, row, state.features_user_temp, state.spectro_user)
    keys = s3_mock.list_objects_v2(Bucket=app.BUCKET, Prefix=app.MUSIC_FILES_PREFIX)["Contents"]
    assert {obj["Key"] for obj in keys} == {
        f"{app.MUSIC_FILES_PREFIX}{TRACK_ID}.wav",
        f"{app.MUSIC_FILES_PREFIX}{OTHER_ID}.wav",
    }


def test_etl_ingests_committed_tracks_and_preserves_legacy_output(app, batch_session, s3_mock, etl):
    state = app.st.session_state
    row = state.df_user_music_temp.iloc[0]
    legacy = pd.DataFrame([{"filename": "old.wav", "label": "blues", "date": "2026-01-01T00:00:00Z"}])
    s3_mock.put_object(Bucket=app.BUCKET, Key=etl.OUTPUT_KEY_FEATURES, Body=legacy.to_csv(index=False))
    app._save_one_tagged_row(s3_mock, row, state.features_user_temp, state.spectro_user)
    other_row = row.copy()
    other_row["track_id"] = OTHER_ID
    app._save_one_tagged_row(s3_mock, other_row, state.features_user_temp, state.spectro_user)
    etl._concat_features()
    etl._concat_spectro()
    etl._concat_features()
    def read(key):
        return pd.read_csv(io.BytesIO(s3_mock.get_object(Bucket=app.BUCKET, Key=key)["Body"].read()))
    features = read(etl.OUTPUT_KEY_FEATURES)
    spectro = read(etl.OUTPUT_KEY_SPECTRO)
    assert len(features) == 3
    assert "old.wav" in features["filename"].values
    assert features[features["track_id"] == TRACK_ID].iloc[0]["label"] == "rock"
    assert set(spectro["track_id"]) == {TRACK_ID, OTHER_ID}
    assert set(spectro["label"]) == {"rock"}
    etl._publish_catalog()
    from musicai_catalog import collect_user_tracks
    tracks = collect_user_tracks(s3_mock, app.BUCKET)
    assert set(tracks["track_id"]) == {TRACK_ID, OTHER_ID}
    assert set(tracks["audio_key"]) == {f"{app.MUSIC_FILES_PREFIX}{track_id}.wav" for track_id in (TRACK_ID, OTHER_ID)}


def test_etl_incremental_dates_accept_mixed_iso_formats(etl):
    existing = pd.DataFrame([
        {"source_key": "old.csv", "date": "2026-01-01 00:00:00+00:00"},
        {"source_key": "track.csv", "date": "2026-12-17T12:00:00.123456+00:00"},
    ])
    newer = {
        "key": "track.csv",
        "last_modified": datetime(2026, 12, 17, 12, 0, 1, 123456, tzinfo=timezone.utc),
    }
    unchanged = {
        "key": "old.csv", "last_modified": datetime(2026, 1, 1, tzinfo=timezone.utc),
    }

    assert etl._filter_unprocessed([unchanged, newer], existing) == [newer]


@pytest.mark.parametrize("s3_timezone", [tzlocal(), tzoffset("S3", 7200)], ids=["tzlocal", "offset"])
def test_etl_merge_dates_preserve_history_and_latest_version(etl, s3_mock, s3_timezone):
    modified = datetime(2026, 12, 17, 14, 0, 1, 654321, tzinfo=s3_timezone)
    previous_date = (modified.astimezone(timezone.utc) - timedelta(seconds=1)).isoformat()
    existing = pd.DataFrame([
        {"filename": "historic.wav", "label": "blues", "date": "2026-01-01 00:00:00+00:00"},
        {"track_id": TRACK_ID, "label": "rock", "date": previous_date},
    ])
    before = existing.copy(deep=True)
    filename = f"features_track_{TRACK_ID}.csv"
    key = f"{etl.INPUT_PREFIX_FEATURES}{filename}"
    s3_mock.put_object(
        Bucket=etl.S3_BUCKET, Key=key,
        Body=pd.DataFrame([{"track_id": TRACK_ID, "label": "jazz"}]).to_csv(index=False),
    )
    files = [{"key": key, "filename": filename, "last_modified": modified}]

    merged = etl._merge_and_dedup(existing, files, s3_mock)

    assert len(merged) == 2
    assert merged.loc[merged["filename"] == "historic.wav", "label"].tolist() == ["blues"]
    latest = merged.loc[merged["track_id"] == TRACK_ID].iloc[0]
    assert latest["label"] == "jazz"
    assert latest["date"] == pd.Timestamp(modified.astimezone(timezone.utc))
    assert merged["date"].notna().all()
    assert str(merged["date"].dtype) == "datetime64[ns, UTC]"
    pd.testing.assert_frame_equal(existing, before)
    reloaded = pd.read_csv(io.StringIO(merged.to_csv(index=False)))
    assert etl._filter_unprocessed(files, reloaded) == []
