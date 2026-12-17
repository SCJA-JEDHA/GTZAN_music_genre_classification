import io
import json
from pathlib import Path
import runpy

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
from botocore.exceptions import ClientError

from scripts import recover_legacy_user_music as recovery
from apps.frontend import musicai_catalog as catalog
from test_user_ingestion import etl


BUCKET = "test-bucket"
FEATURE_KEY = catalog.FEATURES_USER_PREFIX + "features_11111111-1111-4111-8111-111111111111.csv"
AUDIO_KEY = catalog.MUSIC_FILES_PREFIX + "old song.wav"


def _bodies(s3):
    keys = [
        obj["Key"] for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET)
        for obj in page.get("Contents", [])
    ]
    return {key: s3.get_object(Bucket=BUCKET, Key=key)["Body"].read() for key in keys}


@pytest.fixture
def legacy_input(s3_mock):
    frame = pd.DataFrame([{
        **{column: 1.0 for column in catalog.FEATURE_COLUMNS},
        "filename": "old song.mp3", "length": 30 * 22050,
        "label": "user", "genre_user": "rock", "genre_pred_feat": "jazz",
        "genre_pred_CNN": "rock", "session_id": "original-session", "date_heure": "2026-07-18",
    }])
    s3_mock.put_object(Bucket=BUCKET, Key=FEATURE_KEY, Body=frame.to_csv(index=False))
    audio = io.BytesIO()
    sf.write(audio, np.zeros(30 * 22050, dtype=np.float32), 22050, format="WAV")
    s3_mock.put_object(Bucket=BUCKET, Key=AUDIO_KEY, Body=audio.getvalue())
    for suffix in ("harmo", "percu", "spectrog_affichage"):
        s3_mock.put_object(
            Bucket=BUCKET, Key=catalog.SPECTRO_USER_PREFIX + f"old song_{suffix}.png", Body=b"old image",
        )
    return frame


def test_planning_is_read_only_and_identity_is_stable(s3_mock, legacy_input):
    before = _bodies(s3_mock)
    planned, blocked = recovery.plan_recovery(s3_mock, BUCKET)
    assert not blocked
    assert len(planned) == 1
    assert recovery.plan_recovery(s3_mock, BUCKET)[0][0].track_id == planned[0].track_id
    assert _bodies(s3_mock) == before


@pytest.mark.parametrize("difference", ["label", "features"])
def test_conflicts_need_explicit_resolution(s3_mock, legacy_input, difference):
    other = legacy_input.copy()
    other.loc[0, "genre_user"] = "pop"
    if difference == "features":
        other.loc[0, catalog.FEATURE_COLUMNS[0]] = 10.0
    key = catalog.FEATURES_USER_PREFIX + "features_22222222-2222-4222-8222-222222222222.csv"
    s3_mock.put_object(Bucket=BUCKET, Key=key, Body=other.to_csv(index=False))
    planned, blocked = recovery.plan_recovery(s3_mock, BUCKET)
    assert not planned and len(blocked) == 1
    planned, blocked = recovery.plan_recovery(s3_mock, BUCKET, {AUDIO_KEY: "rock"})
    if difference == "features":
        assert not planned and len(blocked) == 1
    else:
        assert not blocked
        recovery.apply_recovery(s3_mock, BUCKET, planned[0])
        marker = json.loads(s3_mock.get_object(
            Bucket=BUCKET, Key=catalog.INGESTION_COMMIT_PREFIX + planned[0].track_id + ".json",
        )["Body"].read())
        assert marker["legacy_recovery"]["label_override"] == "rock"
        assert len(marker["legacy_recovery"]["sources"]) == 2


def test_recovery_is_idempotent_and_does_not_invent_an_original(s3_mock, legacy_input):
    before = _bodies(s3_mock)
    planned, _ = recovery.plan_recovery(s3_mock, BUCKET)
    recovery.apply_recovery(s3_mock, BUCKET, planned[0])
    after = _bodies(s3_mock)
    for key, body in before.items():
        assert after[key] == body
    marker = json.loads(after[catalog.INGESTION_COMMIT_PREFIX + planned[0].track_id + ".json"])
    assert "original" not in marker
    feature = pd.read_csv(io.BytesIO(after[marker["features"]]))
    assert feature.loc[0, "label"] == "rock"
    assert feature.loc[0, "session_id"] == "original-session"
    assert feature.loc[0, "source_type"] == "legacy_segment"
    recovery.apply_recovery(s3_mock, BUCKET, recovery.plan_recovery(s3_mock, BUCKET)[0][0])
    assert _bodies(s3_mock) == after


def test_missing_display_is_regenerated_without_predicting(s3_mock, legacy_input):
    s3_mock.delete_object(Bucket=BUCKET, Key=catalog.SPECTRO_USER_PREFIX + "old song_spectrog_affichage.png")
    planned, blocked = recovery.plan_recovery(s3_mock, BUCKET)
    assert not blocked and "disp" not in planned[0].assets
    recovery.apply_recovery(s3_mock, BUCKET, planned[0])
    display = s3_mock.get_object(
        Bucket=BUCKET, Key=catalog.SPECTRO_USER_PREFIX + planned[0].track_id + "_disp.png",
    )["Body"].read()
    assert display.startswith(b"\x89PNG\r\n\x1a\n")
    after = _bodies(s3_mock)
    recovery.apply_recovery(s3_mock, BUCKET, planned[0])
    assert _bodies(s3_mock) == after


@pytest.mark.parametrize("length", [29 * 22050, 30 * 22050 + 0.5])
def test_audio_feature_mismatch_is_rejected_before_writing(s3_mock, legacy_input, length):
    legacy_input["length"] = float(length)
    s3_mock.put_object(Bucket=BUCKET, Key=FEATURE_KEY, Body=legacy_input.to_csv(index=False))
    planned, blocked = recovery.plan_recovery(s3_mock, BUCKET)
    assert not blocked
    before = _bodies(s3_mock)
    with pytest.raises(ValueError, match="format des features"):
        recovery.apply_recovery(s3_mock, BUCKET, planned[0])
    assert _bodies(s3_mock) == before


def test_interrupted_recovery_has_no_marker_and_can_resume(s3_mock, legacy_input, monkeypatch):
    planned, _ = recovery.plan_recovery(s3_mock, BUCKET)
    put = s3_mock.put_object
    marker_key = catalog.INGESTION_COMMIT_PREFIX + planned[0].track_id + ".json"

    def interrupt(**kwargs):
        if kwargs["Key"].startswith(catalog.SPECTRO_CSV_PREFIX):
            raise RuntimeError("interruption")
        return put(**kwargs)

    monkeypatch.setattr(s3_mock, "put_object", interrupt)
    with pytest.raises(RuntimeError, match="interruption"):
        recovery.apply_recovery(s3_mock, BUCKET, planned[0])
    assert marker_key not in _bodies(s3_mock)
    monkeypatch.setattr(s3_mock, "put_object", put)
    recovery.apply_recovery(s3_mock, BUCKET, planned[0])
    assert marker_key in _bodies(s3_mock)


def test_changed_source_and_foreign_target_are_not_overwritten(s3_mock, legacy_input):
    planned, _ = recovery.plan_recovery(s3_mock, BUCKET)
    source = s3_mock.get_object(Bucket=BUCKET, Key=AUDIO_KEY)["Body"].read()
    s3_mock.put_object(Bucket=BUCKET, Key=AUDIO_KEY, Body=b"changed")
    with pytest.raises(ClientError):
        recovery.apply_recovery(s3_mock, BUCKET, planned[0])
    s3_mock.put_object(Bucket=BUCKET, Key=AUDIO_KEY, Body=source)
    planned, _ = recovery.plan_recovery(s3_mock, BUCKET)
    key = catalog.FEATURES_USER_PREFIX + f"features_track_{planned[0].track_id}.csv"
    s3_mock.put_object(Bucket=BUCKET, Key=key, Body=b"foreign data")
    with pytest.raises(ValueError, match="aucun ecrasement"):
        recovery.apply_recovery(s3_mock, BUCKET, planned[0])
    assert s3_mock.get_object(Bucket=BUCKET, Key=key)["Body"].read() == b"foreign data"


def test_recovered_segment_passes_etl_and_catalogue_but_not_full_audio_production(s3_mock, legacy_input, etl):
    planned, blocked = recovery.plan_recovery(s3_mock, BUCKET)
    assert not blocked
    recovery.apply_recovery(s3_mock, BUCKET, planned[0])
    etl._concat_features()
    etl._concat_spectro()
    etl._publish_catalog()
    tracks = catalog.collect_user_tracks(s3_mock, BUCKET)
    assert tracks["track_id"].tolist() == [planned[0].track_id]
    assert tracks["original_name"].tolist() == ["old song.mp3"]
    assert tracks["label"].tolist() == ["rock"]
    script = Path(__file__).resolve().parents[1] / "infrastructure" / "airflow" / "dags" / "musicai_production_etl.py"
    assert runpy.run_path(str(script))["_source_records"](s3_mock, BUCKET) == []
