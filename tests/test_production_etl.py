import importlib
import io
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf


ROOT = Path(__file__).resolve().parent.parent
FIRST = "11111111-1111-4111-8111-111111111111"
SECOND = "22222222-2222-4222-8222-222222222222"


@pytest.fixture
def prod_etl(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "infrastructure" / "airflow" / "dags"))
    return importlib.import_module("musicai_production_etl")


def _put_track(s3, bucket, track_id, audio):
    original = f"MUSIC_USER/originals/{track_id}.wav"
    features = f"MUSIC_USER/features/features_track_{track_id}.csv"
    marker = f"MUSIC_USER/committed/{track_id}.json"
    s3.put_object(Bucket=bucket, Key=original, Body=audio)
    frame = pd.DataFrame([{"track_id": track_id, "session_id": "session-1", "label": "rock"}])
    s3.put_object(Bucket=bucket, Key=features, Body=frame.to_csv(index=False))
    s3.put_object(Bucket=bucket, Key=marker, Body=json.dumps({
        "track_id": track_id, "original": original, "features": features,
        "spectro": f"MUSIC_USER/spectro/spectro_track_{track_id}.csv",
    }))


def _json(s3, bucket, key):
    return json.loads(s3.get_object(Bucket=bucket, Key=key)["Body"].read())


def test_etl_quarantines_matches_and_publishes_paired_catalogs(prod_etl, s3_mock, monkeypatch):
    bucket = "test-bucket"
    sr = 22050
    wave = 0.1 * np.sin(2 * np.pi * 440 * np.arange(47 * sr) / sr)
    buffer = io.BytesIO()
    sf.write(buffer, wave, sr, format="WAV")
    for track_id in (FIRST, SECOND):
        _put_track(s3_mock, bucket, track_id, buffer.getvalue())
    s3_mock.put_object(Bucket=bucket, Key=f"{prod_etl.GTZAN_PREFIX}rock/reference.wav", Body=b"reference")
    monkeypatch.setattr(
        prod_etl, "_matches",
        lambda s3, bucket, record, refs, directory, query, memo=None: (
            [{"key": "reference", "kind": "gtzan", "estimated_seconds": 15.0}]
            if record["track_id"] == SECOND else []
        ),
    )
    prod_etl.run(s3_mock, bucket, "run-1")
    first = _json(s3_mock, bucket, f"{prod_etl.STATE_PREFIX}{FIRST}.json")
    pending = _json(s3_mock, bucket, f"{prod_etl.STATE_PREFIX}{SECOND}.json")
    assert first["status"] == "clear"
    assert pending["status"] == "pending"
    manifest = _json(s3_mock, bucket, prod_etl.LATEST_KEY)
    features = pd.read_csv(io.BytesIO(s3_mock.get_object(Bucket=bucket, Key=manifest["features"])["Body"].read()))
    images = pd.read_csv(io.BytesIO(s3_mock.get_object(Bucket=bucket, Key=manifest["images"])["Body"].read()))
    assert features["track_id"].tolist() == [FIRST]
    assert images["track_id"].tolist() == [FIRST]
    assert s3_mock.get_object(Bucket=bucket, Key=images.iloc[0]["harmo_key"])["ContentLength"] > 0

    prod_etl.run(s3_mock, bucket, "run-2")
    assert _json(s3_mock, bucket, prod_etl.LATEST_KEY)["snapshot_id"] == manifest["snapshot_id"]
    prod_etl._write_json(s3_mock, bucket, f"{prod_etl.DECISION_PREFIX}{SECOND}.json", {
        "review_id": pending["review_id"], "decision": "distinct",
    })
    prod_etl.run(s3_mock, bucket, "run-3")
    latest = _json(s3_mock, bucket, prod_etl.LATEST_KEY)
    assert latest["snapshot_id"] != manifest["snapshot_id"]
    merged = pd.read_csv(io.BytesIO(s3_mock.get_object(Bucket=bucket, Key=latest["features"])["Body"].read()))
    assert set(merged["track_id"]) == {FIRST, SECOND}
    assert merged.set_index("track_id").loc[SECOND, "dedup_status"] == "reviewed_distinct"


def test_modified_original_fails_closed(prod_etl, s3_mock):
    bucket = "test-bucket"
    _put_track(s3_mock, bucket, FIRST, b"old")
    prod_etl._write_json(s3_mock, bucket, f"{prod_etl.STATE_PREFIX}{FIRST}.json", {
        "track_id": FIRST, "status": "clear", "original_etag": '"old-etag"',
    })
    with pytest.raises(ValueError, match="Original modifié"):
        prod_etl.run(s3_mock, bucket, "run-1")


def test_missing_gtzan_fails_without_publishing(prod_etl, s3_mock):
    _put_track(s3_mock, "test-bucket", FIRST, b"audio")
    with pytest.raises(ValueError, match="Aucun audio GTZAN"):
        prod_etl.run(s3_mock, "test-bucket", "run-1")
    assert prod_etl._read_json(s3_mock, "test-bucket", prod_etl.LATEST_KEY) is None


def test_excludes_only_known_gtzan_version_and_reincludes_replacement(prod_etl, s3_mock, monkeypatch, caplog):
    bucket = "test-bucket"
    key = f"{prod_etl.GTZAN_PREFIX}jazz/jazz.00054.wav"
    other = f"{prod_etl.GTZAN_PREFIX}jazz/other.wav"
    s3_mock.put_object(Bucket=bucket, Key=key, Body=b"broken")
    etag = s3_mock.head_object(Bucket=bucket, Key=key)["ETag"]
    monkeypatch.setattr(prod_etl, "GTZAN_EXCLUDED_ETAGS", {key: etag})
    with pytest.raises(ValueError, match="Aucun audio GTZAN"):
        prod_etl._references(s3_mock, bucket, [])
    assert key in caplog.text
    assert "doublons non détectés" in caplog.text

    s3_mock.put_object(Bucket=bucket, Key=other, Body=b"other")
    assert [ref["key"] for ref in prod_etl._references(s3_mock, bucket, [])] == [other]
    s3_mock.put_object(Bucket=bucket, Key=key, Body=b"replacement")
    assert {ref["key"] for ref in prod_etl._references(s3_mock, bucket, [])} == {key, other}


def test_real_fingerprint_quarantines_common_passage(prod_etl, s3_mock):
    if not shutil.which(os.getenv("FPCALC_PATH", "fpcalc")):
        pytest.skip("fpcalc non installé")
    data = ROOT / "tests" / "test_data"
    audio, rate = sf.read(data / "rock00016.wav")
    other, _ = sf.read(data / "disco00012.wav")
    combined = np.concatenate((other, audio[4 * rate:19 * rate] * 0.5, other))
    buffer = io.BytesIO()
    sf.write(buffer, combined, rate, format="WAV")
    _put_track(s3_mock, "test-bucket", FIRST, buffer.getvalue())
    s3_mock.put_object(
        Bucket="test-bucket", Key=f"{prod_etl.GTZAN_PREFIX}rock/reference.mp3",
        Body=(data / "rock00016.mp3").read_bytes(),
    )
    prod_etl.run(s3_mock, "test-bucket", "run-1")
    state = _json(s3_mock, "test-bucket", f"{prod_etl.STATE_PREFIX}{FIRST}.json")
    assert state["status"] == "pending"
    assert state["matches"][0]["kind"] == "gtzan"
    assert state["matches"][0]["estimated_seconds"] >= 14.5
    assert prod_etl._read_json(s3_mock, "test-bucket", prod_etl.LATEST_KEY) is None


def test_blues_duplicate_is_quarantined(prod_etl, s3_mock):
    if not shutil.which(os.getenv("FPCALC_PATH", "fpcalc")):
        pytest.skip("fpcalc non installé")
    bucket = "test-bucket"
    data = ROOT / "tests" / "test_data"
    reference_key = f"{prod_etl.GTZAN_PREFIX}blues/blues.00001.wav"
    s3_mock.put_object(Bucket=bucket, Key=reference_key, Body=(data / "blues00001.wav").read_bytes())
    _put_track(s3_mock, bucket, FIRST, (data / "blues.00001_test_doublon.wav").read_bytes())

    prod_etl.run(s3_mock, bucket, "run-1")

    state = _json(s3_mock, bucket, f"{prod_etl.STATE_PREFIX}{FIRST}.json")
    assert state["status"] == "pending"
    assert any(
        match["key"] == reference_key
        and match["kind"] == "gtzan"
        and match["estimated_seconds"] >= 14.5
        for match in state["matches"]
    )
    assert prod_etl._read_json(s3_mock, bucket, prod_etl.LATEST_KEY) is None


def test_stale_review_fails_closed(prod_etl, s3_mock, monkeypatch):
    bucket = "test-bucket"
    _put_track(s3_mock, bucket, FIRST, b"audio")
    s3_mock.put_object(Bucket=bucket, Key=f"{prod_etl.GTZAN_PREFIX}rock/reference.wav", Body=b"reference")
    monkeypatch.setattr(prod_etl, "_matches", lambda *args: [{"key": "reference", "kind": "gtzan"}])
    prod_etl.run(s3_mock, bucket, "run-1")
    prod_etl._write_json(s3_mock, bucket, f"{prod_etl.DECISION_PREFIX}{FIRST}.json", {
        "review_id": "obsolete", "decision": "distinct",
    })
    with pytest.raises(ValueError, match="Décision obsolète"):
        prod_etl.run(s3_mock, bucket, "run-2")
    assert _json(s3_mock, bucket, f"{prod_etl.STATE_PREFIX}{FIRST}.json")["status"] == "pending"


def test_review_command_records_decision_for_current_review(prod_etl, s3_mock, monkeypatch, capsys):
    review = importlib.import_module("musicai_review_duplicates")
    prod_etl._write_json(s3_mock, "test-bucket", f"{prod_etl.STATE_PREFIX}{FIRST}.json", {
        "track_id": FIRST, "status": "pending", "review_id": "review-1", "matches": [{"key": "other"}],
    })
    monkeypatch.setattr(sys, "argv", ["review", "--bucket", "test-bucket", "list"])
    review.main()
    assert json.loads(capsys.readouterr().out)["review_id"] == "review-1"
    monkeypatch.setattr(sys, "argv", [
        "review", "--bucket", "test-bucket", "decide", "--track-id", FIRST,
        "--decision", "duplicate", "--reviewer", "Alice", "--reason", "same recording",
    ])
    review.main()
    decision = _json(s3_mock, "test-bucket", f"{prod_etl.DECISION_PREFIX}{FIRST}.json")
    assert decision["review_id"] == "review-1"
    assert decision["decision"] == "duplicate"
    assert decision["reviewer"] == "Alice"


def test_failed_catalog_write_keeps_previous_manifest(prod_etl, s3_mock, monkeypatch):
    bucket = "test-bucket"
    old = {"snapshot_id": "old", "state_hash": "old", "features": "old.csv", "images": "old-images.csv"}
    prod_etl._write_json(s3_mock, bucket, prod_etl.LATEST_KEY, old)
    prod_etl._write_json(s3_mock, bucket, f"{prod_etl.STATE_PREFIX}{FIRST}.json", {
        "track_id": FIRST, "status": "clear", "session_id": "session", "label": "rock",
        "etl_run_id": "run-1", "feature_key": "row.csv",
        "image_keys": {"harmo": "h.png", "percu": "p.png"},
    })
    s3_mock.put_object(Bucket=bucket, Key="row.csv", Body="track_id,label\nid,rock\n")
    original_put = s3_mock.put_object

    def failing_put(**kwargs):
        if kwargs["Key"].startswith("MUSIC_PROD/images/catalogs/"):
            raise RuntimeError("simulated S3 failure")
        return original_put(**kwargs)

    monkeypatch.setattr(s3_mock, "put_object", failing_put)
    with pytest.raises(RuntimeError, match="simulated S3 failure"):
        prod_etl._publish_catalogs(s3_mock, bucket)
    assert _json(s3_mock, bucket, prod_etl.LATEST_KEY) == old
    monkeypatch.setattr(s3_mock, "put_object", original_put)
    prod_etl._publish_catalogs(s3_mock, bucket)
    assert _json(s3_mock, bucket, prod_etl.LATEST_KEY)["snapshot_id"] != "old"


def test_fingerprint_cache_is_invalidated_by_tool_version(prod_etl, s3_mock, monkeypatch, tmp_path):
    fingerprint = importlib.import_module("musicai_fingerprint")
    calls = []
    monkeypatch.setattr(
        fingerprint, "fingerprint_file",
        lambda path, *, diagnostics: calls.append(path) or np.array([1], dtype=np.uint32),
    )
    monkeypatch.setattr(fingerprint, "fingerprint_version", lambda executable: "v1")
    ref = {"key": "track.wav", "etag": "etag"}
    for _ in range(2):
        prod_etl._cached_fingerprint(s3_mock, "test-bucket", ref, tmp_path, tmp_path / "track.wav")
    assert len(calls) == 1
    monkeypatch.setattr(fingerprint, "fingerprint_version", lambda executable: "v2")
    prod_etl._cached_fingerprint(s3_mock, "test-bucket", ref, tmp_path, tmp_path / "track.wav")
    assert len(calls) == 2


def test_fingerprint_memo_reads_cache_once_per_run(prod_etl, s3_mock, monkeypatch, tmp_path):
    fingerprint = importlib.import_module("musicai_fingerprint")
    monkeypatch.setattr(fingerprint, "fingerprint_version", lambda executable: "v1")
    monkeypatch.setattr(
        fingerprint, "fingerprint_file",
        lambda path, *, diagnostics: np.array([7], dtype=np.uint32),
    )
    ref = {"key": "track.wav", "etag": "etag"}
    prod_etl._cached_fingerprint(s3_mock, "test-bucket", ref, tmp_path, tmp_path / "track.wav")
    reads = []
    original_get = s3_mock.get_object
    monkeypatch.setattr(s3_mock, "get_object", lambda **kwargs: reads.append(kwargs["Key"]) or original_get(**kwargs))
    memo = {}
    for _ in range(3):
        result = prod_etl._cached_fingerprint(
            s3_mock, "test-bucket", ref, tmp_path, tmp_path / "track.wav", memo,
        )
    assert list(result) == [7]
    assert len(reads) == 1


def test_fingerprint_failure_logs_s3_key_and_preserves_error(prod_etl, s3_mock, monkeypatch, tmp_path, caplog):
    fingerprint = importlib.import_module("musicai_fingerprint")
    monkeypatch.setattr(fingerprint, "fingerprint_version", lambda executable: "v1")

    def fail(path, *, diagnostics):
        raise RuntimeError("invalid audio")

    monkeypatch.setattr(fingerprint, "fingerprint_file", fail)
    ref = {"key": "gtzan/jazz.00054.wav", "etag": "etag"}
    with pytest.raises(RuntimeError, match="invalid audio"):
        prod_etl._cached_fingerprint(s3_mock, "test-bucket", ref, tmp_path, tmp_path / "source.wav")
    assert ref["key"] in caplog.text
    assert list(prod_etl._objects(s3_mock, "test-bucket", prod_etl.FINGERPRINT_PREFIX)) == []


def test_cached_fingerprint_preserves_decode_warning(prod_etl, s3_mock, monkeypatch, tmp_path, caplog):
    fingerprint = importlib.import_module("musicai_fingerprint")
    monkeypatch.setattr(fingerprint, "fingerprint_version", lambda executable: "v1")

    def decode(path, *, diagnostics):
        diagnostics.append("mp3_header_missing")
        return np.array([1], dtype=np.uint32)

    monkeypatch.setattr(fingerprint, "fingerprint_file", decode)
    ref = {"key": "track.mp3", "etag": "etag"}
    prod_etl._cached_fingerprint(s3_mock, "test-bucket", ref, tmp_path, tmp_path / "track.mp3")
    caplog.clear()
    prod_etl._cached_fingerprint(s3_mock, "test-bucket", ref, tmp_path, tmp_path / "track.mp3")
    assert "track.mp3" in caplog.text
    assert "mp3_header_missing" in caplog.text
    assert "doublons non détectés" in caplog.text


def test_retraining_report_counts_new_and_candidate_tracks(prod_etl, s3_mock):
    report_module = importlib.import_module("musicai_retraining_report")
    bucket = "test-bucket"
    catalog_key = f"{prod_etl.PRODUCTION_PREFIX}images/catalogs/snap.csv"
    catalog = pd.DataFrame({"track_id": [FIRST, SECOND, "third"], "label": ["rock", "rock", "jazz"]})
    s3_mock.put_object(Bucket=bucket, Key=catalog_key, Body=catalog.to_csv(index=False))
    prod_etl._write_json(s3_mock, bucket, prod_etl.LATEST_KEY, {"images": catalog_key})
    prod_etl._write_json(s3_mock, bucket, f"{prod_etl.STATE_PREFIX}x.json", {"status": "pending"})

    empty = report_module.build_report(s3_mock, bucket)
    assert not empty["manifest_found"] and empty["candidates_for_next_retraining"] == 3

    rows = [
        {"source": "gtzan", "filename": "a.wav", "label": "rock", "split": "train", "split_origin": "inherited"},
        {"source": "production", "track_id": FIRST, "label": "rock", "split": "test", "split_origin": "new"},
        {"source": "production", "track_id": SECOND, "label": "rock", "split": "excluded"},
    ]
    prod_etl._write_json(s3_mock, bucket, report_module.PARTITIONS_KEY, {"rows": rows})
    report = report_module.build_report(s3_mock, bucket)
    assert report["production_rows"] == 1 and report["production_new_in_last_manifest"] == 1
    assert report["production_by_split"]["test"] == 1
    assert report["candidates_for_next_retraining"] == 2
    assert report["candidates_by_genre"] == {"jazz": 1, "rock": 1}
    assert report["reviews"]["pending"] == 1
    assert "Candidats" in report_module.format_report(report)