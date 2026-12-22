import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from sklearn.model_selection import train_test_split

from training.shared_dataset import _load_shared_manifest, prepare_manifest, validate_manifest
from training.svm import train_model_features as trainer


ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def datasets():
    rng = np.random.default_rng(42)
    reference = pd.DataFrame({
        "filename": [f"{i}.wav" for i in range(40)], "length": [100] * 40,
        "feature_a": rng.normal(size=40), "feature_b": rng.normal(size=40),
        "label": ["rock"] * 20 + ["jazz"] * 20,
    })
    production = pd.DataFrame({
        "track_id": [f"id-{i}" for i in range(20)], "session_id": ["session-1"] * 20,
        "dedup_status": ["clear"] * 19 + ["reviewed_distinct"],
        "feature_a": rng.normal(size=20), "feature_b": rng.normal(size=20),
        "label": ["rock"] * 10 + ["jazz"] * 10,
    })
    return reference, production


@pytest.fixture
def prepared(datasets, tmp_path):
    reference, production = datasets
    Image.new("L", (256, 128), 120).save(tmp_path / "image.png")
    gtzan_images = reference[["filename", "label"]].assign(harmo_path="image.png", percu_path="image.png")
    production_images = production[["track_id", "session_id", "label", "dedup_status"]].assign(
        harmo_key="image.png", percu_key="image.png",
    )
    manifest = prepare_manifest(reference, production, gtzan_images, production_images,
                                gtzan_base=str(tmp_path), production_base=str(tmp_path))
    return manifest, gtzan_images, production_images


def test_shared_partitions_and_svm_training(datasets, prepared):
    reference, production = datasets
    manifest, _, _ = prepared
    labels = pd.concat([reference["label"], production["label"]], ignore_index=True)
    train_val, test = train_test_split(np.arange(60), test_size=0.2, random_state=42, stratify=labels)
    train, validation = train_test_split(train_val, test_size=0.2, random_state=42, stratify=labels.loc[train_val])
    for split, expected in (("train", train), ("validation", validation), ("test", test)):
        assert {row["combined_row"] for row in manifest["rows"] if row["split"] == split} == set(expected)
    model, encoder, X_train, _, metrics = trainer.train(reference, production, manifest, random_state=42)
    assert set(X_train.index) == set(train)
    assert list(X_train.columns) == ["feature_a", "feature_b"]
    assert set(encoder.classes_) == {"rock", "jazz"}
    assert len(model.predict(X_train.head())) == 5
    assert metrics["test_rows_gtzan"] + metrics["test_rows_production"] == len(test)
    assert "validation_accuracy_score" in metrics


def test_missing_or_invalid_images_are_excluded_from_both(datasets, prepared, tmp_path):
    reference, production = datasets
    _, gt_images, prod_images = prepared
    gt_images = gt_images.iloc[1:].copy()
    prod_images.loc[0, "harmo_key"] = "missing.png"
    (tmp_path / "invalid.png").write_bytes(b"not an image")
    prod_images.loc[1, "percu_key"] = "invalid.png"
    manifest = prepare_manifest(reference, production, gt_images, prod_images,
                                gtzan_base=str(tmp_path), production_base=str(tmp_path))
    excluded = [row for row in manifest["rows"] if row["split"] == "excluded"]
    assert {row["combined_row"] for row in excluded} == {0, 40, 41}
    assert all(row["exclusion_reason"] for row in excluded)
    _, _, X_train, _, _ = trainer.train(reference, production, manifest, random_state=42)
    assert not set(X_train.index).intersection({0, 40, 41})
    validate_manifest(manifest, reference, production)


def test_rejects_revisions_and_inconsistent_metadata(datasets, prepared, tmp_path):
    reference, production = datasets
    manifest, gt_images, prod_images = prepared
    changed = production.copy()
    changed.loc[0, "feature_a"] += 1
    with pytest.raises(ValueError, match="modifiées"):
        validate_manifest(manifest, reference, changed)
    bad_images = prod_images.copy()
    bad_images.loc[0, "label"] = "jazz"
    with pytest.raises(ValueError, match="incohérentes"):
        prepare_manifest(reference, production, gt_images, bad_images,
                         gtzan_base=str(tmp_path), production_base=str(tmp_path))
    Image.new("L", (256, 128), 121).save(tmp_path / "image.png")
    with pytest.raises(ValueError, match="Image modifiée"):
        validate_manifest(manifest, reference, production)


def test_image_permission_error_is_not_treated_as_missing(datasets, prepared, tmp_path, monkeypatch):
    from training import shared_dataset

    reference, production = datasets
    _, gt_images, prod_images = prepared

    def denied(_):
        raise PermissionError("access denied")

    monkeypatch.setattr(shared_dataset, "_read_bytes", denied)
    with pytest.raises(PermissionError, match="access denied"):
        prepare_manifest(reference, production, gt_images, prod_images,
                         gtzan_base=str(tmp_path), production_base=str(tmp_path))


def test_production_image_snapshot_is_checked_on_s3(datasets, prepared, tmp_path, s3_mock):
    reference, production = datasets
    _, gt_images, prod_images = prepared
    s3_mock.put_object(Bucket="test-bucket", Key="image.png", Body=(tmp_path / "image.png").read_bytes())
    manifest = prepare_manifest(reference, production, gt_images, prod_images,
                                gtzan_base=str(tmp_path), production_base="s3://test-bucket")
    assert manifest["rows"][40]["images"]["harmo"]["location"] == "s3://test-bucket/image.png"
    validate_manifest(manifest, reference, production)
    Image.new("L", (256, 128), 121).save(tmp_path / "changed.png")
    s3_mock.put_object(Bucket="test-bucket", Key="image.png", Body=(tmp_path / "changed.png").read_bytes())
    with pytest.raises(ValueError, match="Image modifiée"):
        validate_manifest(manifest, reference, production)


def test_retraining_keeps_previous_partitions(datasets, prepared, tmp_path):
    from training.shared_dataset import check_no_leakage

    reference, production = datasets
    manifest, gt_images, prod_images = prepared
    extra = pd.DataFrame({
        "track_id": [f"new-{i}" for i in range(10)], "session_id": ["session-2"] * 10,
        "dedup_status": ["clear"] * 10, "feature_a": np.arange(10.0), "feature_b": np.arange(10.0),
        "label": ["rock"] * 5 + ["jazz"] * 5,
    })
    production2 = pd.concat([production, extra], ignore_index=True)
    prod_images2 = pd.concat([prod_images, extra[["track_id", "session_id", "label", "dedup_status"]].assign(
        harmo_key="image.png", percu_key="image.png")], ignore_index=True)
    second = prepare_manifest(reference, production2, gt_images, prod_images2, gtzan_base=str(tmp_path),
                              production_base=str(tmp_path), previous_manifest=manifest)
    for old, new in zip(manifest["rows"], second["rows"]):
        assert new["split"] == old["split"] and new["split_origin"] == "inherited"
    assert {row["split_origin"] for row in second["rows"][60:]} == {"new"}
    check_no_leakage(second, manifest)


def test_legacy_split_uses_union_of_initial_tests():
    from training.legacy_split import legacy_manifest

    reference = pd.DataFrame({
        "filename": [f"{g}.{i:05d}.wav" for g in ("rock", "jazz") for i in range(50)],
        "label": ["rock"] * 50 + ["jazz"] * 50,
    })
    rows = legacy_manifest(reference)["rows"]
    splits = {split: {row["filename"] for row in rows if row["split"] == split}
              for split in ("train", "validation", "test")}
    assert sum(map(len, splits.values())) == 100
    assert len(splits["test"]) >= 20
    assert not splits["test"] & splits["train"] and not splits["validation"] & splits["test"]


def test_validation_compares_on_unseen_test_rows_then_promotes(datasets, prepared, tmp_path, monkeypatch):
    import mlflow
    from training import promote_validated, validate_challenger

    reference, production = datasets
    _, gt_images, prod_images = prepared
    ref_path, prod_path, shared_path = (tmp_path / name for name in ("gtzan.csv", "production.csv", "shared.json"))
    reference.to_csv(ref_path, index=False)
    production.to_csv(prod_path, index=False)
    manifest = prepare_manifest(pd.read_csv(ref_path), pd.read_csv(prod_path), gt_images, prod_images,
                                gtzan_base=str(tmp_path), production_base=str(tmp_path))
    shared_path.write_text(json.dumps(manifest), encoding="utf-8")
    uri = f"sqlite:///{(tmp_path / 'validation.db').as_posix()}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setattr(sys, "argv", ["train", "--gtzan", str(ref_path), "--production", str(prod_path),
                                     "--shared-manifest", str(shared_path)])
    trainer.main()
    client = mlflow.MlflowClient(uri)
    client.set_registered_model_alias(trainer.MODEL_NAME, "production_classifier", "1")
    trainer.main()

    report = validate_challenger.validate(client, "svm", output_dir=tmp_path / "out", min_rows=1)
    assert report["status"] == "passed"
    assert report["production"]["seen_rows_origin"] == "manifest"
    test_rows = sum(row["split"] == "test" for row in manifest["rows"])
    assert report["evaluation"]["rows"] == test_rows
    assert (tmp_path / "out" / "validation_report_svm.md").exists()
    assert client.get_model_version(trainer.MODEL_NAME, "2").tags["validation_status"] == "passed"

    result = promote_validated.promote(client, report)
    assert result["promoted"] == f"{trainer.MODEL_NAME}/2"
    aliases = client.get_registered_model(trainer.MODEL_NAME).aliases
    assert str(aliases["production_classifier"]) == "2" and str(aliases["previous_production"]) == "1"
    with pytest.raises(ValueError, match="déjà le modèle de production|changé"):
        promote_validated.promote(client, report)


def test_validation_blocks_genre_regression_and_failed_reports():
    from training.validate_challenger import decide

    base = {"accuracy": 0.8, "f1_weighted": 0.8, "recall_by_genre": {"rock": 0.9, "jazz": 0.7}}
    better_but_worse_on_jazz = {"accuracy": 0.85, "f1_weighted": 0.85, "recall_by_genre": {"rock": 1.0, "jazz": 0.5}}
    checks = decide(better_but_worse_on_jazz, base, rows=200, min_rows=100, max_genre_drop=0.1, min_accuracy=0.5)
    assert {check["name"] for check in checks if not check["passed"]} == {"recall_by_genre"}
    checks = decide(better_but_worse_on_jazz, base, rows=50, min_rows=100, max_genre_drop=0.3, min_accuracy=0.5)
    assert {check["name"] for check in checks if not check["passed"]} == {"eval_rows"}


def test_prepare_cli_writes_manifest(datasets, prepared, tmp_path):
    reference, production = datasets
    _, gt_images, prod_images = prepared
    for name, frame in (("gtzan", reference), ("production", production),
                        ("gt-images", gt_images), ("prod-images", prod_images)):
        frame.to_csv(tmp_path / f"{name}.csv", index=False)
    result = subprocess.run(
        [sys.executable, "-m", "training.prepare_shared_dataset", "--gtzan", str(tmp_path / "gtzan.csv"),
         "--production", str(tmp_path / "production.csv"), "--gtzan-images", str(tmp_path / "gt-images.csv"),
         "--production-images", str(tmp_path / "prod-images.csv"), "--gtzan-image-base", str(tmp_path),
         "--production-image-base", str(tmp_path), "--output", str(tmp_path / "shared.json")],
        env={**os.environ, "PYTHONPATH": str(ROOT)}, cwd=tmp_path, capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    manifest = json.loads((tmp_path / "shared.json").read_text(encoding="utf-8"))
    validate_manifest(manifest, pd.read_csv(tmp_path / "gtzan.csv"), pd.read_csv(tmp_path / "production.csv"))
    assert {row["split"] for row in manifest["rows"]} == {"train", "validation", "test"}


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


def test_cli_registers_challenger_without_promoting(datasets, prepared, tmp_path):
    from mlflow import MlflowClient

    reference, production = datasets
    _, gt_images, prod_images = prepared
    reference_path, production_path, manifest_path = (tmp_path / name for name in ("gtzan.csv", "production.csv", "shared.json"))
    reference.to_csv(reference_path, index=False)
    production.to_csv(production_path, index=False)
    reference = pd.read_csv(reference_path)
    production = pd.read_csv(production_path)
    manifest = prepare_manifest(reference, production, gt_images, prod_images,
                                gtzan_base=str(tmp_path), production_base=str(tmp_path))
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    result = subprocess.run(
        [sys.executable, "-m", "training.svm.train_model_features", "--gtzan", str(reference_path),
         "--production", str(production_path), "--shared-manifest", str(manifest_path)],
        env={**os.environ, "MLFLOW_TRACKING_URI": uri, "PYTHONPATH": str(ROOT)},
        cwd=tmp_path, capture_output=True, text=True, timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    client = MlflowClient(uri)
    challenger = client.get_model_version_by_alias(trainer.MODEL_NAME, "challenger")
    recorded = json.loads(Path(client.download_artifacts(challenger.run_id, "training_data_manifest.json")).read_text(encoding="utf-8"))
    assert recorded["run_id"] == challenger.run_id
    assert recorded["rows"] == manifest["rows"]
    assert "production_classifier" not in client.get_registered_model(trainer.MODEL_NAME).aliases


def test_cnn_uses_identical_manifest_and_records_run(datasets, prepared, tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    import mlflow
    from training.cnn import train_cnn

    reference, production = datasets
    _, gt_images, prod_images = prepared
    ref_path, prod_path, shared_path = (tmp_path / name for name in ("gtzan.csv", "production.csv", "shared.json"))
    reference.to_csv(ref_path, index=False)
    production.to_csv(prod_path, index=False)
    manifest = prepare_manifest(pd.read_csv(ref_path), pd.read_csv(prod_path), gt_images, prod_images,
                                gtzan_base=str(tmp_path), production_base=str(tmp_path))
    shared_path.write_text(json.dumps(manifest), encoding="utf-8")
    uri = f"sqlite:///{(tmp_path / 'cnn.db').as_posix()}"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setattr(train_cnn, "CNN", lambda n: torch.nn.Sequential(
        torch.nn.AdaptiveAvgPool2d((1, 1)), torch.nn.Flatten(), torch.nn.Linear(2, n),
    ))
    monkeypatch.setattr(sys, "argv", ["train_cnn", "--gtzan", str(ref_path), "--production", str(prod_path),
                                     "--shared-manifest", str(shared_path), "--epochs", "1", "--batch-size", "32"])
    train_cnn.main()
    client = mlflow.MlflowClient(uri)
    challenger = client.get_model_version_by_alias(train_cnn.MODEL_NAME, "challenger")
    recorded = json.loads(Path(client.download_artifacts(challenger.run_id, "training_data_manifest.json")).read_text(encoding="utf-8"))
    assert recorded["run_id"] == challenger.run_id
    assert recorded["rows"] == manifest["rows"]
    assert {"test_accuracy", "validation_accuracy"} <= set(client.get_run(challenger.run_id).data.metrics)
    assert "production_cnn" not in client.get_registered_model(train_cnn.MODEL_NAME).aliases
    loaded = mlflow.pytorch.load_model(f"models:/{train_cnn.MODEL_NAME}/{challenger.version}", map_location="cpu")
    loaded.eval()
    with torch.no_grad():
        assert loaded(torch.zeros(1, 2, 128, 256)).shape == (1, 2)


def test_cnn_architecture_accepts_api_input():
    torch = pytest.importorskip("torch")
    from training.cnn.train_cnn import CNN

    model = CNN(10).eval()
    with torch.no_grad():
        assert model(torch.zeros(1, 2, 128, 256)).shape == (1, 10)


def test_loads_published_production_catalog_from_manifest(datasets, s3_mock):
    _, production = datasets
    key = "MUSIC_PROD/features/catalogs/snapshot.csv"
    s3_mock.put_object(Bucket="test-bucket", Key=key, Body=production.to_csv(index=False))
    s3_mock.put_object(Bucket="test-bucket", Key="MUSIC_PROD/latest.json", Body=json.dumps({"features": key}))
    result, manifest = trainer._production_from_manifest("s3://test-bucket/MUSIC_PROD/latest.json")
    pd.testing.assert_frame_equal(result, production)
    assert manifest["features"] == key


def test_shared_manifest_is_loaded_the_same_way_for_svm_and_cnn_from_s3(s3_mock, tmp_path):
    manifest = {"schema_version": 2, "rows": []}
    key = "MUSIC_PROD/partitions/latest.json"
    s3_mock.put_object(Bucket="test-bucket", Key=key, Body=json.dumps(manifest))
    assert _load_shared_manifest(f"s3://test-bucket/{key}") == manifest
    local = tmp_path / "partitions.json"
    local.write_text(json.dumps(manifest), encoding="utf-8")
    assert _load_shared_manifest(str(local)) == manifest


def test_manifest_rejects_unexpected_catalog_key(s3_mock):
    s3_mock.put_object(Bucket="test-bucket", Key="MUSIC_PROD/latest.json",
                       Body=json.dumps({"features": "MUSIC_USER/features/unsafe.csv"}))
    with pytest.raises(ValueError, match="Clé de catalogue"):
        trainer._production_from_manifest("s3://test-bucket/MUSIC_PROD/latest.json")
