from pathlib import Path
import runpy
import subprocess

import pytest


prepare_snapshot = runpy.run_path(
    str(Path(__file__).resolve().parent.parent / "scripts" / "prepare_hf_snapshot.py")
)["prepare_snapshot"]


def test_snapshot_keeps_app_config_but_excludes_secrets_runtime_and_untracked_files(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "--quiet", str(repo)], check=True)
    files = (
        "app.py", "Dockerfile", ".streamlit/config.toml",
        ".env", ".env copy", ".streamlit/secrets.toml", "nested/.env.production",
        "nested/mlflow.db", "nested/airflow.cfg", "debug.ipynb",
        "__pycache__/app.pyc", "mlruns/run/metadata.json",
    )
    for filename in files:
        path = repo / "app" / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("test data", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "--", "app"], check=True)
    (repo / "app" / "untracked.txt").write_text("local only", encoding="utf-8")
    destination = tmp_path / "snapshot"

    prepare_snapshot(repo, repo / "app", destination)

    assert {
        path.relative_to(destination).as_posix()
        for path in destination.rglob("*") if path.is_file()
    } == {"app.py", "Dockerfile", ".streamlit/config.toml"}


def test_snapshot_refuses_to_overwrite_an_existing_directory(tmp_path):
    source = tmp_path / "app"
    source.mkdir()
    destination = tmp_path / "existing"
    destination.mkdir()
    marker = destination / "keep.txt"
    marker.write_text("keep", encoding="utf-8")

    with pytest.raises(FileExistsError):
        prepare_snapshot(tmp_path, source, destination)

    assert marker.read_text(encoding="utf-8") == "keep"


def test_snapshot_refuses_sources_outside_the_repository(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()

    with pytest.raises(ValueError):
        prepare_snapshot(repo, outside, tmp_path / "snapshot")
