from pathlib import Path
import json
import runpy
import subprocess

import pytest


snapshot_helpers = runpy.run_path(
    str(Path(__file__).resolve().parent.parent / "scripts" / "prepare_hf_snapshot.py")
)
prepare_snapshot = snapshot_helpers["prepare_snapshot"]
stamp_version = snapshot_helpers["stamp_version"]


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


@pytest.fixture
def version_repo(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    source = repo / "app"
    source.mkdir(parents=True)
    subprocess.run(["git", "init", "--quiet", str(repo)], check=True)
    (source / "app.py").write_text("print('app')\n", encoding="utf-8")
    (source / "version.json").write_text(json.dumps({
        "version": "2.3.4", "description": "MusicAI test",
        "project_url": "https://github.com/SCJA-JEDHA",
        "commit": None, "commit_date": None,
    }), encoding="utf-8")
    monkeypatch.setenv("GIT_AUTHOR_DATE", "2001-01-01T10:00:00+00:00")
    monkeypatch.setenv("GIT_COMMITTER_DATE", "2024-12-10T13:14:15+02:00")
    subprocess.run(["git", "-C", str(repo), "add", "app"], check=True)
    subprocess.run([
        "git", "-C", str(repo), "-c", "user.name=Tests",
        "-c", "user.email=tests@example.invalid", "-c", "commit.gpgsign=false",
        "commit", "--quiet", "-m", "Source revision",
    ], check=True)
    return repo, source


def test_snapshot_version_uses_source_commit_date_without_changing_source(version_repo, tmp_path):
    repo, source = version_repo
    before = (source / "version.json").read_bytes()
    destination = tmp_path / "snapshot"
    prepare_snapshot(repo, source, destination)

    stamp_version(repo, destination)

    info = json.loads((destination / "version.json").read_text(encoding="utf-8"))
    expected = json.loads(before)
    expected.update(
        commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, text=True,
        ).strip(),
        commit_date="2024-12-10T13:14:15+02:00",
    )
    assert info == expected
    assert (source / "version.json").read_bytes() == before


def test_snapshot_version_refuses_uncommitted_source(version_repo, tmp_path):
    repo, source = version_repo
    (source / "app.py").write_text("print('uncommitted')\n", encoding="utf-8")
    destination = tmp_path / "snapshot"
    prepare_snapshot(repo, source, destination)

    with pytest.raises(ValueError, match="clean source checkout"):
        stamp_version(repo, destination)

    assert json.loads((destination / "version.json").read_text())["commit"] is None
