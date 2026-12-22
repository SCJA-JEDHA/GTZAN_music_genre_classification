"""Prepare a tracked-files-only Hugging Face snapshot without local secrets."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import shutil
import subprocess


EXCLUDED_DIRECTORIES = {"__pycache__", "mlruns", "mlartifacts", ".git"}
EXCLUDED_SUFFIXES = {".cfg", ".db", ".sqlite", ".sqlite3", ".pyc", ".ipynb"}


def stamp_version(repo: Path, destination: Path) -> None:
    dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True)
    if dirty.strip():
        raise ValueError("Version metadata requires a clean source checkout")
    path = destination / "version.json"
    info = json.loads(path.read_text(encoding="utf-8"))
    if not re.fullmatch(r"(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)", info["version"]):
        raise ValueError("Version must use MAJOR.MINOR.PATCH")
    commit, commit_date = subprocess.check_output(
        ["git", "show", "-s", "--format=%H%n%cI", "HEAD"], cwd=repo, text=True,
    ).strip().splitlines()
    if datetime.fromisoformat(commit_date).tzinfo is None:
        raise ValueError("Commit date must contain a timezone")
    info.update(commit=commit, commit_date=commit_date)
    path.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def prepare_snapshot(repo: Path, source: Path, destination: Path) -> None:
    repo = repo.resolve()
    source = source.resolve()
    relative_source = source.relative_to(repo)
    if source == repo or not source.is_dir():
        raise ValueError("Source must be an existing subdirectory of the repository")
    if destination.exists():
        raise FileExistsError(destination)

    tracked = subprocess.check_output(
        ["git", "ls-files", "-z", "--", relative_source.as_posix()], cwd=repo,
    )
    selected = []
    for entry in tracked.decode("utf-8").split("\0"):
        if not entry:
            continue
        path = repo / entry
        relative = path.relative_to(source)
        if (
            EXCLUDED_DIRECTORIES.intersection(relative.parts)
            or path.suffix.lower() in EXCLUDED_SUFFIXES
            or path.name.startswith((".env", ".secret"))
            or path.name == "secrets.toml"
        ):
            continue
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Tracked source is not a regular file: {relative}")
        path.resolve().relative_to(source)
        selected.append((path, relative))

    if not selected:
        raise ValueError("No deployable tracked files found")
    destination.mkdir(parents=True)
    for path, relative in selected:
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--stamp-version", action="store_true", help="Stamp version.json with the source commit and its date")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parent.parent
    prepare_snapshot(repo, args.source, args.destination)
    if args.stamp_version:
        stamp_version(repo, args.destination)
