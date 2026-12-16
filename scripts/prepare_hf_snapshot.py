"""Prepare a tracked-files-only Hugging Face snapshot without local secrets."""

import argparse
from pathlib import Path
import shutil
import subprocess


EXCLUDED_DIRECTORIES = {"__pycache__", "mlruns", "mlartifacts", ".git"}
EXCLUDED_SUFFIXES = {".cfg", ".db", ".sqlite", ".sqlite3", ".pyc", ".ipynb"}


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
    args = parser.parse_args()
    prepare_snapshot(Path(__file__).resolve().parent.parent, args.source, args.destination)
