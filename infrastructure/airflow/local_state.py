"""Transfer a stopped local Airflow installation using PostgreSQL dump/restore."""

import argparse
import hashlib
import json
import shutil
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TABLES = ("dag_run", "task_instance", "xcom")


def run(command, cwd=HERE):
    result = subprocess.run(command, cwd=cwd, capture_output=True, text=True, timeout=600)
    if result.returncode:
        # Compose output can include expanded credentials; do not print it.
        raise RuntimeError(f"{command[0]} failed (exit {result.returncode}); check local service logs")
    return result.stdout.strip()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_backup(directory):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest["format"] != 1 or "database.dump" not in manifest["files"]:
        raise ValueError("Unsupported or incomplete backup")
    for name, checksum in manifest["files"].items():
        relative = PurePosixPath(name)
        if "\\" in name or ":" in name or relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Unsafe backup path")
        if name != "database.dump" and (not relative.parts or relative.parts[0] != "logs"):
            raise ValueError("Unexpected backup file")
        path = directory.joinpath(*relative.parts)
        if not path.resolve().is_relative_to(directory.resolve()) or path.is_symlink():
            raise ValueError("Backup file points outside the backup")
        if digest(path) != checksum:
            raise ValueError(f"Backup checksum mismatch: {name}")
    actual = {p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()}
    if actual != set(manifest["files"]) | {"manifest.json"}:
        raise ValueError("Backup contains unexpected or incomplete files")
    return manifest


class LocalState:
    def __init__(self, compose_file, env_file, project=None):
        self.command = ["docker", "compose", "--env-file", str(env_file)]
        if project:
            self.command += ["--project-name", project]
        self.command += ["-f", str(compose_file)]
        config = json.loads(self.compose("config", "--format", "json"))
        services = config["services"]
        environment = services["airflow-scheduler"]["environment"]
        uri = urlsplit(environment["AIRFLOW__DATABASE__SQL_ALCHEMY_CONN"])
        backend = urlsplit(environment["AIRFLOW__CELERY__RESULT_BACKEND"])
        if uri.hostname != "postgres" or uri.path != "/airflow" or backend.hostname != "postgres" or backend.path != "/airflow":
            raise ValueError("This tool only supports the local postgres service and airflow database")
        if services["postgres"]["image"] != "postgres:16":
            raise ValueError("PostgreSQL 16 is required")
        key = environment["AIRFLOW__CORE__FERNET_KEY"]
        if not key:
            raise ValueError("A stable Fernet key is required")
        self.key_hash = hashlib.sha256(key.encode()).hexdigest()
        self.image = services["airflow-scheduler"]["image"]
        mounts = services["airflow-scheduler"]["volumes"]
        self.logs = Path(next(mount["source"] for mount in mounts if mount["target"] == "/opt/airflow/logs"))

    def compose(self, *args):
        return run([*self.command, *args])

    def sql(self, query):
        return self.compose(
            "exec", "-T", "postgres", "psql", "-U", "airflow", "-d", "airflow",
            "-At", "-v", "ON_ERROR_STOP=1", "-c", query,
        )

    def preflight(self):
        running = set(self.compose("ps", "--status", "running", "--services").splitlines())
        if "postgres" not in running or running - {"postgres", "redis"}:
            raise ValueError("Keep only postgres (and optionally redis) running; stop Airflow before transfer")
        version = int(self.sql("SHOW server_version_num"))
        if not 160000 <= version < 170000:
            raise ValueError("The running server must be PostgreSQL 16")
        return run([
            "docker", "run", "--rm", "--network", "none", "--entrypoint", "python",
            self.image, "-c", "from importlib.metadata import version; print(version('apache-airflow'))",
        ])

    def counts(self):
        return {table: int(self.sql(f"SELECT count(*) FROM {table}")) for table in TABLES}

    def backup(self, directory):
        version = self.preflight()
        active = int(self.sql("SELECT count(*) FROM task_instance WHERE state IN ('running', 'queued', 'restarting')"))
        if active:
            raise ValueError("Unfinished tasks remain; resolve them before backing up (Redis is not copied)")
        if directory.resolve().is_relative_to(ROOT.resolve()):
            raise ValueError("Store the sensitive backup outside the Git repository")
        directory.mkdir(parents=True, exist_ok=False)
        remote = f"/tmp/musicai-{uuid.uuid4().hex}.dump"
        try:
            self.compose(
                "exec", "-T", "postgres", "pg_dump", "-U", "airflow", "-d", "airflow",
                "--format=custom", "--no-owner", "--no-privileges", "--file", remote,
            )
            self.compose("cp", f"postgres:{remote}", str(directory / "database.dump"))
        finally:
            self.compose("exec", "-T", "postgres", "rm", "-f", remote)
        skipped_links = []

        def ignore_links(source, names):
            ignored = []
            for name in names:
                path = Path(source) / name
                if not path.resolve().is_relative_to(self.logs.resolve()):
                    raise ValueError("A log link points outside the logs directory")
                if path.is_symlink():
                    ignored.append(name)
                    skipped_links.append(path.relative_to(self.logs).as_posix())
            return ignored

        if self.logs.exists():
            shutil.copytree(self.logs, directory / "logs", ignore=ignore_links)
        else:
            (directory / "logs").mkdir()
        files = {
            path.relative_to(directory).as_posix(): digest(path)
            for path in directory.rglob("*") if path.is_file()
        }
        manifest = {
            "format": 1, "created_at": datetime.now(timezone.utc).isoformat(),
            "airflow_version": version, "postgres_major": 16,
            "fernet_sha256": self.key_hash, "counts": self.counts(), "files": files,
            "git_commit": run(["git", "rev-parse", "HEAD"], cwd=ROOT),
            "worktree_dirty": bool(run(["git", "status", "--porcelain"], cwd=ROOT)),
            "skipped_log_links": skipped_links,
        }
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        read_backup(directory)
        print("Backup verified. It contains sensitive metadata/logs, but no .env or Fernet key.")
        if manifest["worktree_dirty"]:
            print("WARNING: uncommitted code exists. Transfer that code separately or commit it before migration.")
        if skipped_links:
            print("Log symlink aliases omitted; their regular target files remain in the backup.")

    def restore(self, directory):
        manifest = read_backup(directory)
        version = self.preflight()
        if manifest["postgres_major"] != 16 or manifest["airflow_version"] != version:
            raise ValueError("Restore with the same Airflow version and PostgreSQL 16 first")
        if manifest["fernet_sha256"] != self.key_hash:
            raise ValueError("Fernet key differs: securely transfer the original key before restoring")
        tables = int(self.sql(
            "SELECT count(*) FROM information_schema.tables "
            "WHERE table_schema NOT IN ('pg_catalog', 'information_schema')"
        ))
        if tables:
            raise ValueError("Target database is not empty; refusing to overwrite it")
        if self.logs.exists() and any(self.logs.iterdir()):
            raise ValueError("Target logs directory is not empty; refusing to overwrite it")
        remote = f"/tmp/musicai-{uuid.uuid4().hex}.dump"
        try:
            self.compose("cp", str(directory / "database.dump"), f"postgres:{remote}")
            self.compose(
                "exec", "-T", "postgres", "pg_restore", "-U", "airflow", "-d", "airflow",
                "--exit-on-error", "--single-transaction", "--no-owner", "--no-privileges", remote,
            )
        finally:
            self.compose("exec", "-T", "postgres", "rm", "-f", remote)
        if self.counts() != manifest["counts"]:
            raise RuntimeError("Restored row counts differ: leave Airflow stopped and investigate")
        shutil.copytree(directory / "logs", self.logs, dirs_exist_ok=True)
        print("Database and logs restored and verified. Airflow remains stopped.")
        print(f"Use the same DAG code (backup commit: {manifest['git_commit']}) before starting.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compose-file", type=Path, default=HERE / "docker-compose.yaml")
    parser.add_argument("--env-file", type=Path, default=HERE / ".env")
    parser.add_argument("--project-name")
    parser.add_argument("action", choices=("backup", "restore"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    state = LocalState(args.compose_file.resolve(), args.env_file.resolve(), args.project_name)
    getattr(state, args.action)(args.directory.resolve())


if __name__ == "__main__":
    main()
