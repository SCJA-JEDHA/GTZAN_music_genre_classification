from lightning_sdk import CloudAccount, Job, Machine, Teamspace  # type: ignore[import-not-found]
import time
import os
from pathlib import Path
import boto3
from botocore.exceptions import ClientError
from dotenv import load_dotenv

load_dotenv()


LIGHTNING_TEAMSPACE = os.environ.get("LIGHTNING_TEAMSPACE")
BUCKET_NAME = "music-classification-project2"
MANIFEST_KEY = "MUSIC_PROD/partitions/latest.json"
MANIFEST_KEY_S = "MUSIC_PROD/latest.json"


# Test d'initialisation de job distant sur Lightning Cloud
def test_remote_machine(machine=Machine.A100, cloud_account="gcp-lightning-public-prod"):
    job = Job.run(
        name=f"cnn-test-{time.strftime('%Y%m%d-%H%M%S')}",
        machine=Machine.A100,
        cloud_account="gcp-lightning-public-prod",
        command="python --version && (nvidia-smi || echo 'No GPU')",
        image="python:3.11-slim",
        teamspace=LIGHTNING_TEAMSPACE,
        max_run_attempts=1)

    print("Suivi : ", job.link)
    str_status = ""
    while str(job.status) not in ["Completed", "Failed", "Stopped"]:
        if str_status != str(job.status):
            print("Statut : ", job.status)
            str_status = str(job.status)
            time.sleep(10)
    print("Statut : ", job.status)
    print(job.logs())
# Fin test d'initialisation de job distant sur Lightning Cloud

# Test de manifest du bucket sur Lightning Cloud
def test_bucket_manifest():
    s3 = boto3.client("s3")
    try:
        s3.head_object(Bucket=BUCKET_NAME, Key=MANIFEST_KEY)
    except ClientError as exc:
        raise SystemExit(f"Manifeste introuvable : s3://{BUCKET_NAME}/{MANIFEST_KEY} ({exc.response['Error']['Code']})")
    print(f"Manifeste trouvé : s3://{BUCKET_NAME}/{MANIFEST_KEY}")
# Fin test de manifest du bucket sur Lightning Cloud

# Test de manifest du bucket sur Lightning Cloud
def test_bucket_manifest_s():
    s3 = boto3.client("s3")
    try:
        s3.head_object(Bucket=BUCKET_NAME, Key=MANIFEST_KEY_S)
    except ClientError as exc:
        raise SystemExit(f"Manifeste introuvable : s3://{BUCKET_NAME}/{MANIFEST_KEY_S} ({exc.response['Error']['Code']})")
    print(f"Manifeste trouvé : s3://{BUCKET_NAME}/{MANIFEST_KEY_S}")
# Fin test de manifest du bucket sur Lightning Cloud

# Test de job distant sur Lightning Cloud avec le manifest du bucket
def test_manifeste(limite=20):
    code = (Path(__file__).parent / "job_manifeste.py").read_text(encoding="utf-8")
    job = Job.run(
        name=f"cnn-manifeste-{time.strftime('%Y%m%d-%H%M%S')}",
        machine=Machine.CPU,  # pas besoin de GPU pour lire un manifeste et télécharger des images
        image="python:3.11-slim",
        command="pip install --quiet boto3 pillow && python - <<'PY'\n" + code + "\nPY",
        teamspace=LIGHTNING_TEAMSPACE,
        env={
            "MANIFEST_URI": f"s3://{BUCKET_NAME}/{MANIFEST_KEY}",
            "MANIFEST_URI_S": f"s3://{BUCKET_NAME}/{MANIFEST_KEY_S}",
            "LIMIT": str(limite),
            "AWS_DEFAULT_REGION": os.environ.get("AWS_DEFAULT_REGION", "eu-west-3"),
        },
        # Les clés AWS passent en secrets : chiffrées, jamais affichées dans l'interface ni les logs
        secrets={
            "AWS_ACCESS_KEY_ID": os.environ["AWS_ACCESS_KEY_ID"],
            "AWS_SECRET_ACCESS_KEY": os.environ["AWS_SECRET_ACCESS_KEY"],
        },
        max_run_attempts=1)

    print("Suivi : ", job.link)
    str_status = ""
    while str(job.status) not in ["Completed", "Failed", "Stopped"]:
        if str_status != str(job.status):
            print("Statut : ", job.status)
            str_status = str(job.status)
            time.sleep(10)
    print("Statut : ", job.status)
    print(job.logs())
# Fin test de job distant sur Lightning Cloud avec le manifest du bucket

# Test de job distant sur Lightning Cloud avec le manifest du bucket et les requirements_cnn.txt
def test_requirements(limite=20):
    code = (Path(__file__).parent / "job_manifeste.py").read_text(encoding="utf-8")
    job = Job.run(
        name=f"cnn-manifeste-{time.strftime('%Y%m%d-%H%M%S')}",
        machine=Machine.A100,  # pas besoin de GPU pour lire un manifeste et télécharger des images
        image="python:3.12-slim",
        cloud_account="gcp-lightning-public-prod",
        command="pip install --quiet -r requirements_cnn.txt && python - <<'PY'\n" + code + "\nPY",
        teamspace=LIGHTNING_TEAMSPACE,
        env={
            "LIMIT": str(limite),
            "AWS_DEFAULT_REGION": os.environ.get("AWS_DEFAULT_REGION", "eu-west-3"),
        },
        # Les clés AWS passent en secrets : chiffrées, jamais affichées dans l'interface ni les logs
        secrets={
            "AWS_ACCESS_KEY_ID": os.environ["AWS_ACCESS_KEY_ID"],
            "AWS_SECRET_ACCESS_KEY": os.environ["AWS_SECRET_ACCESS_KEY"],
            "BACKEND_STORE_URI": os.environ["BACKEND_STORE_URI"],
            "ARTIFACT_ROOT": os.environ["ARTIFACT_ROOT"],
            "MLFLOW_TRACKING_URI": os.environ["MLFLOW_TRACKING_URI"],
            "MANIFEST_KEY": os.environ["MANIFEST_KEY"]
        },
        max_run_attempts=1)

    print("Suivi : ", job.link)
    str_status = ""
    while str(job.status) not in ["Completed", "Failed", "Stopped"]:
        if str_status != str(job.status):
            print("Statut : ", job.status)
            str_status = str(job.status)
            time.sleep(10)
    print("Statut : ", job.status)
    print(job.logs())
# Fin test de job distant sur Lightning Cloud avec le manifest du bucket et les requirements_cnn.txt

test_requirements()