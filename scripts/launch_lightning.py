# Script de lancement d'un entraînement sur lightningAI
from lightning_sdk import CloudAccount, Job, Machine, Teamspace  # type: ignore[import-not-found]
import time
import os
from pathlib import Path
import boto3
from botocore.exceptions import ClientError
from dotenv import load_dotenv
import argparse
import sys


def main():

    # Utilisation du parser pour test ou vrai challenger
    parser = argparse.ArgumentParser()
    parser.add_argument("--challenger", action="store_true")
    args = parser.parse_args()

    # Variables copiées telles quelles vers la machine Lightning
    lightning_env = {nom: os.environ.get(nom) for nom in [
        "IMAGE",    "BUCKET", "AWS_DEFAULT_REGION", "MANIFEST_KEY", "PRODUCTION_FEATURES", "MLFLOW_TRACKING_URI"
    ]}
    lightning_secrets = {nom: os.environ.get(nom) for nom in ["AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"]}
    lightning_secrets["MLFLOW_TRACKING_USERNAME"] = os.environ.get("MLFLOW_TRACKING_USERNAME")
    lightning_secrets["MLFLOW_TRACKING_PASSWORD"] = os.environ.get("MLFLOW_TRACKING_PASSWORD")

    LIGHTNING_TEAMSPACE = os.environ.get("LIGHTNING_TEAMSPACE")
    IMAGE_TRAIN = os.environ.get("IMAGE")

    if args.challenger:
        NAME_JOB = f"cnn-challenger-{time.strftime('%Y%m%d-%H%M%S')}"
        lightning_env["EPOCHS"] = "200"
        lightning_env["CHALLENGER"] = "true"
    else:
        NAME_JOB = f"cnn-test-{time.strftime('%Y%m%d-%H%M%S')}"
        lightning_env["EPOCHS"] = "1"
        lightning_env["CHALLENGER"] = "false"

    PRESET_CNN = os.environ.get("PRESET_CNN")

    # Lancement du job
    job = Job.run(
        name=NAME_JOB,
        command=f"cd /app && python -u train_cnn.py {PRESET_CNN}",
        machine=Machine.A100,
        cloud_account="gcp-lightning-public-prod",
        image=IMAGE_TRAIN,
        image_credentials="ghcr_pull",
        teamspace=LIGHTNING_TEAMSPACE,
        env=lightning_env,
        secrets=lightning_secrets,
        max_run_attempts=1,
    )

    # Suivi du job
    print("Suivi : ", job.link)
    str_status = ""
    while str(job.status) not in ["Completed", "Failed", "Stopped", "Deleted"]:
        if str_status != str(job.status):
            str_status = str(job.status)
            print("Statut : ", job.status)
        time.sleep(10)
    print("Statut : ", job.status)
    print(job.logs())
    if str(job.status) != "Completed":
        sys.exit("Le job lightning a échoué. Ouvrez le lien de suivi pour plus de détails.")



if __name__ == "__main__":
    main()
