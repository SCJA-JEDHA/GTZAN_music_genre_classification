"""Poll monitoring runs and track automatic retraining attempts in S3."""

import argparse
import json
import os
import re
import time

import boto3
from botocore.exceptions import ClientError
from mlflow import MlflowClient


PREFIX = "MUSIC_USER/monitoring/retraining"
ACTIVATION_KEY = f"{PREFIX}/activation.json"
COOLDOWN_MS = 24 * 60 * 60 * 1000
FAMILIES = ("svm", "cnn")
RUN_ID = re.compile(r"[0-9a-f]{32}")


def _read(s3, bucket, key):
    try:
        body = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
    except ClientError as exc:
        if exc.response["Error"]["Code"] in ("NoSuchKey", "404", "NotFound"):
            return None
        raise
    result = json.loads(body)
    if not isinstance(result, dict):
        raise ValueError(f"Objet S3 invalide : {key}")
    return result


def _write(s3, bucket, key, value, **kwargs):
    s3.put_object(
        Bucket=bucket, Key=key, Body=json.dumps(value).encode("utf-8"),
        ContentType="application/json", **kwargs,
    )


def _activation(s3, bucket, now):
    activation = _read(s3, bucket, ACTIVATION_KEY)
    if activation is None:
        try:
            _write(s3, bucket, ACTIVATION_KEY, {"start_ms": now}, IfNoneMatch="*")
        except ClientError as exc:
            if exc.response["Error"]["Code"] not in ("PreconditionFailed", "412"):
                raise
        activation = _read(s3, bucket, ACTIVATION_KEY)
    if not activation or type(activation.get("start_ms")) is not int or activation["start_ms"] < 0:
        raise ValueError("Date d'activation du monitoring invalide")
    return activation["start_ms"]


def _state(s3, bucket, family):
    if family not in FAMILIES:
        raise ValueError("Modèle inconnu")
    state = _read(s3, bucket, f"{PREFIX}/state/{family}.json")
    if state is None:
        return {"last_attempt_ms": None, "processed_run_ids": [], "active_plan": None}
    last = state.get("last_attempt_ms")
    ids = state.get("processed_run_ids")
    active = state.get("active_plan")
    if (
        (last is not None and (type(last) is not int or last < 0))
        or not isinstance(ids, list)
        or any(not isinstance(run_id, str) or not RUN_ID.fullmatch(run_id) for run_id in ids)
        or (active is not None and not isinstance(active, str))
    ):
        raise ValueError(f"État de réentraînement invalide pour {family}")
    return state


def _plan_key(run_id, attempt):
    if not re.fullmatch(r"\d+", run_id) or not re.fullmatch(r"\d+", attempt):
        raise ValueError("Identifiant GitHub Actions invalide")
    return f"{PREFIX}/plans/{run_id}-{attempt}.json"


def _plan(s3, bucket, plan_uri, run_id, attempt):
    key = _plan_key(run_id, attempt)
    if plan_uri != f"s3://{bucket}/{key}":
        raise ValueError("Plan de monitoring invalide pour ce run GitHub")
    plan = _read(s3, bucket, key)
    if not plan or set(plan) != set(FAMILIES):
        raise ValueError("Plan de monitoring absent ou invalide")
    for ids in plan.values():
        if not isinstance(ids, list) or any(
            not isinstance(run, str) or not RUN_ID.fullmatch(run) for run in ids
        ):
            raise ValueError("Identifiants MLflow invalides dans le plan")
    return plan


def poll(client, s3, bucket, run_id, attempt, now):
    start = _activation(s3, bucket, now)
    if start > now:
        raise ValueError("Date d'activation du monitoring située dans le futur")
    experiment = client.get_experiment_by_name("music_monitoring")
    if experiment is None:
        raise ValueError("Expérience MLflow music_monitoring introuvable")
    states = {family: _state(s3, bucket, family) for family in FAMILIES}
    processed = {family: set(states[family]["processed_run_ids"]) for family in FAMILIES}
    pending = {family: set() for family in FAMILIES}
    token = None
    while True:
        page = client.search_runs(
            [experiment.experiment_id],
            filter_string=f"attributes.start_time >= {start} and attributes.status = 'FINISHED' and tags.trigger_source = 'airflow_monitoring'",
            max_results=1000,
            page_token=token,
        )
        for run in page:
            tags = run.data.tags
            statuses = {name: tags.get(f"{name}_status") for name in ("data", "svm", "cnn")}
            if any(value not in ("ok", "skipped", "alert") for value in statuses.values()):
                raise ValueError(f"Statuts de monitoring invalides : {run.info.run_id}")
            if not RUN_ID.fullmatch(run.info.run_id):
                raise ValueError("Identifiant de run MLflow invalide")
            for family in FAMILIES:
                if statuses["data"] == "alert" or statuses[family] == "alert":
                    if run.info.run_id not in processed[family]:
                        pending[family].add(run.info.run_id)
        token = page.token
        if not token:
            break
    plan = {}
    for family in FAMILIES:
        last = states[family]["last_attempt_ms"]
        if last is not None and last > now:
            raise ValueError(f"Date de dernière tentative future pour {family}")
        plan[family] = sorted(pending[family]) if last is None or now - last >= COOLDOWN_MS else []
    uri = ""
    if any(plan.values()):
        key = _plan_key(run_id, attempt)
        _write(s3, bucket, key, plan)
        uri = f"s3://{bucket}/{key}"
    return plan, uri


def begin(s3, bucket, family, plan_uri, run_id, attempt, now):
    plan = _plan(s3, bucket, plan_uri, run_id, attempt)
    if family not in FAMILIES or not plan[family]:
        raise ValueError("Aucune alerte à traiter pour ce modèle")
    state = _state(s3, bucket, family)
    last = state["last_attempt_ms"]
    if last is not None and (last > now or now - last < COOLDOWN_MS):
        raise ValueError(f"Limite de 24 heures non respectée pour {family}")
    state["last_attempt_ms"] = now
    state["active_plan"] = plan_uri
    _write(s3, bucket, f"{PREFIX}/state/{family}.json", state)


def complete(s3, bucket, family, plan_uri, run_id, attempt):
    plan = _plan(s3, bucket, plan_uri, run_id, attempt)
    state = _state(s3, bucket, family)
    if state["active_plan"] != plan_uri or not plan[family]:
        raise ValueError("Tentative de réentraînement active introuvable")
    state["processed_run_ids"] = sorted(set(state["processed_run_ids"]) | set(plan[family]))
    state["active_plan"] = None
    _write(s3, bucket, f"{PREFIX}/state/{family}.json", state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("poll", "begin", "complete"))
    parser.add_argument("--family", choices=FAMILIES)
    parser.add_argument("--plan")
    args = parser.parse_args()
    s3 = boto3.client("s3")
    bucket = os.environ["AWS_BUCKET"]
    run_id = os.environ["GITHUB_RUN_ID"]
    attempt = os.environ["GITHUB_RUN_ATTEMPT"]
    now = time.time_ns() // 1_000_000
    if args.action == "poll":
        client = MlflowClient(tracking_uri=os.environ["MLFLOW_TRACKING_URI"])
        plan, uri = poll(client, s3, bucket, run_id, attempt, now)
        for family in FAMILIES:
            print(f"{family}={str(bool(plan[family])).lower()}")
        print(f"plan={uri}")
    else:
        if not args.family or not args.plan:
            parser.error("--family et --plan sont requis")
        if args.action == "begin":
            begin(s3, bucket, args.family, args.plan, run_id, attempt, now)
        else:
            complete(s3, bucket, args.family, args.plan, run_id, attempt)


if __name__ == "__main__":
    main()
