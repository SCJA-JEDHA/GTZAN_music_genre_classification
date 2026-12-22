"""Promote a challenger that passed `validate_challenger`, if nothing moved since the validation."""

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import mlflow
from mlflow import MlflowClient

from training.validate_challenger import FAMILIES, find_challenger, find_production

PREVIOUS_ALIAS = "previous_production"


def promote(client, report):
    family = report["family"]
    alias = FAMILIES[family]["production_alias"]
    if report["status"] != "passed":
        raise ValueError("Le rapport de validation n'est pas 'passed'")
    challenger = find_challenger(client, family)
    expected = report["challenger"]
    if (challenger.name, challenger.version) != (expected["name"], expected["version"]):
        raise ValueError("L'alias challenger a changé depuis la validation")
    tags = client.get_model_version(challenger.name, challenger.version).tags
    if tags.get("validation_run_id") != report.get("validation_run_id"):
        raise ValueError("Le challenger a été revalidé depuis ce rapport")
    production = find_production(client, family)
    expected_production = report["production"]
    current = None if production is None else (production.name, production.version)
    if current != (None if expected_production is None else (expected_production["name"], expected_production["version"])):
        raise ValueError("Le modèle de production a changé depuis la validation")

    if production is not None:
        client.set_registered_model_alias(production.name, PREVIOUS_ALIAS, production.version)
    client.set_registered_model_alias(challenger.name, alias, challenger.version)
    if production is not None and production.name != challenger.name:
        # one holder only: the CNN API looks the alias up across every registered model
        client.delete_registered_model_alias(production.name, alias)
    client.set_model_version_tag(
        challenger.name, challenger.version, "promoted_at", datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    return {
        "promoted": f"{challenger.name}/{challenger.version}", "alias": alias,
        "previous": None if production is None else f"{production.name}/{production.version}",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, help="validation_report_<famille>.json")
    args = parser.parse_args()
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    print(json.dumps(promote(MlflowClient(), report), ensure_ascii=False))


if __name__ == "__main__":
    main()
