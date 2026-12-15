"""
Promotion du modèle `challenger` vers l'alias de production.

Le challenger (posé par train.py) devient `production_classifier` si :
  - sa test_accuracy_score atteint --min_accuracy ;
  - et il fait au moins aussi bien que le modèle de production actuel (+ --margin).
Sans modèle de production, il suffit d'atteindre le seuil.
"""
import argparse
import os
import sys

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

MODEL_NAME = "MGC_features_SVM_baseline"
CHALLENGER_ALIAS = "challenger"
PRODUCTION_ALIAS = "production_classifier"
METRIC = "test_accuracy_score"


def _version_or_none(client, name, alias):
    try:
        return client.get_model_version_by_alias(name, alias)
    except MlflowException:
        return None


def _metric(client, model_version):
    return client.get_run(model_version.run_id).data.metrics.get(METRIC)


def promote(client, name=MODEL_NAME, min_accuracy=0.0, margin=0.0):
    """Retourne un dict {promoted, reason, challenger, production, ...}."""
    challenger = _version_or_none(client, name, CHALLENGER_ALIAS)
    if challenger is None:
        return {"promoted": False, "reason": f"aucun alias '{CHALLENGER_ALIAS}'"}

    new_acc = _metric(client, challenger)
    result = {"promoted": False, "challenger": challenger.version, "challenger_accuracy": new_acc}
    if new_acc is None:
        result["reason"] = f"métrique {METRIC} absente"
        return result
    if new_acc < min_accuracy:
        result["reason"] = f"accuracy {new_acc:.4f} < seuil {min_accuracy:.4f}"
        return result

    production = _version_or_none(client, name, PRODUCTION_ALIAS)
    if production is not None:
        result["production"] = production.version
        old_acc = _metric(client, production)
        result["production_accuracy"] = old_acc
        if production.version == challenger.version:
            result["reason"] = "le challenger est déjà en production"
            return result
        if old_acc is not None and new_acc < old_acc + margin:
            result["reason"] = f"accuracy {new_acc:.4f} < production {old_acc:.4f} + marge {margin}"
            return result

    client.set_registered_model_alias(name, PRODUCTION_ALIAS, challenger.version)
    result.update(promoted=True, reason="challenger promu en production")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min_accuracy", type=float, default=0.0)
    parser.add_argument("--margin", type=float, default=0.0)
    parser.add_argument("--model_name", default=MODEL_NAME)
    args = parser.parse_args()

    client = MlflowClient(os.environ["MLFLOW_TRACKING_URI"])
    result = promote(client, args.model_name, args.min_accuracy, args.margin)
    print(result)

    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a", encoding="utf-8") as f:
            f.write(f"promoted={str(result['promoted']).lower()}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
