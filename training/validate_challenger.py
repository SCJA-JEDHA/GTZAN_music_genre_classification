"""Compare a challenger with the production model on the locked, unseen test rows.

The evaluation set comes from the challenger's own training manifest (its `test` rows,
which the challenger never trained on). Rows the production model saw (train or
validation, or the legacy initial partitions when it has no manifest) are removed, so
both models are scored on tracks neither of them has ever learned from.
No alias is moved here: promotion is a separate, human-approved step.
"""

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from training.legacy_split import legacy_splits
from training.shared_dataset import _identity, validate_manifest
from training.svm.train_model_features import _read_csv, prepare_data

CHALLENGER_ALIAS = "challenger"
FAMILIES = {
    "svm": {"challenger_model": "MGC_features_SVM_baseline", "production_alias": "production_classifier"},
    "cnn": {"challenger_model": "MGC_images_CNN_challenger", "production_alias": "production_cnn"},
}
LEGACY_CNN_CLASSES = ("CNN_AudioSpectral", "CNN_AudioSpectralV2", "CNN_AudioSpectralV3")


def find_challenger(client, family):
    name = FAMILIES[family]["challenger_model"]
    try:
        return client.get_model_version_by_alias(name, CHALLENGER_ALIAS)
    except MlflowException as exc:
        raise ValueError(f"Aucun alias '{CHALLENGER_ALIAS}' sur {name}") from exc


def find_production(client, family):
    """The production alias may sit on any registered model name (the CNN API searches them all)."""
    alias = FAMILIES[family]["production_alias"]
    holders = [(model.name, model.aliases[alias]) for model in client.search_registered_models() if alias in model.aliases]
    if len(holders) > 1:
        raise ValueError(f"L'alias '{alias}' est porté par plusieurs modèles : {[name for name, _ in holders]}")
    if not holders:
        return None
    return client.get_model_version(*holders[0])


def _artifact_json(client, version, name):
    try:
        return json.loads(Path(client.download_artifacts(version.run_id, name)).read_text(encoding="utf-8"))
    except (MlflowException, OSError):
        return None


def seen_identities(client, version, family, reference):
    """Identities the model trained on (train and validation), and where that knowledge comes from."""
    manifest = _artifact_json(client, version, "training_data_manifest.json")
    if manifest is not None:
        return {_identity(row) for row in manifest["rows"] if row.get("split") in {"train", "validation"}}, "manifest"
    seen = legacy_splits(reference)[f"{family}_seen"]
    return {f"gtzan:{filename}" for filename in seen}, "legacy"


def class_names(client, version, reference):
    mapping = _artifact_json(client, version, "label_mapping.json")
    if mapping is None:
        return sorted(set(reference["label"]))
    return [label for label, _ in sorted(mapping.items(), key=lambda item: item[1])]


def _load_torch_model(uri):
    import importlib.util
    import sys

    try:
        return mlflow.pytorch.load_model(uri, map_location="cpu")
    except (AttributeError, ModuleNotFoundError):
        # Models logged by the original script pickle classes defined in __main__
        path = Path(__file__).parent / "z_originals" / "cnn" / "train_cnn.py"
        spec = importlib.util.spec_from_file_location("legacy_cnn_train", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        for name in LEGACY_CNN_CLASSES:
            setattr(sys.modules["__main__"], name, getattr(module, name))
        return mlflow.pytorch.load_model(uri, map_location="cpu")


def predict_svm(client, version, rows, features, reference):
    model = mlflow.sklearn.load_model(f"models:/{version.name}/{version.version}")
    names = class_names(client, version, reference)
    encoded = model.predict(features.loc[[row["combined_row"] for row in rows]])
    return [names[int(index)] for index in encoded]


def predict_cnn(client, version, rows, reference):
    import torch
    from torch.utils.data import DataLoader

    from training.cnn.image_dataset import ImageDataset

    names = class_names(client, version, reference)
    model = _load_torch_model(f"models:/{version.name}/{version.version}")
    model.eval()
    loader = DataLoader(ImageDataset(rows, {name: index for index, name in enumerate(names)}), batch_size=64)
    predicted = []
    with torch.no_grad():
        for inputs, _ in loader:
            predicted.extend(model(inputs).argmax(dim=1).tolist())
    return [names[index] for index in predicted]


def score(actual, predicted):
    labels = sorted(set(actual))
    recalls = recall_score(actual, predicted, labels=labels, average=None, zero_division=0)
    precisions = precision_score(actual, predicted, labels=labels, average=None, zero_division=0)
    matrix_labels = sorted(set(actual) | set(predicted))
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "f1_weighted": float(f1_score(actual, predicted, average="weighted", zero_division=0)),
        "f1_macro": float(f1_score(actual, predicted, average="macro", zero_division=0)),
        "recall_by_genre": {label: float(value) for label, value in zip(labels, recalls)},
        "precision_by_genre": {label: float(value) for label, value in zip(labels, precisions)},
        "confusion_matrix": {
            "labels": matrix_labels,
            "rows_actual_columns_predicted": confusion_matrix(actual, predicted, labels=matrix_labels).tolist(),
        },
    }


def decide(challenger, production, *, rows, min_rows, max_genre_drop, min_accuracy):
    checks = [{"name": "eval_rows", "passed": rows >= min_rows, "detail": f"{rows} lignes (minimum {min_rows})"}]
    if production is None:
        checks.append({
            "name": "min_accuracy", "passed": challenger["accuracy"] >= min_accuracy,
            "detail": f"{challenger['accuracy']:.3f} (minimum {min_accuracy}, aucun modèle en production)",
        })
    else:
        for metric in ("accuracy", "f1_weighted"):
            checks.append({
                "name": metric, "passed": challenger[metric] >= production[metric],
                "detail": f"challenger {challenger[metric]:.3f} / production {production[metric]:.3f}",
            })
        drops = {
            genre: production["recall_by_genre"][genre] - recall
            for genre, recall in challenger["recall_by_genre"].items() if genre in production["recall_by_genre"]
        }
        worst = max(drops, key=drops.get)
        checks.append({
            "name": "recall_by_genre", "passed": drops[worst] <= max_genre_drop,
            "detail": f"pire baisse : {worst} {drops[worst]:+.3f} (seuil {max_genre_drop})",
        })
    return checks


def validate(client, family, *, output_dir, min_rows=100, max_genre_drop=0.10, min_accuracy=0.5,
             gtzan=None, production_features=None):
    challenger = find_challenger(client, family)
    production = find_production(client, family)
    if production is not None and production.name == challenger.name and production.version == challenger.version:
        raise ValueError("Le challenger est déjà le modèle de production")
    manifest = _artifact_json(client, challenger, "training_data_manifest.json")
    if manifest is None:
        raise ValueError("Le challenger n'a pas de manifeste d'entraînement : validation impossible")
    params = client.get_run(challenger.run_id).data.params
    reference = _read_csv(gtzan or params["gtzan_input"])
    production_data = _read_csv(production_features or params["production_input"])
    validate_manifest(manifest, reference, production_data, verify_images=False)

    seen, origin = (set(), "none") if production is None else seen_identities(client, production, family, reference)
    test_rows = [row for row in manifest["rows"] if row["split"] == "test"]
    rows = [row for row in test_rows if _identity(row) not in seen]
    if not rows:
        raise ValueError("Aucune ligne de test inconnue du modèle de production")
    actual = [row["label"] for row in rows]
    features = prepare_data(reference, production_data)[0] if family == "svm" else None

    def predictions(version):
        if family == "svm":
            return predict_svm(client, version, rows, features, reference)
        return predict_cnn(client, version, rows, reference)

    challenger_predicted = predictions(challenger)
    challenger_scores = score(actual, challenger_predicted)
    production_scores = None
    contested = {}
    if production is not None:
        production_predicted = predictions(production)
        production_scores = score(actual, production_predicted)
        contested = {
            "production_right_challenger_wrong": sum(a == p and a != c for a, p, c in zip(actual, production_predicted, challenger_predicted)),
            "challenger_right_production_wrong": sum(a == c and a != p for a, p, c in zip(actual, production_predicted, challenger_predicted)),
        }
    checks = decide(challenger_scores, production_scores, rows=len(rows), min_rows=min_rows,
                    max_genre_drop=max_genre_drop, min_accuracy=min_accuracy)
    report = {
        "family": family,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "passed" if all(check["passed"] for check in checks) else "failed",
        "challenger": {"name": challenger.name, "version": challenger.version, "run_id": challenger.run_id},
        "production": None if production is None else {
            "name": production.name, "version": production.version, "run_id": production.run_id,
            "seen_rows_origin": origin,
        },
        "evaluation": {
            "rows": len(rows), "locked_test_rows": len(test_rows), "excluded_seen_by_production": len(test_rows) - len(rows),
            "rows_by_source": {source: sum(row["source"] == source for row in rows) for source in ("gtzan", "production")},
        },
        "thresholds": {"min_rows": min_rows, "max_genre_drop": max_genre_drop, "min_accuracy": min_accuracy},
        "challenger_scores": challenger_scores, "production_scores": production_scores,
        "contested": contested, "checks": checks,
    }
    _publish(client, report, output_dir)
    return report


def _markdown(report):
    lines = [
        f"# Validation {report['family'].upper()} : {report['status'].upper()}",
        "",
        f"- Challenger : `{report['challenger']['name']}` v{report['challenger']['version']}",
        "- Production : " + ("aucune" if report["production"] is None else
                             f"`{report['production']['name']}` v{report['production']['version']}"
                             f" (partitions : {report['production']['seen_rows_origin']})"),
        f"- Lignes évaluées : {report['evaluation']['rows']} sur {report['evaluation']['locked_test_rows']} de test"
        f" ({report['evaluation']['excluded_seen_by_production']} déjà vues par la production)",
        f"- Sources : {report['evaluation']['rows_by_source']}",
        "", "| Critère | Résultat | Détail |", "| --- | --- | --- |",
    ]
    lines += [f"| {c['name']} | {'OK' if c['passed'] else 'ÉCHEC'} | {c['detail']} |" for c in report["checks"]]
    if report["contested"]:
        lines += ["", f"Désaccords : {report['contested']}"]
    challenger, production = report["challenger_scores"], report["production_scores"]
    lines += ["", f"F1 macro : challenger {challenger['f1_macro']:.3f}"
              + ("" if production is None else f" / production {production['f1_macro']:.3f}"),
              "", "## Par genre (informatif)", "",
              "| Genre | Recall chall. | Recall prod. | Precision chall. | Precision prod. |",
              "| --- | --- | --- | --- | --- |"]
    for genre, recall in challenger["recall_by_genre"].items():
        prod_recall = "-" if production is None else f"{production['recall_by_genre'].get(genre, 0):.3f}"
        prod_precision = "-" if production is None else f"{production['precision_by_genre'].get(genre, 0):.3f}"
        lines.append(f"| {genre} | {recall:.3f} | {prod_recall} | "
                     f"{challenger['precision_by_genre'][genre]:.3f} | {prod_precision} |")
    for title, scores in (("challenger", challenger), ("production", production)):
        if scores is None:
            continue
        matrix = scores["confusion_matrix"]
        lines += ["", f"## Matrice de confusion {title} (lignes = réel, colonnes = prédit)", "",
                  "| | " + " | ".join(matrix["labels"]) + " |", "| --- |" + " --- |" * len(matrix["labels"])]
        lines += [f"| {label} | " + " | ".join(str(v) for v in values) + " |"
                  for label, values in zip(matrix["labels"], matrix["rows_actual_columns_predicted"])]
    return "\n".join(lines) + "\n"


def _publish(client, report, output_dir):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    stem = f"validation_report_{report['family']}"
    (output / f"{stem}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / f"{stem}.md").write_text(_markdown(report), encoding="utf-8")
    mlflow.set_experiment("model_validation")
    with mlflow.start_run(run_name=f"validate_{report['family']}") as run:
        for prefix, scores in (("challenger", report["challenger_scores"]), ("production", report["production_scores"])):
            if scores:
                mlflow.log_metrics({f"{prefix}_accuracy": scores["accuracy"], f"{prefix}_f1_weighted": scores["f1_weighted"],
                                     f"{prefix}_f1_macro": scores["f1_macro"]})
        mlflow.log_metric("evaluation_rows", report["evaluation"]["rows"])
        mlflow.log_dict(report, "validation_report.json")
        mlflow.set_tag("status", report["status"])
        report["validation_run_id"] = run.info.run_id
    challenger = report["challenger"]
    client.set_model_version_tag(challenger["name"], challenger["version"], "validation_status", report["status"])
    client.set_model_version_tag(challenger["name"], challenger["version"], "validation_run_id", run.info.run_id)
    (output / f"{stem}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=sorted(FAMILIES), required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--min-rows", type=int, default=100)
    parser.add_argument("--max-genre-drop", type=float, default=0.10)
    parser.add_argument("--min-accuracy", type=float, default=0.5, help="Seulement sans modèle en production")
    args = parser.parse_args()
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    report = validate(
        MlflowClient(), args.family, output_dir=args.output_dir, min_rows=args.min_rows,
        max_genre_drop=args.max_genre_drop, min_accuracy=args.min_accuracy,
    )
    print(_markdown(report))
    print(json.dumps({"status": report["status"]}))


if __name__ == "__main__":
    main()
