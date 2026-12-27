"""Dénombre les morceaux de production utilisés ou disponibles pour un réentraînement (lecture seule)."""

import argparse
import io
import json
from collections import Counter

import boto3
import pandas as pd

from musicai_production_etl import LATEST_KEY, PRODUCTION_PREFIX, STATE_PREFIX, _objects, _read_json

PARTITIONS_KEY = PRODUCTION_PREFIX + "partitions/latest.json"
SPLITS = ("train", "validation", "test")


def _catalog(s3, bucket):
    latest = _read_json(s3, bucket, LATEST_KEY)
    if latest is None:
        return pd.DataFrame(columns=["track_id", "label"])
    body = s3.get_object(Bucket=bucket, Key=latest["images"])["Body"].read()
    return pd.read_csv(io.BytesIO(body), dtype=str)[["track_id", "label"]]


def _pending_reviews(s3, bucket):
    statuses = Counter()
    for obj in _objects(s3, bucket, STATE_PREFIX):
        state = _read_json(s3, bucket, obj["Key"])
        if state is not None:
            statuses[state["status"]] += 1
    return {"pending": statuses["pending"], "duplicate": statuses["duplicate"]}


def build_report(s3, bucket):
    catalog = _catalog(s3, bucket)
    manifest = _read_json(s3, bucket, PARTITIONS_KEY)
    rows = [] if manifest is None else [row for row in manifest["rows"] if row.get("split") in SPLITS]
    production = [row for row in rows if row["source"] == "production"]
    used = {row["track_id"] for row in production}
    candidates = catalog[~catalog["track_id"].isin(used)]
    return {
        "catalog_tracks": len(catalog),
        "catalog_by_genre": catalog["label"].value_counts().sort_index().to_dict(),
        "manifest_found": manifest is not None,
        "manifest_rows": len(rows),
        "gtzan_rows": len(rows) - len(production),
        "production_rows": len(production),
        "production_new_in_last_manifest": sum(row.get("split_origin") == "new" for row in production),
        "production_by_split": {split: sum(row["split"] == split for row in production) for split in SPLITS},
        "production_by_genre": dict(sorted(Counter(row["label"] for row in production).items())),
        "candidates_for_next_retraining": len(candidates),
        "candidates_by_genre": candidates["label"].value_counts().sort_index().to_dict(),
        "reviews": _pending_reviews(s3, bucket),
    }


def format_report(report):
    lines = [
        f"Catalogue de production : {report['catalog_tracks']} morceaux validés",
        "Dernier manifeste de partitions : "
        + (f"{report['manifest_rows']} lignes dont {report['gtzan_rows']} GTZAN et "
           f"{report['production_rows']} production" if report["manifest_found"] else "aucun (pas encore de réentraînement)"),
        f"Morceaux de production nouveaux dans le dernier réentraînement : {report['production_new_in_last_manifest']}",
        f"Production par partition : {report['production_by_split']}",
        f"Production par genre : {report['production_by_genre']}",
        f"Candidats pour le prochain réentraînement : {report['candidates_for_next_retraining']}",
        f"Candidats par genre : {report['candidates_by_genre']}",
        f"Doublons suspects : {report['reviews']['pending']} en attente de revue, {report['reviews']['duplicate']} exclus",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bucket", required=True)
    args = parser.parse_args()
    report = build_report(boto3.client("s3"), args.bucket)
    print(format_report(report))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
