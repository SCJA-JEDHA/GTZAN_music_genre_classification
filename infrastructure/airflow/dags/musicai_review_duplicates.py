"""Examiner les doublons suspects et enregistrer une décision de revue."""

import argparse
import json
import uuid
from datetime import datetime, timezone

import boto3

from musicai_production_etl import DECISION_PREFIX, STATE_PREFIX, _objects, _read_json, _write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bucket", required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list")
    decide = commands.add_parser("decide")
    decide.add_argument("--track-id", required=True)
    decide.add_argument("--decision", choices=("duplicate", "distinct"), required=True)
    decide.add_argument("--reviewer", required=True)
    decide.add_argument("--reason", required=True)
    args = parser.parse_args()

    s3 = boto3.client("s3")
    if args.command == "list":
        for obj in _objects(s3, args.bucket, STATE_PREFIX):
            state = _read_json(s3, args.bucket, obj["Key"])
            if state is None:
                raise RuntimeError(f"État disparu : {obj['Key']}")
            if state["status"] == "pending":
                print(json.dumps(state, ensure_ascii=False))
        return
    track_id = str(uuid.UUID(args.track_id))
    if not args.reviewer.strip() or not args.reason.strip():
        raise ValueError("Le nom du réviseur et la justification sont obligatoires")
    state = _read_json(s3, args.bucket, f"{STATE_PREFIX}{track_id}.json")
    if state is None or state["status"] != "pending":
        raise ValueError(f"Aucune revue en attente pour {track_id}")
    decision = {
        "track_id": track_id, "review_id": state["review_id"],
        "decision": args.decision, "reviewer": args.reviewer.strip(),
        "reason": args.reason.strip(), "reviewed_at": datetime.now(timezone.utc).isoformat(),
    }
    _write_json(s3, args.bucket, f"{DECISION_PREFIX}{track_id}.json", decision)
    print(f"Décision enregistrée pour {track_id} ; elle sera appliquée au prochain ETL.")


if __name__ == "__main__":
    main()
