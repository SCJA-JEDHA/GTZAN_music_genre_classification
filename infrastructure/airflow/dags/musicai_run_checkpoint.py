"""État durable des dernières entrées traitées par les DAGs MusicAI."""

import json
import re

from botocore.exceptions import ClientError


def read_checkpoint(s3, bucket, key):
    try:
        body = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
    except ClientError as exc:
        if exc.response["Error"]["Code"] in ("404", "NoSuchKey"):
            return None
        raise
    checkpoint = json.loads(body)
    if not isinstance(checkpoint, dict) or checkpoint.get("status") not in ("in_progress", "success"):
        raise ValueError(f"État du dernier traitement invalide : {key}")
    signature = checkpoint.get("signature")
    if not isinstance(signature, str) or not re.fullmatch(r"[0-9a-f]{64}", signature):
        raise ValueError(f"Signature du dernier traitement invalide : {key}")
    return checkpoint


def write_checkpoint(s3, bucket, key, status, signature):
    if status not in ("in_progress", "success") or not isinstance(signature, str) or not re.fullmatch(
        r"[0-9a-f]{64}", signature
    ):
        raise ValueError(f"État ou signature du traitement invalide : {key}")
    s3.put_object(
        Bucket=bucket, Key=key,
        Body=json.dumps({"status": status, "signature": signature}),
        ContentType="application/json",
    )
