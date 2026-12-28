"""Catalogue de production séparé, avec mise en attente des doublons suspects."""

import base64
import hashlib
import io
import json
import logging
import os
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from botocore.exceptions import ClientError

SOURCE_PREFIX = "MUSIC_USER/committed/"
GTZAN_PREFIX = "music-database/gtzan-dataset-music-genre-classification/Data/genres_original/"
GTZAN_EXCLUDED_ETAGS = {
    f'{GTZAN_PREFIX}jazz/jazz.00054.wav': '"320218e302b1807c70cb7f6d660409f4"',
}
PRODUCTION_PREFIX = "MUSIC_PROD/"
STATE_PREFIX = PRODUCTION_PREFIX + "state/"
DECISION_PREFIX = PRODUCTION_PREFIX + "review/"
FINGERPRINT_PREFIX = PRODUCTION_PREFIX + "fingerprints/"
LATEST_KEY = PRODUCTION_PREFIX + "latest.json"
AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg"}
FINGERPRINT_WORKERS = 8


def _objects(s3, bucket, prefix):
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        yield from page.get("Contents", [])


def _read_json(s3, bucket, key):
    try:
        body = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
    except ClientError as exc:
        if exc.response["Error"]["Code"] in ("404", "NoSuchKey"):
            return None
        raise
    return json.loads(body)


def _write_json(s3, bucket, key, value):
    s3.put_object(Bucket=bucket, Key=key, Body=json.dumps(value), ContentType="application/json")


def _source_records(s3, bucket):
    records = []
    for obj in _objects(s3, bucket, SOURCE_PREFIX):
        if not obj["Key"].endswith(".json"):
            continue
        marker = _read_json(s3, bucket, obj["Key"])
        if marker is None:
            raise RuntimeError(f"Marqueur disparu pendant la lecture : {obj['Key']}")
        if "original" not in marker:
            print(f"Ancien marqueur sans original complet, ignoré : {obj['Key']}")
            continue
        track_id = str(uuid.UUID(marker["track_id"]))
        original = marker["original"]
        if obj["Key"] != f"{SOURCE_PREFIX}{track_id}.json":
            raise ValueError(f"Marqueur incohérent : {obj['Key']}")
        if not original.startswith(f"MUSIC_USER/originals/{track_id}.") or Path(original).suffix.lower() not in AUDIO_EXTENSIONS:
            raise ValueError(f"Chemin audio original invalide pour {track_id}")
        expected_features = f"MUSIC_USER/features/features_track_{track_id}.csv"
        if marker["features"] != expected_features:
            raise ValueError(f"Chemin features invalide pour {track_id}")
        info = s3.head_object(Bucket=bucket, Key=original)
        records.append({**marker, "track_id": track_id, "etag": info["ETag"]})
    return sorted(records, key=lambda record: record["track_id"])


def _references(s3, bucket, records):
    references = []
    for obj in _objects(s3, bucket, GTZAN_PREFIX):
        key = obj["Key"]
        if Path(key).suffix.lower() not in AUDIO_EXTENSIONS:
            continue
        if GTZAN_EXCLUDED_ETAGS.get(key) == obj["ETag"]:
            logging.getLogger(__name__).warning(
                "Référence GTZAN exclue car illisible : %s (ETag %s) ; risque de doublons non détectés",
                key, obj["ETag"],
            )
            continue
        references.append({"key": key, "etag": obj["ETag"], "kind": "gtzan"})
    if not references:
        raise ValueError(f"Aucun audio GTZAN trouvé sous {GTZAN_PREFIX}")
    references.extend({
        "key": record["original"], "etag": record["etag"],
        "kind": "production", "track_id": record["track_id"],
    } for record in records)
    return sorted(references, key=lambda ref: ref["key"])


def _download(s3, bucket, key, directory, name):
    path = Path(directory) / f"{name}{Path(key).suffix.lower()}"
    s3.download_file(bucket, key, str(path))
    return path


def _cached_fingerprint(s3, bucket, reference, directory, path=None, memo=None):
    from musicai_fingerprint import fingerprint_file, fingerprint_version

    version = fingerprint_version(os.getenv("FPCALC_PATH", "fpcalc"))
    cache_id = hashlib.sha256(
        f"{version}\n{reference['key']}\n{reference['etag']}".encode("utf-8")
    ).hexdigest()
    cache_key = f"{FINGERPRINT_PREFIX}{cache_id}.json"
    if memo is not None and cache_key in memo:
        return memo[cache_key]
    cached = _read_json(s3, bucket, cache_key)
    if cached is not None:
        if cached["version"] != version or cached["key"] != reference["key"] or cached["etag"] != reference["etag"]:
            raise ValueError(f"Empreinte incohérente : {cache_key}")
        if cached.get("diagnostics"):
            logging.getLogger(__name__).warning(
                "Empreinte avec erreurs de décodage pour %s : %s ; risque de doublons non détectés",
                reference["key"], cached["diagnostics"],
            )
        fingerprint = np.asarray(cached["fingerprint"], dtype=np.uint32)
        if memo is not None:
            memo[cache_key] = fingerprint
        return fingerprint
    source = path or _download(
        s3, bucket, reference["key"], directory, f"fingerprint-source-{uuid.uuid4().hex}",
    )
    diagnostics = []
    try:
        fingerprint = fingerprint_file(source, diagnostics=diagnostics)
    except (RuntimeError, ValueError):
        logging.getLogger(__name__).error("Échec du calcul d'empreinte pour la clé S3 %s", reference["key"])
        raise
    _write_json(s3, bucket, cache_key, {
        "version": version, "key": reference["key"],
        "etag": reference["etag"], "fingerprint": fingerprint.tolist(), "diagnostics": diagnostics,
    })
    if diagnostics:
        logging.getLogger(__name__).warning(
            "Empreinte avec erreurs de décodage pour %s : %s ; risque de doublons non détectés",
            reference["key"], diagnostics,
        )
    if memo is not None:
        memo[cache_key] = fingerprint
    return fingerprint


def _matches(s3, bucket, record, references, directory, query_path, memo=None):
    from musicai_fingerprint import _candidate_offsets, find_common_passage

    query = {"key": record["original"], "etag": record["etag"]}
    query_fp = _cached_fingerprint(s3, bucket, query, directory, query_path, memo)
    others = [ref for ref in references if ref["key"] != record["original"]]
    if memo is not None:
        with ThreadPoolExecutor(max_workers=FINGERPRINT_WORKERS) as pool:
            list(pool.map(lambda ref: _cached_fingerprint(s3, bucket, ref, directory, memo=memo), others))
    matches = []
    for ref in others:
        ref_fp = _cached_fingerprint(s3, bucket, ref, directory, memo=memo)
        if not _candidate_offsets(ref_fp, query_fp):
            continue
        ref_path = _download(s3, bucket, ref["key"], directory, "candidate")
        match = find_common_passage(ref_path, ref_fp, query_path, query_fp)
        if match:
            matches.append({"key": ref["key"], "kind": ref["kind"], **match})
    return matches


def _build_record(s3, bucket, record, original_path, status, run_id):
    from audio_pipeline import (
        calcul_image_pour_CNN, compute_features, load_and_validate_audio,
        preprocess_and_extract_segment, validate_audio_duration,
    )

    source = s3.get_object(Bucket=bucket, Key=record["features"])
    metadata = pd.read_csv(io.BytesIO(source["Body"].read()))
    if len(metadata) != 1 or str(metadata.iloc[0]["track_id"]) != record["track_id"]:
        raise ValueError(f"Métadonnées invalides pour {record['track_id']}")
    row = metadata.iloc[0]
    for column in ("session_id", "label"):
        if column not in metadata or pd.isna(row[column]) or not str(row[column]).strip():
            raise ValueError(f"{column} manquant pour {record['track_id']}")

    import librosa

    audio, rate = load_and_validate_audio(str(original_path), min_duration=45)
    trimmed, _ = librosa.effects.trim(audio)
    validate_audio_duration(trimmed, rate, min_duration=45)
    segment, rate = preprocess_and_extract_segment(audio, rate)
    feature_df = compute_features(segment, rate, filename=f"{record['track_id']}.wav")
    feature_df["label"] = row["label"]
    feature_df["track_id"] = record["track_id"]
    feature_df["session_id"] = str(row["session_id"])
    feature_df["dedup_status"] = status
    feature_df["etl_run_id"] = run_id
    payload, _ = calcul_image_pour_CNN(segment, rate)
    image_keys = {}
    for kind in ("harmo", "percu"):
        key = f"{PRODUCTION_PREFIX}images/files/{record['track_id']}_{kind}.png"
        s3.put_object(Bucket=bucket, Key=key, Body=base64.b64decode(payload[f"{kind}_file"]), ContentType="image/png")
        image_keys[kind] = key
    feature_key = f"{PRODUCTION_PREFIX}features/records/{record['track_id']}.csv"
    s3.put_object(Bucket=bucket, Key=feature_key, Body=feature_df.to_csv(index=False), ContentType="text/csv")
    return {
        "status": status, "track_id": record["track_id"], "session_id": str(row["session_id"]),
        "label": row["label"], "original": record["original"], "original_etag": record["etag"],
        "feature_key": feature_key, "image_keys": image_keys, "etl_run_id": run_id,
    }


def _publish_catalogs(s3, bucket):
    states = []
    for obj in _objects(s3, bucket, STATE_PREFIX):
        state = _read_json(s3, bucket, obj["Key"])
        if state is None:
            raise RuntimeError(f"État disparu pendant la lecture : {obj['Key']}")
        if state["status"] in ("clear", "reviewed_distinct"):
            states.append(state)
    states.sort(key=lambda state: state["track_id"])
    state_hash = hashlib.sha256(json.dumps(states, sort_keys=True).encode("utf-8")).hexdigest()
    latest = _read_json(s3, bucket, LATEST_KEY)
    if latest and latest["state_hash"] == state_hash:
        return
    if not states:
        print("Aucun morceau validé pour le catalogue de production")
        return
    features = []
    images = []
    for state in states:
        obj = s3.get_object(Bucket=bucket, Key=state["feature_key"])
        features.append(pd.read_csv(io.BytesIO(obj["Body"].read())))
        images.append({
            "track_id": state["track_id"], "session_id": state["session_id"], "label": state["label"],
            "dedup_status": state["status"], "etl_run_id": state["etl_run_id"],
            "harmo_key": state["image_keys"]["harmo"], "percu_key": state["image_keys"]["percu"],
        })
    snapshot = str(uuid.uuid4())
    feature_key = f"{PRODUCTION_PREFIX}features/catalogs/{snapshot}.csv"
    image_key = f"{PRODUCTION_PREFIX}images/catalogs/{snapshot}.csv"
    s3.put_object(Bucket=bucket, Key=feature_key, Body=pd.concat(features, ignore_index=True).to_csv(index=False))
    s3.put_object(Bucket=bucket, Key=image_key, Body=pd.DataFrame(images).to_csv(index=False))
    _write_json(s3, bucket, LATEST_KEY, {
        "snapshot_id": snapshot, "state_hash": state_hash, "features": feature_key, "images": image_key,
    })


def run(s3, bucket, run_id):
    if not bucket:
        raise ValueError("AWS_BUCKET doit être renseigné pour l'ETL de production")
    records = _source_records(s3, bucket)
    if not records:
        print("Aucun original complet disponible pour l'ETL de production")
        return
    states = {record["track_id"]: _read_json(s3, bucket, f"{STATE_PREFIX}{record['track_id']}.json") for record in records}
    for record in records:
        state = states[record["track_id"]]
        if state and state["original_etag"] != record["etag"]:
            raise ValueError(f"Original modifié après traitement : {record['track_id']}")
    needs_check = any(state is None for state in states.values())
    references = _references(s3, bucket, records) if needs_check else []
    memo = {}
    with tempfile.TemporaryDirectory(prefix="musicai_prod_") as directory:
        for record in records:
            track_id = record["track_id"]
            state = states[track_id]
            if state and state["status"] in ("clear", "reviewed_distinct", "duplicate"):
                continue
            query_path = _download(s3, bucket, record["original"], directory, "query")
            if state is None:
                matches = _matches(s3, bucket, record, references, directory, query_path, memo)
                if matches:
                    state = {
                        "status": "pending", "track_id": track_id, "original": record["original"],
                        "original_etag": record["etag"], "matches": matches, "review_id": str(uuid.uuid4()),
                    }
                    _write_json(s3, bucket, f"{STATE_PREFIX}{track_id}.json", state)
                    print(f"Doublon suspect en attente de vérification : {track_id}")
                    continue
                status = "clear"
            else:
                if state["status"] != "pending":
                    raise ValueError(f"Statut de production inconnu : {state['status']}")
                decision = _read_json(s3, bucket, f"{DECISION_PREFIX}{track_id}.json")
                if decision is None:
                    print(f"Vérification manuelle en attente : {track_id}")
                    continue
                if decision["review_id"] != state["review_id"]:
                    raise ValueError(f"Décision obsolète pour {track_id}")
                if decision["decision"] == "duplicate":
                    _write_json(s3, bucket, f"{STATE_PREFIX}{track_id}.json", {**state, "status": "duplicate"})
                    continue
                if decision["decision"] != "distinct":
                    raise ValueError(f"Décision inconnue pour {track_id}")
                status = "reviewed_distinct"
            result = _build_record(s3, bucket, record, query_path, status, run_id)
            _write_json(s3, bucket, f"{STATE_PREFIX}{track_id}.json", result)
    _publish_catalogs(s3, bucket)
