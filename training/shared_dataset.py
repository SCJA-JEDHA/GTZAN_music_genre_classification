"""Prepare and validate the dataset shared by the feature and image models."""

import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
from botocore.config import Config
from botocore.exceptions import ClientError
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split


NB_THREADS = 10  # Nombre d'images téléchargées en même temps


@lru_cache(maxsize=1)
def _s3_client():
    """Une seule connexion S3, réutilisée pour toutes les images."""
    return boto3.client("s3", config=Config(max_pool_connections=NB_THREADS))


def _read_bytes(location):
    if location.startswith("s3://"):
        from training.svm.train_model_features import _s3_object

        bucket, key = _s3_object(location)
        try:
            return _s3_client().get_object(Bucket=bucket, Key=key)["Body"].read()
        except ClientError as exc:
            if exc.response["Error"]["Code"] in {"NoSuchKey", "404", "NotFound"}:
                raise FileNotFoundError(location) from exc
            raise
    return Path(location).read_bytes()


def _load_shared_manifest(location):
    if location.startswith("s3://"):
        from training.svm.train_model_features import _s3_object

        bucket, key = _s3_object(location)
        return json.loads(boto3.client("s3").get_object(Bucket=bucket, Key=key)["Body"].read())
    with open(location, encoding="utf-8") as file:
        return json.load(file)


def _image_hash(location):
    content = _read_bytes(location)
    try:
        with Image.open(io.BytesIO(content)) as image:
            image.load()
            if image.size != (256, 128):
                raise ValueError(f"Dimensions incorrectes pour {location} : {image.size}")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Image illisible : {location}") from exc
    return hashlib.sha256(content).hexdigest()


def _feature_rows(reference, production):
    from training.svm.train_model_features import prepare_data

    features, labels, _ = prepare_data(reference, production)
    if reference["filename"].duplicated().any():
        raise ValueError("filename GTZAN dupliqué")
    columns = features.columns.tolist()
    rows = []
    for index in range(len(features)):
        label = labels.iloc[index]
        if isinstance(label, np.generic):
            label = label.item()
        payload = {"feature_columns": columns, "features": features.iloc[index].to_numpy(dtype=float).tolist(), "label": label}
        revision = hashlib.sha256(json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False,
        ).encode("utf-8")).hexdigest()
        if index < len(reference):
            identity = {"source": "gtzan", "filename": str(reference.iloc[index]["filename"])}
            source_row = index
        else:
            source_row = index - len(reference)
            identity = {
                "source": "production", "track_id": str(production.iloc[source_row]["track_id"]),
                "session_id": str(production.iloc[source_row]["session_id"]),
            }
        rows.append({
            **identity, "source_row": source_row, "combined_row": index,
            "label": label, "revision_sha256": revision,
        })
    return columns, rows


def _catalog_lookup(catalog, identity, required):
    missing = required - set(catalog.columns)
    if missing:
        raise ValueError(f"Colonnes du catalogue images manquantes : {sorted(missing)}")
    if catalog[identity].isna().any() or catalog[identity].astype(str).str.strip().eq("").any():
        raise ValueError(f"Identifiant image manquant : {identity}")
    if catalog[identity].duplicated().any():
        raise ValueError(f"Identifiant image dupliqué : {identity}")
    return {str(row[identity]): row for _, row in catalog.iterrows()}


def _location(value, base):
    if pd.isna(value) or not str(value).strip():
        raise FileNotFoundError("chemin image absent")
    value = str(value).strip()
    if value.startswith("s3://") or Path(value).is_absolute():
        return value
    if base.startswith("s3://"):
        return base.rstrip("/") + "/" + value.lstrip("/")
    return str((Path(base) / value).resolve())


def prepare_manifest(reference, production, gtzan_images, production_images, *, gtzan_base, production_base,
                     test_size=0.2, validation_size=0.2, random_state=42, previous_manifest=None):
    columns, rows = _feature_rows(reference, production)
    gtzan = _catalog_lookup(gtzan_images, "filename", {"filename", "label", "harmo_path", "percu_path"})
    prod = _catalog_lookup(production_images, "track_id", {
        "track_id", "session_id", "label", "dedup_status", "harmo_key", "percu_key",
    })

    def ajouter_images(row):
        is_gtzan = row["source"] == "gtzan"
        image = (gtzan if is_gtzan else prod).get(row["filename"] if is_gtzan else row["track_id"])
        if image is None:
            row.update(split="excluded", exclusion_reason="catalogue images : morceau absent")
            return
        for field in (["label"] if is_gtzan else ["label", "session_id", "dedup_status"]):
            expected = row[field] if field != "dedup_status" else production.iloc[row["source_row"]][field]
            if pd.isna(image[field]) or str(image[field]) != str(expected):
                raise ValueError(f"Métadonnées images incohérentes : {row['source']} {row['source_row']} {field}")
        try:
            locations = {
                kind: _location(image[f"{kind}_{'path' if is_gtzan else 'key'}"], gtzan_base if is_gtzan else production_base)
                for kind in ("harmo", "percu")
            }
            hashes = {kind: _image_hash(location) for kind, location in locations.items()}
        except (FileNotFoundError, ValueError) as exc:
            row.update(split="excluded", exclusion_reason=f"image indisponible ou invalide : {exc}")
            return
        row["images"] = {kind: {"location": locations[kind], "sha256": hashes[kind]} for kind in locations}

    # Les images sont vérifiées 10 morceaux à la fois ; list() fait remonter les erreurs
    _s3_client()  # Créé avant les threads
    with ThreadPoolExecutor(NB_THREADS) as pool:
        list(pool.map(ajouter_images, rows))

    included = [row for row in rows if "split" not in row]
    indices = [row["combined_row"] for row in included]
    labels = [row["label"] for row in included]
    if set(labels) != set(reference["label"]):
        raise ValueError("Au moins un genre GTZAN n'a aucune paire d'images utilisable")
    if previous_manifest is None:
        train_val, test = train_test_split(indices, test_size=test_size, random_state=random_state, stratify=labels)
        train, validation = train_test_split(
            train_val, test_size=validation_size, random_state=random_state,
            stratify=[rows[index]["label"] for index in train_val],
        )
        for split, indices in (("train", train), ("validation", validation), ("test", test)):
            for index in indices:
                rows[index]["split"] = split
                rows[index]["split_origin"] = "new"
    else:
        _assign_with_history(rows, included, previous_manifest, test_size, validation_size, random_state)
    return {
        "schema_version": 2, "feature_columns": columns, "test_size": test_size,
        "validation_size_of_train": validation_size, "random_state": random_state, "rows": rows,
    }


def _identity(row):
    return f"gtzan:{row['filename']}" if row["source"] == "gtzan" else f"production:{row['track_id']}"


def _hash_split(identity, test_size, validation_size, random_state):
    """Deterministic split: a track always lands in the same partition for a given seed."""
    digest = hashlib.sha256(f"{random_state}:{identity}".encode("utf-8")).digest()
    draw = int.from_bytes(digest[:8], "big") / 2**64
    if draw < test_size:
        return "test"
    if draw < test_size + (1 - test_size) * validation_size:
        return "validation"
    return "train"


def _assign_with_history(rows, included, previous_manifest, test_size, validation_size, random_state):
    """Keep every previous partition; only new tracks are assigned, so old test data never leaks into train."""
    if previous_manifest.get("schema_version") != 2:
        raise ValueError("Version du manifeste précédent incompatible")
    previous = {}
    for row in previous_manifest["rows"]:
        if row.get("split") in {"train", "validation", "test"}:
            previous[_identity(row)] = row["split"]
    content_split = {}
    new_rows = []
    for row in included:
        split = previous.get(_identity(row))
        if split is None:
            new_rows.append(row)
            continue
        row["split"], row["split_origin"] = split, "inherited"
        content = (row["images"]["harmo"]["sha256"], row["images"]["percu"]["sha256"])
        content_split.setdefault(content, split)
    priority = {"test": 0, "validation": 1, "train": 2}
    pending = {}
    for row in new_rows:
        split = _hash_split(_identity(row), test_size, validation_size, random_state)
        content = (row["images"]["harmo"]["sha256"], row["images"]["percu"]["sha256"])
        pending[content] = min(pending.get(content, split), split, key=priority.get)
    for row in new_rows:
        content = (row["images"]["harmo"]["sha256"], row["images"]["percu"]["sha256"])
        # an identical image pair must stay in the same partition as its existing copy
        row["split"] = content_split.get(content, pending[content])
        row["split_origin"] = "new"


def check_no_leakage(manifest, previous_manifest):
    """Raise if a track that was in test or validation is now in another partition."""
    current = {_identity(row): row["split"] for row in manifest["rows"]}
    for row in previous_manifest["rows"]:
        before = row.get("split")
        after = current.get(_identity(row))
        if before in {"test", "validation"} and after not in {None, "excluded", before}:
            raise ValueError(f"Fuite : {_identity(row)} était en {before}, maintenant en {after}")


def validate_manifest(manifest, reference, production, *, verify_images=True):
    columns, expected_rows = _feature_rows(reference, production)
    if manifest.get("schema_version") != 2 or manifest.get("feature_columns") != columns:
        raise ValueError("Version ou colonnes du manifeste incompatibles")
    rows = manifest.get("rows")
    if not isinstance(rows, list) or len(rows) != len(expected_rows):
        raise ValueError("Nombre de lignes du manifeste incompatible")
    images_a_verifier = []
    for expected, row in zip(expected_rows, rows):
        if any(row.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Données ou identité modifiées : ligne {expected['combined_row']}")
        if row.get("split") not in {"train", "validation", "test", "excluded"}:
            raise ValueError(f"Partition invalide : ligne {expected['combined_row']}")
        if row["split"] == "excluded":
            if not row.get("exclusion_reason"):
                raise ValueError("Exclusion sans motif")
            continue
        for kind in ("harmo", "percu"):
            image = row.get("images", {}).get(kind, {})
            if not image.get("location") or not image.get("sha256"):
                raise ValueError(f"Image {kind} absente du manifeste")
            images_a_verifier.append(image)
    if verify_images:
        _s3_client()  # Créé avant les threads
        with ThreadPoolExecutor(NB_THREADS) as pool:
            hashes = pool.map(lambda image: _image_hash(image["location"]), images_a_verifier)
            for image, empreinte in zip(images_a_verifier, hashes):
                if empreinte != image["sha256"]:
                    raise ValueError(f"Image modifiée : {image['location']}")
    for split in ("train", "validation", "test"):
        if {row["label"] for row in rows if row["split"] == split} != set(reference["label"]):
            raise ValueError(f"Partition vide ou genres manquants : {split}")