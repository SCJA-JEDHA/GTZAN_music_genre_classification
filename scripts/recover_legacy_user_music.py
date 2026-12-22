"""Recover legacy user segments for the ETL. Dry-run unless --apply is supplied."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
from typing import Any
import uuid

import boto3
from botocore.exceptions import ClientError
from dotenv import load_dotenv
import numpy as np
import pandas as pd

from apps.frontend.musicai_catalog import (
    FEATURE_COLUMNS, FEATURES_USER_PREFIX, INGESTION_COMMIT_PREFIX, LIST_GENRES,
    MUSIC_FILES_PREFIX, SPECTRO_CSV_PREFIX, SPECTRO_USER_PREFIX,
)


@dataclass(frozen=True)
class Source:
    key: str
    etag: str


@dataclass
class Recovery:
    track_id: str
    row: pd.Series
    sources: list[dict[str, Any]]
    assets: dict[str, Source]
    label_override: str | None


def _objects(s3: Any, bucket: str, prefix: str) -> dict[str, Source]:
    return {
        obj["Key"]: Source(obj["Key"], obj["ETag"])
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix)
        for obj in page.get("Contents", [])
    }


def _read_source(s3: Any, bucket: str, source: Source) -> bytes:
    return s3.get_object(Bucket=bucket, Key=source.key, IfMatch=source.etag)["Body"].read()


def plan_recovery(
    s3: Any, bucket: str, overrides: dict[str, str] | None = None,
) -> tuple[list[Recovery], list[dict[str, str]]]:
    overrides = overrides or {}
    if any(label not in LIST_GENRES for label in overrides.values()):
        raise ValueError("Genre de remplacement invalide")
    assets = {**_objects(s3, bucket, MUSIC_FILES_PREFIX), **_objects(s3, bucket, SPECTRO_USER_PREFIX)}
    grouped = defaultdict(list)
    blocked = []
    for key, source in sorted(_objects(s3, bucket, FEATURES_USER_PREFIX).items()):
        if not re.fullmatch(re.escape(FEATURES_USER_PREFIX) + r"features_[0-9a-f-]{36}\.csv", key):
            continue
        frame = pd.read_csv(io.BytesIO(_read_source(s3, bucket, source)))
        required = {"filename", "genre_user", "length", *FEATURE_COLUMNS}
        if not required.issubset(frame.columns):
            raise ValueError(f"Colonnes historiques manquantes : {key}: {sorted(required - set(frame.columns))}")
        for index, row in frame.iterrows():
            filename = row["filename"]
            if not isinstance(filename, str) or PurePosixPath(filename).name != filename or "\\" in filename:
                blocked.append({"source": key, "reason": f"Nom de fichier invalide, ligne {index}"})
                continue
            audio_key = MUSIC_FILES_PREFIX + str(PurePosixPath(filename).with_suffix(".wav"))
            grouped[audio_key].append((source, int(index), row))
    unknown = set(overrides) - set(grouped)
    if unknown:
        raise ValueError(f"Remplacement sans morceau historique correspondant : {sorted(unknown)}")
    planned = []
    for audio_key, rows in sorted(grouped.items()):
        try:
            signatures = set()
            normalized = []
            for source, index, row in rows:
                row = row.copy()
                row["genre_user"] = overrides.get(audio_key, str(row["genre_user"]).strip().casefold())
                if row["genre_user"] not in LIST_GENRES:
                    raise ValueError("Genre utilisateur absent ou invalide")
                numeric = pd.to_numeric(row[["length", *FEATURE_COLUMNS]], errors="raise").to_numpy(dtype=float)
                if not np.isfinite(numeric).all():
                    raise ValueError("Features absentes ou non finies")
                row[["length", *FEATURE_COLUMNS]] = numeric
                signatures.add(json.dumps([row["genre_user"], *numeric.tolist()], allow_nan=False))
                normalized.append((source, index, row))
            if len(signatures) != 1:
                raise ValueError("Genres ou features contradictoires entre anciens CSV")
            stem = PurePosixPath(audio_key).stem
            expected = {
                "audio": audio_key,
                "harmo": f"{SPECTRO_USER_PREFIX}{stem}_harmo.png",
                "percu": f"{SPECTRO_USER_PREFIX}{stem}_percu.png",
                "disp": f"{SPECTRO_USER_PREFIX}{stem}_spectrog_affichage.png",
            }
            missing = [key for kind, key in expected.items() if kind != "disp" and key not in assets]
            if missing:
                raise ValueError(f"Audio ou images CNN manquants : {missing}")
            track_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"musicai-legacy-v1:s3://{bucket}/{audio_key}"))
            source_rows = [
                {"key": source.key, "etag": source.etag, "row": index}
                for source, index, _ in normalized
            ]
            planned.append(Recovery(
                track_id, normalized[0][2], source_rows,
                {kind: assets[key] for kind, key in expected.items() if key in assets},
                overrides.get(audio_key),
            ))
        except (ValueError, TypeError) as exc:
            blocked.append({"source": audio_key, "reason": str(exc)})
    return planned, blocked


def _display_png(audio: bytes) -> bytes:
    import librosa
    import librosa.display
    from matplotlib.figure import Figure
    import soundfile as sf

    y, rate = sf.read(io.BytesIO(audio), dtype="float32")
    spectrum = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=2048, hop_length=512)), ref=np.max)
    figure = Figure(figsize=(10, 3))
    ax = figure.subplots()
    image = librosa.display.specshow(spectrum, sr=rate, hop_length=512, x_axis="time", y_axis="log", ax=ax)
    figure.colorbar(image, ax=ax, format="%+2.0f dB")
    figure.tight_layout()
    output = io.BytesIO()
    figure.savefig(output, format="png", dpi=100)
    return output.getvalue()


def _put_new(s3: Any, bucket: str, key: str, body: bytes, content_type: str) -> None:
    try:
        s3.put_object(Bucket=bucket, Key=key, Body=body, ContentType=content_type, IfNoneMatch="*")
    except ClientError as exc:
        if exc.response["Error"]["Code"] not in ("PreconditionFailed", "412"):
            raise
        existing = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
        if existing != body:
            raise ValueError(f"Objet different deja present, aucun ecrasement : {key}") from exc


def apply_recovery(s3: Any, bucket: str, recovery: Recovery) -> None:
    import soundfile as sf

    for source in recovery.sources:
        s3.head_object(Bucket=bucket, Key=source["key"], IfMatch=source["etag"])
    bodies = {kind: _read_source(s3, bucket, source) for kind, source in recovery.assets.items()}
    with sf.SoundFile(io.BytesIO(bodies["audio"])) as audio:
        if audio.channels != 1 or audio.samplerate != 22050 or audio.frames != recovery.row["length"]:
            raise ValueError(f"Le segment audio ne correspond pas au format des features : {recovery.assets['audio'].key}")
        if abs(audio.frames / audio.samplerate - 30) > 0.01:
            raise ValueError("La reprise accepte uniquement les anciens segments de 30 secondes")
    if "disp" not in bodies:
        bodies["disp"] = _display_png(bodies["audio"])
    track_id = recovery.track_id
    audio_key = f"{MUSIC_FILES_PREFIX}{track_id}.wav"
    image_keys = {kind: f"{SPECTRO_USER_PREFIX}{track_id}_{kind}.png" for kind in ("harmo", "percu", "disp")}
    metadata = recovery.row.to_dict()
    metadata.update(
        track_id=track_id, filename=f"{track_id}.wav",
        original_name=str(recovery.row["filename"]), label=recovery.row["genre_user"],
        pipeline_version="legacy-recovery-v1", source_type="legacy_segment",
    )
    feature_key = f"{FEATURES_USER_PREFIX}features_track_{track_id}.csv"
    spectro_key = f"{SPECTRO_CSV_PREFIX}spectro_track_{track_id}.csv"
    spectro = {
        **{key: metadata[key] for key in ("track_id", "original_name", "label", "genre_user", "source_type")},
        "filename": f"{track_id}_disp.png", "filename_wav": f"{track_id}.wav",
        "path_wav": audio_key, "path_harmo": image_keys["harmo"],
        "path_percu": image_keys["percu"], "path": image_keys["disp"],
    }
    if "session_id" in metadata:
        spectro["session_id"] = metadata["session_id"]
    outputs = {
        audio_key: bodies["audio"],
        **{image_keys[kind]: bodies[kind] for kind in image_keys},
        feature_key: pd.DataFrame([metadata]).to_csv(index=False).encode("utf-8"),
        spectro_key: pd.DataFrame([spectro]).to_csv(index=False).encode("utf-8"),
    }
    marker = {
        "track_id": track_id, "features": feature_key, "spectro": spectro_key,
        "legacy_recovery": {
            "version": 1, "sources": recovery.sources,
            "assets": {kind: {"key": source.key, "etag": source.etag} for kind, source in recovery.assets.items()},
            "label_override": recovery.label_override,
            "sha256": {key: hashlib.sha256(body).hexdigest() for key, body in outputs.items()},
        },
    }
    marker_key = f"{INGESTION_COMMIT_PREFIX}{track_id}.json"
    try:
        previous = s3.get_object(Bucket=bucket, Key=marker_key)["Body"].read()
    except ClientError as exc:
        if exc.response["Error"]["Code"] not in ("NoSuchKey", "404"):
            raise
    else:
        if json.loads(previous) != marker:
            raise ValueError(f"Marqueur different deja present : {marker_key}")
    for key, body in outputs.items():
        content_type = "audio/wav" if key.endswith(".wav") else "image/png" if key.endswith(".png") else "text/csv"
        _put_new(s3, bucket, key, body, content_type)
    _put_new(s3, bucket, marker_key, json.dumps(marker, sort_keys=True).encode("utf-8"), "application/json")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, help="Fichier local explicite, jamais affiche")
    parser.add_argument("--bucket", help="Par defaut AWS_BUCKET")
    parser.add_argument("--apply", action="store_true", help="Creer les nouvelles entrees S3 sans ecraser les anciennes")
    parser.add_argument("--limit", type=int, help="Limiter le nombre de morceaux appliques pour un essai pilote")
    parser.add_argument("--label-override", action="append", default=[], metavar="AUDIO_KEY=GENRE")
    args = parser.parse_args()
    if args.env_file is not None and not load_dotenv(args.env_file, override=False):
        parser.error("Fichier de variables absent ou vide")
    bucket = args.bucket or os.getenv("AWS_BUCKET")
    if not bucket:
        parser.error("--bucket ou AWS_BUCKET requis")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit doit etre positif")
    overrides = {}
    for value in args.label_override:
        key, separator, label = value.rpartition("=")
        if not separator or key in overrides:
            parser.error("--label-override attend AUDIO_KEY=GENRE, sans doublon")
        overrides[key] = label
    s3 = boto3.client("s3")
    planned, blocked = plan_recovery(s3, bucket, overrides)
    for item in blocked:
        print(json.dumps({"status": "blocked", **item}, ensure_ascii=True))
    selected = planned[:args.limit] if args.limit is not None else planned
    for item in selected:
        print(json.dumps({
            "status": "apply" if args.apply else "dry_run", "track_id": item.track_id,
            "source": item.assets["audio"].key, "genre": item.row["genre_user"],
            "regenerate_display": "disp" not in item.assets,
        }, ensure_ascii=True))
        if args.apply:
            apply_recovery(s3, bucket, item)
    print(json.dumps({"ready": len(planned), "blocked": len(blocked), "applied": len(selected) if args.apply else 0}))
    return 2 if blocked else 0


if __name__ == "__main__":
    raise SystemExit(main())
