"""Shared S3 layout and published ETL catalogue, without Streamlit dependencies."""

import hashlib
import io
import json
import uuid
from typing import Any

import numpy as np
import pandas as pd
from botocore.exceptions import ClientError


MUSIC_DATABASE_PREFIX = "music-database/gtzan-dataset-music-genre-classification/Data/"
GENRES_PREFIX = MUSIC_DATABASE_PREFIX + "genres_original/"
MUSIC_USER_PREFIX = "MUSIC_USER/"
SPECTRO_USER_PREFIX = MUSIC_USER_PREFIX + "spectrograms/"
FEATURES_USER_PREFIX = MUSIC_USER_PREFIX + "features/"
SPECTRO_CSV_PREFIX = MUSIC_USER_PREFIX + "spectro/"
MUSIC_FILES_PREFIX = MUSIC_USER_PREFIX + "music_files/"
ORIGINAL_MUSIC_PREFIX = MUSIC_USER_PREFIX + "originals/"
INGESTION_COMMIT_PREFIX = MUSIC_USER_PREFIX + "committed/"
OUTPUT_KEY_FEATURES = MUSIC_USER_PREFIX + "output/concatenated_features2.csv"
OUTPUT_KEY_SPECTRO = MUSIC_USER_PREFIX + "output/concatenated_spectro2.csv"
USER_CATALOG_PREFIX = MUSIC_USER_PREFIX + "catalog/"
USER_CATALOG_LATEST_KEY = USER_CATALOG_PREFIX + "latest.json"

LIST_GENRES = [
    "blues", "classical", "country", "disco", "hiphop",
    "jazz", "metal", "pop", "reggae", "rock",
]
FEATURE_COLUMNS = [
    f"{feature}_{stat}"
    for feature in (
        "chroma_stft", "rms", "spectral_centroid", "spectral_bandwidth",
        "rolloff", "zero_crossing_rate", "harmony", "perceptr",
    )
    for stat in ("mean", "var")
] + ["tempo"] + [
    f"mfcc{number}_{stat}" for number in range(1, 21) for stat in ("mean", "var")
]
TRACK_COLUMNS = [
    "track_id", "filename", "original_name", "label",
    "audio_key", "path_harmo", "path_percu", "path",
]


def _read_optional(s3: Any, bucket: str, key: str) -> bytes | None:
    try:
        return s3.get_object(Bucket=bucket, Key=key)["Body"].read()
    except ClientError as exc:
        if exc.response["Error"]["Code"] in ("404", "NoSuchKey"):
            return None
        raise


def _identified_rows(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    if "track_id" not in frame:
        selected = frame.iloc[:0].copy()
        selected["track_id"] = pd.Series(dtype=str)
    else:
        ids = frame["track_id"]
        selected = frame.loc[ids.notna() & ids.astype(str).str.strip().ne("")].copy()
        selected["track_id"] = selected["track_id"].map(lambda value: str(uuid.UUID(str(value))))
    if len(frame) != len(selected):
        print(f"[catalog] {name}: {len(frame) - len(selected)} historique(s) sans track_id conserves hors publication")
    if selected["track_id"].duplicated().any():
        raise ValueError(f"Catalogue {name}: track_id duplique")
    return selected.sort_values("track_id").reset_index(drop=True)


def _collect_frames(features: pd.DataFrame, spectro: pd.DataFrame) -> pd.DataFrame:
    if set(features["track_id"]) != set(spectro["track_id"]):
        raise ValueError("Catalogues features/spectro incomplets : track_id differents")
    if features.empty:
        return pd.DataFrame(columns=TRACK_COLUMNS + FEATURE_COLUMNS)
    required_features = {"track_id", "original_name", "genre_user", "label", *FEATURE_COLUMNS}
    required_spectro = {"track_id", "label", "path_wav", "path_harmo", "path_percu", "path"}
    for name, frame, required in (
        ("features", features, required_features), ("spectro", spectro, required_spectro),
    ):
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"Catalogue {name}: colonnes manquantes {sorted(missing)}")
    if (
        not features["label"].isin(LIST_GENRES).all()
        or not features["label"].eq(features["genre_user"]).all()
        or features["original_name"].isna().any()
        or features["original_name"].astype(str).str.strip().eq("").any()
    ):
        raise ValueError("Catalogue features: nom ou genre utilisateur invalide")
    tracks = features[["track_id", "original_name", "label", *FEATURE_COLUMNS]].merge(
        spectro[["track_id", "label", "path_wav", "path_harmo", "path_percu", "path"]],
        on="track_id", validate="one_to_one", suffixes=("", "_spectro"),
    )
    if not tracks["label"].eq(tracks["label_spectro"]).all():
        raise ValueError("Genres features/spectro incoherents")
    for row in tracks.itertuples():
        expected = {
            "path_wav": f"{MUSIC_FILES_PREFIX}{row.track_id}.wav",
            "path_harmo": f"{SPECTRO_USER_PREFIX}{row.track_id}_harmo.png",
            "path_percu": f"{SPECTRO_USER_PREFIX}{row.track_id}_percu.png",
            "path": f"{SPECTRO_USER_PREFIX}{row.track_id}_disp.png",
        }
        if any(getattr(row, column) != key for column, key in expected.items()):
            raise ValueError(f"Chemins audio/images incoherents pour {row.track_id}")
    numeric = tracks[FEATURE_COLUMNS].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("Features utilisateur non finies ou manquantes")
    tracks[FEATURE_COLUMNS] = numeric
    tracks["filename"] = "user_" + tracks["track_id"] + ".wav"
    tracks = tracks.rename(columns={"path_wav": "audio_key"})
    return tracks[TRACK_COLUMNS + FEATURE_COLUMNS]


def _snapshot_id(features: bytes, spectro: bytes) -> str:
    return hashlib.sha256(features + b"\0" + spectro).hexdigest()


def _snapshot_keys(snapshot_id: str) -> tuple[str, str]:
    if (
        not isinstance(snapshot_id, str) or len(snapshot_id) != 64
        or any(character not in "0123456789abcdef" for character in snapshot_id)
    ):
        raise ValueError("Identifiant de snapshot invalide")
    prefix = f"{USER_CATALOG_PREFIX}snapshots/{snapshot_id}/"
    return prefix + "features.csv", prefix + "spectro.csv"


def publish_user_catalog(s3: Any, bucket: str) -> None:
    """Publish only after both concat tasks succeed; latest.json is written last."""
    feature_body = _read_optional(s3, bucket, OUTPUT_KEY_FEATURES)
    spectro_body = _read_optional(s3, bucket, OUTPUT_KEY_SPECTRO)
    if feature_body is None and spectro_body is None:
        print("[catalog] Aucun catalogue ETL disponible")
        return
    if feature_body is None or spectro_body is None:
        raise ValueError("Publication impossible : un catalogue ETL manque")
    features = _identified_rows(pd.read_csv(io.BytesIO(feature_body)), "features")
    spectro = _identified_rows(pd.read_csv(io.BytesIO(spectro_body)), "spectro")
    tracks = _collect_frames(features, spectro)
    for row in tracks.itertuples():
        s3.head_object(Bucket=bucket, Key=f"{INGESTION_COMMIT_PREFIX}{row.track_id}.json")
        for column in ("audio_key", "path_harmo", "path_percu", "path"):
            s3.head_object(Bucket=bucket, Key=getattr(row, column))
    feature_body = features.to_csv(index=False).encode("utf-8")
    spectro_body = spectro.to_csv(index=False).encode("utf-8")
    snapshot_id = _snapshot_id(feature_body, spectro_body)
    previous = _read_optional(s3, bucket, USER_CATALOG_LATEST_KEY)
    if previous is not None and json.loads(previous)["snapshot_id"] == snapshot_id:
        print("[catalog] Publication inchangee")
        return
    feature_key, spectro_key = _snapshot_keys(snapshot_id)
    for key, body in ((feature_key, feature_body), (spectro_key, spectro_body)):
        s3.put_object(Bucket=bucket, Key=key, Body=body, ContentType="text/csv")
    manifest = {
        "schema_version": 1, "snapshot_id": snapshot_id,
        "features": feature_key, "spectro": spectro_key, "tracks": len(tracks),
    }
    s3.put_object(
        Bucket=bucket, Key=USER_CATALOG_LATEST_KEY,
        Body=json.dumps(manifest), ContentType="application/json",
    )
    print(f"[catalog] {len(tracks)} morceau(x) publie(s), snapshot {snapshot_id}")


def _load_user_catalog(s3: Any, bucket: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    body = _read_optional(s3, bucket, USER_CATALOG_LATEST_KEY)
    if body is None:
        return pd.DataFrame(), pd.DataFrame(columns=TRACK_COLUMNS + FEATURE_COLUMNS)
    manifest = json.loads(body)
    feature_key, spectro_key = _snapshot_keys(manifest["snapshot_id"])
    if (
        manifest["schema_version"] != 1
        or manifest["features"] != feature_key or manifest["spectro"] != spectro_key
    ):
        raise ValueError("Manifeste du catalogue utilisateur invalide")
    features = s3.get_object(Bucket=bucket, Key=feature_key)["Body"].read()
    spectro = s3.get_object(Bucket=bucket, Key=spectro_key)["Body"].read()
    if _snapshot_id(features, spectro) != manifest["snapshot_id"]:
        raise ValueError("Integrite du snapshot utilisateur invalide")
    feature_frame = _identified_rows(pd.read_csv(io.BytesIO(features)), "features")
    spectro_frame = _identified_rows(pd.read_csv(io.BytesIO(spectro)), "spectro")
    tracks = _collect_frames(feature_frame, spectro_frame)
    if len(tracks) != manifest["tracks"]:
        raise ValueError("Nombre de morceaux du manifeste incoherent")
    return feature_frame, tracks


def collect_user_tracks(s3: Any, bucket: str) -> pd.DataFrame:
    """Read one coherent ETL snapshot, never the upload queue or a partial pair."""
    _, tracks = _load_user_catalog(s3, bucket)
    return tracks


def collect_user_catalog_features(s3: Any, bucket: str) -> pd.DataFrame:
    """Read the validated snapshot's features, including dates and predictions."""
    features, _ = _load_user_catalog(s3, bucket)
    return features


def append_user_pca(base: pd.DataFrame, tracks: pd.DataFrame, pipeline: Any) -> pd.DataFrame:
    """Transform ETL features using the existing PCA, without fitting it again."""
    if tracks.empty:
        return base.copy()
    columns = list(getattr(pipeline, "feature_names_in_", FEATURE_COLUMNS))
    values = tracks[columns].apply(pd.to_numeric, errors="raise")
    coordinates = np.asarray(pipeline.transform(values))
    if coordinates.ndim != 2 or not np.isfinite(coordinates).all():
        raise ValueError("Projection PCA utilisateur invalide")
    pc_columns = [
        column for column in base.columns
        if "principal component" in column.lower() or "princ_comp" in column.lower()
    ]
    if base.empty and not pc_columns:
        pc_columns = [f"principal component {index + 1}" for index in range(coordinates.shape[1])]
    if len(pc_columns) != coordinates.shape[1]:
        raise ValueError("Dimensions du catalogue PCA et du pipeline incompatibles")
    name_column = next(
        (column for column in base.columns if column.lower() in ("filename", "name", "track", "file")),
        "filename",
    )
    if not base.empty and tracks["filename"].isin(base[name_column]).any():
        raise ValueError("Identifiants utilisateur deja presents dans le PCA de reference")
    projected = pd.DataFrame(coordinates, columns=pc_columns)
    projected[name_column] = tracks["filename"].to_numpy()
    projected["label"] = tracks["label"].to_numpy()
    return pd.concat([base, projected], ignore_index=True)
