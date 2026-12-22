"""
Tests unitaires : chargement de TOUS les fichiers audio de test_data/ et calcul des features.

Contrairement à test_audio_pipeline.py (comparaison à une référence sur 3 morceaux GTZAN),
ces tests vérifient des propriétés génériques valables pour n'importe quel morceau
(chargement, forme/validité du vecteur de features), y compris les vrais morceaux mp3.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from audio_pipeline import (
    CLIP_DURATION,
    TARGET_SR,
    compute_features,
    load_and_validate_audio,
    preprocess_and_extract_segment,
    validate_audio_duration,
)
from conftest import TEST_DATA_DIR

AUDIO_SUFFIXES = {".wav", ".mp3", ".ogg", ".flac"}
AUDIO_FILES = sorted(p for p in TEST_DATA_DIR.glob("*") if p.suffix.lower() in AUDIO_SUFFIXES)

# Colonnes attendues par le modèle (même ordre que le CSV GTZAN features_30_sec)
BASE_FEATURES = [
    "chroma_stft", "rms", "spectral_centroid", "spectral_bandwidth",
    "rolloff", "zero_crossing_rate", "harmony", "perceptr",
]
EXPECTED_COLUMNS = (
    ["filename", "length"]
    + [f"{n}_{s}" for n in BASE_FEATURES for s in ("mean", "var")]
    + ["tempo"]
    + [f"mfcc{i}_{s}" for i in range(1, 21) for s in ("mean", "var")]
    + ["label"]
)

pytestmark = pytest.mark.skipif(not AUDIO_FILES, reason=f"Aucun fichier audio dans {TEST_DATA_DIR}")


def _ids(paths):
    return [p.name for p in paths]


@pytest.fixture(scope="module")
def loaded():
    """Cache des chargements : (y, sr) par fichier, pour ne décoder chaque morceau qu'une fois."""
    cache = {}

    def _get(path: Path):
        if path not in cache:
            cache[path] = load_and_validate_audio(str(path), min_duration=1.0)
        return cache[path]

    return _get


@pytest.fixture(scope="module")
def features():
    """Cache des features calculées sur le segment de production, par fichier."""
    cache = {}

    def _get(path: Path, y, sr):
        if path not in cache:
            seg, seg_sr = preprocess_and_extract_segment(y, sr)
            cache[path] = (seg, compute_features(seg, seg_sr, filename=path.name))
        return cache[path]

    return _get


# ============================================================= CHARGEMENT
@pytest.mark.parametrize("path", AUDIO_FILES, ids=_ids(AUDIO_FILES))
def test_file_loads_with_valid_signal(path, loaded):
    y, sr = loaded(path)
    assert sr > 0
    assert y.ndim == 1, "le signal doit être mono"
    assert len(y) > 0
    assert np.all(np.isfinite(y))
    assert np.any(np.abs(y) > 1e-6), "signal silencieux"


@pytest.mark.parametrize("path", AUDIO_FILES, ids=_ids(AUDIO_FILES))
def test_file_duration_is_plausible(path, loaded):
    y, sr = loaded(path)
    duration = len(y) / sr
    assert 25 <= duration <= 15 * 60, f"durée inattendue : {duration:.1f}s"


def test_every_format_is_represented():
    present = {p.suffix.lower() for p in AUDIO_FILES}
    assert AUDIO_SUFFIXES <= present, f"formats manquants dans test_data : {AUDIO_SUFFIXES - present}"


def test_same_track_loads_consistently_across_formats(loaded):
    """blues00001 en wav/flac (lossless) doit donner la même durée à quelques ms près."""
    by_ext = {p.suffix: p for p in AUDIO_FILES if p.stem == "blues00001"}
    if {".wav", ".flac"} - by_ext.keys():
        pytest.skip("blues00001.wav/.flac absents")
    (y_w, sr_w), (y_f, sr_f) = loaded(by_ext[".wav"]), loaded(by_ext[".flac"])
    assert sr_w == sr_f
    assert abs(len(y_w) - len(y_f)) <= 1


def test_too_short_threshold_applies_to_real_files(loaded):
    path = AUDIO_FILES[0]
    y, sr = loaded(path)
    with pytest.raises(Exception):
        validate_audio_duration(y, sr, min_duration=len(y) / sr + 1)


# ============================================================= FEATURES
@pytest.mark.parametrize("path", AUDIO_FILES, ids=_ids(AUDIO_FILES))
def test_features_have_expected_schema(path, loaded, features):
    seg, df = features(path, *loaded(path))
    assert isinstance(df, pd.DataFrame) and len(df) == 1
    assert list(df.columns) == EXPECTED_COLUMNS
    assert df.loc[0, "filename"] == path.name
    assert df.loc[0, "label"] == "user"


@pytest.mark.parametrize("path", AUDIO_FILES, ids=_ids(AUDIO_FILES))
def test_features_are_finite_numbers(path, loaded, features):
    _, df = features(path, *loaded(path))
    numeric = df.drop(columns=["filename", "label"]).astype(float)
    assert np.all(np.isfinite(numeric.to_numpy())), \
        f"valeurs non finies : {numeric.columns[~np.isfinite(numeric.iloc[0])].tolist()}"


@pytest.mark.parametrize("path", AUDIO_FILES, ids=_ids(AUDIO_FILES))
def test_features_values_are_plausible(path, loaded, features):
    seg, df = features(path, *loaded(path))
    row = df.iloc[0]
    assert int(row["length"]) == CLIP_DURATION * TARGET_SR == len(seg)
    assert 30 <= float(row["tempo"]) <= 300
    assert float(row["rms_mean"]) > 0
    assert 0 <= float(row["zero_crossing_rate_mean"]) <= 1
    assert 0 <= float(row["chroma_stft_mean"]) <= 1
    for col in df.columns:
        if col.endswith("_var"):
            assert float(row[col]) >= 0, f"{col} négatif"


def test_features_are_deterministic(loaded):
    path = AUDIO_FILES[0]
    y, sr = loaded(path)
    seg, seg_sr = preprocess_and_extract_segment(y, sr)
    a = compute_features(seg, seg_sr, filename="x").drop(columns=["filename", "label"]).astype(float)
    b = compute_features(seg, seg_sr, filename="x").drop(columns=["filename", "label"]).astype(float)
    pd.testing.assert_frame_equal(a, b)


def test_features_differ_between_genres(loaded, features):
    """Deux morceaux de genres différents ne doivent pas produire le même vecteur."""
    picks = {p.stem: p for p in AUDIO_FILES if p.suffix == ".wav" and p.stem in ("blues00001", "rock00016")}
    if len(picks) < 2:
        pytest.skip("blues00001.wav / rock00016.wav absents")
    cols = ["spectral_centroid_mean", "rms_mean", "mfcc1_mean"]
    a = features(picks["blues00001"], *loaded(picks["blues00001"]))[1].iloc[0][cols].astype(float)
    b = features(picks["rock00016"], *loaded(picks["rock00016"]))[1].iloc[0][cols].astype(float)
    assert not np.allclose(a.to_numpy(), b.to_numpy())
