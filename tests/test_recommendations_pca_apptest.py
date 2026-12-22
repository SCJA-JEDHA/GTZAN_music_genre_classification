"""
Tests d'interaction (AppTest) — zone de droite : recommandations, écoute, graphiques et PCA.

Le bucket S3 factice (moto) contient, pour blues / rock / hiphop :
  - 6 morceaux par genre (petits wav synthétiques) sous genres_original/<genre>/,
  - un jeu PCA (X_pca.csv + pca_pipeline.pkl) construit à partir des vraies features
    de tests/test_data/features_30_sec.csv pour ces mêmes morceaux.
"""
import io
import os
import pickle
from pathlib import Path

import boto3
import librosa
import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import streamlit as st
import sklearn
from moto import mock_aws
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from streamlit.testing.v1 import AppTest

from audio_pipeline import compute_features, preprocess_and_extract_segment
from conftest import AWS_REGION, TEST_BUCKET, TEST_DATA_DIR

APP_PATH = os.path.abspath(os.environ.get(
    "STREAMLIT_APP_PATH",
    str(Path(__file__).resolve().parent.parent / "apps" / "frontend" / "streamlit_music_app4.py"),
))
DB_PREFIX = "music-database/gtzan-dataset-music-genre-classification/Data/"
GENRES_PREFIX = DB_PREFIX + "genres_original/"
PCA_PREFIX = DB_PREFIX + "PCA/"
GENRES = ["blues", "rock", "hiphop"]
TRACKS_PER_GENRE = 6
NO_REC = "(aucune recommandation disponible)"


def _synthetic_wav() -> bytes:
    sr = 22050
    y = (0.3 * np.sin(2 * np.pi * 440 * np.linspace(0, 3, 3 * sr))).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="WAV")
    return buf.getvalue()


def _build_pca(reference: pd.DataFrame):
    ref = pd.concat([reference[reference["label"] == g].head(TRACKS_PER_GENRE) for g in GENRES],
                    ignore_index=True)
    X = ref.drop(columns=["filename", "length", "label"])
    pipe = make_pipeline(StandardScaler(), PCA(n_components=3)).fit(X)
    coords = pd.DataFrame(pipe.transform(X), columns=[f"principal component {i}" for i in (1, 2, 3)])
    df = pd.concat([ref[["filename", "label"]], coords], axis=1)
    return df, pipe


@pytest.fixture(scope="module")
def reference():
    csv = TEST_DATA_DIR / "features_30_sec.csv"
    if not csv.is_file():
        pytest.skip(f"Référence introuvable : {csv}")
    return pd.read_csv(csv)


@pytest.fixture(scope="module")
def my_features():
    """Features réelles d'un morceau « utilisateur » (segment de 30 s de rock00016.wav)."""
    wav = TEST_DATA_DIR / "rock00016.wav"
    if not wav.is_file():
        pytest.skip(f"{wav} absent")
    y, sr = librosa.load(str(wav), sr=None)
    seg, seg_sr = preprocess_and_extract_segment(y, sr)
    return compute_features(seg, seg_sr, filename="rock00016.wav")


@pytest.fixture
def rec_app(reference):
    if not Path(APP_PATH).exists():
        pytest.skip(f"Fichier app introuvable : {APP_PATH}")
    df_pca, pipe = _build_pca(reference)
    wav = _synthetic_wav()

    st.cache_data.clear()
    with mock_aws():
        s3 = boto3.client("s3", region_name=AWS_REGION)
        s3.create_bucket(Bucket=TEST_BUCKET,
                         CreateBucketConfiguration={"LocationConstraint": AWS_REGION})
        for fn in df_pca["filename"]:
            genre = fn.split(".")[0]
            s3.put_object(Bucket=TEST_BUCKET, Key=f"{GENRES_PREFIX}{genre}/{fn}", Body=wav)
        s3.put_object(Bucket=TEST_BUCKET, Key=PCA_PREFIX + "X_pca.csv",
                      Body=df_pca.to_csv(index=False).encode())
        s3.put_object(Bucket=TEST_BUCKET, Key=PCA_PREFIX + "pca_pipeline.pkl", Body=pickle.dumps(pipe))
        at = AppTest.from_file(APP_PATH, default_timeout=120)
        at.run()
        assert not at.exception, at.exception
        at.df_pca = df_pca
        yield at
    st.cache_data.clear()


def _select_db_track(at, genre, track):
    at.selectbox(key="db_genre").select(genre).run()
    at.selectbox(key="db_track").select(track).run()
    assert not at.exception, at.exception


def _audio_count(at):
    return len(at.get("audio"))


def _pca_chart_count(at):
    return len(at.get("plotly_chart"))


# ============================================================= SOURCE : DATABASE CHOICE
@pytest.mark.timeout(180)
@pytest.mark.parametrize("genre", GENRES)
def test_db_recommendations_are_same_genre_neighbours(rec_app, genre):
    at = rec_app
    track = f"{genre}.00001"
    _select_db_track(at, genre, track)

    options = at.selectbox(key="rec_track").options
    assert options != [NO_REC]
    assert len(options) == 4
    assert all(o.startswith(f"{genre}.") for o in options)
    assert f"{track}.wav" not in options, "le morceau source ne doit pas se recommander lui-même"


@pytest.mark.timeout(180)
def test_db_recommendation_play_shows_audio_and_charts(rec_app):
    at = rec_app
    _select_db_track(at, "blues", "blues.00001")
    audio_before = _audio_count(at)

    rec = at.selectbox(key="rec_track").options[0]
    at.selectbox(key="rec_track").select(rec)
    at.button(key="btn_play_rec").click().run()

    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    ss = at.session_state
    assert ss["db_rec_show_visu"] is True
    assert len(ss["db_rec_audio_bytes"]) > 1000
    assert len(ss["db_rec_y"]) > 0 and ss["db_rec_sr"] > 0
    assert isinstance(ss["fig_dbrec_wave"], bytes) and isinstance(ss["fig_dbrec_spect"], bytes)
    assert _audio_count(at) > audio_before, "le lecteur audio de la recommandation doit s'afficher"
    # la source 'my music' n'est pas touchée
    assert ss["my_rec_show_visu"] is False


def test_db_recommendation_play_button_disabled_without_selection(rec_app):
    assert rec_app.button(key="btn_play_rec").disabled is False
    rec_app.radio(key="rec_source").set_value("my music").run()
    assert rec_app.button(key="btn_play_rec").disabled is True


# ============================================================= SOURCE : MY MUSIC
def test_my_music_without_prediction_has_no_recommendation(rec_app):
    at = rec_app
    at.radio(key="rec_source").set_value("my music").run()
    assert not at.exception, at.exception
    assert at.selectbox(key="rec_track").options == [NO_REC]
    assert any("Chargez et prédisez" in i.value for i in at.info)


def _set_my_music(at, my_features, genre="rock"):
    at.session_state["my_features"] = my_features
    at.session_state["predicted_genre"] = genre
    at.radio(key="rec_source").set_value("my music").run()
    assert not at.exception, at.exception


@pytest.mark.timeout(240)
def test_my_music_recommendations_projected_in_pca(rec_app, my_features):
    at = rec_app
    _set_my_music(at, my_features, "rock")

    options = at.selectbox(key="rec_track").options
    assert len(options) == 4 and all(o.startswith("rock.") for o in options)

    coords = at.session_state["my_coords_pca"]
    assert len(coords) == 3 and np.all(np.isfinite(coords)), "position de ma musique dans la PCA"


@pytest.mark.timeout(240)
def test_my_music_recommendation_play_shows_audio_and_charts(rec_app, my_features):
    at = rec_app
    _set_my_music(at, my_features, "rock")
    audio_before = _audio_count(at)

    at.selectbox(key="rec_track").select(at.selectbox(key="rec_track").options[0])
    at.button(key="btn_play_rec").click().run()

    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    ss = at.session_state
    assert ss["my_rec_show_visu"] is True
    assert len(ss["my_rec_audio_bytes"]) > 1000
    assert isinstance(ss["fig_myrec_wave"], bytes) and isinstance(ss["fig_myrec_spect"], bytes)
    assert _audio_count(at) > audio_before
    assert ss["db_rec_show_visu"] is False


def test_switching_back_to_database_source_restores_db_recommendations(rec_app, my_features):
    at = rec_app
    _select_db_track(at, "blues", "blues.00001")
    _set_my_music(at, my_features, "rock")
    at.radio(key="rec_source").set_value("database choice").run()
    assert all(o.startswith("blues.") for o in at.selectbox(key="rec_track").options)


# ============================================================= PCA
def test_pca_chart_is_displayed_with_all_tracks_selectable(rec_app):
    at = rec_app
    assert _pca_chart_count(at) >= 1
    options = at.selectbox(key="pca_click_track").options
    assert options[0] == "(aucun)"
    assert set(at.df_pca["filename"]) == set(options[1:])
    assert len(options) - 1 == len(GENRES) * TRACKS_PER_GENRE


def test_pca_chart_still_displayed_with_db_selection_and_my_music(rec_app, my_features):
    at = rec_app
    _select_db_track(at, "blues", "blues.00001")
    assert _pca_chart_count(at) >= 1
    _set_my_music(at, my_features, "rock")
    assert _pca_chart_count(at) >= 1
    assert not any("Aucun fichier PCA" in w.value for w in at.warning)


def test_pca_track_pick_shows_its_genre(rec_app):
    at = rec_app
    at.selectbox(key="pca_click_track").select("rock.00002.wav").run()
    assert not at.exception, at.exception
    assert any("rock.00002.wav" in i.value and "rock" in i.value for i in at.info)


@pytest.mark.parametrize("invalid_artifact", ["version", "corrupt"])
def test_invalid_pca_pipeline_shows_an_explicit_error(rec_app, reference, invalid_artifact):
    _, pipeline = _build_pca(reference)
    if invalid_artifact == "version":
        payload = pickle.dumps(pipeline).replace(sklearn.__version__.encode(), b"0.0.0")
    else:
        payload = b"not a pickle"
    s3 = boto3.client("s3", region_name=AWS_REGION)
    s3.put_object(Bucket=TEST_BUCKET, Key=PCA_PREFIX + "pca_pipeline.pkl", Body=payload)
    st.cache_data.clear()

    rec_app.run()

    assert not rec_app.exception, rec_app.exception
    if invalid_artifact == "version":
        assert any(
            "Pipeline PCA incompatible" in error.value
            and "0.0.0" in error.value
            and sklearn.__version__ in error.value
            for error in rec_app.error
        )
    else:
        assert any("Impossible de charger le pipeline PCA" in error.value for error in rec_app.error)


def test_missing_pca_files_show_a_warning():
    """Sans X_pca.csv dans S3 : avertissement dans l'onglet PCA, pas de plantage."""
    if not Path(APP_PATH).exists():
        pytest.skip(f"Fichier app introuvable : {APP_PATH}")
    st.cache_data.clear()
    with mock_aws():
        s3 = boto3.client("s3", region_name=AWS_REGION)
        s3.create_bucket(Bucket=TEST_BUCKET,
                         CreateBucketConfiguration={"LocationConstraint": AWS_REGION})
        at = AppTest.from_file(APP_PATH, default_timeout=60)
        at.run()
        assert not at.exception, at.exception
        assert any("Aucun fichier PCA" in w.value for w in at.warning)
    st.cache_data.clear()
