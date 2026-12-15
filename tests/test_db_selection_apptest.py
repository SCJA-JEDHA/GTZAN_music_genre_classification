"""
Tests d'interaction (AppTest) — zone de gauche « Sélection — Base de données ».

Un bucket S3 factice (moto) est peuplé avec un morceau par genre (blues, rock, hiphop)
sous genres_original/<genre>/<morceau>.wav ; on sélectionne chaque genre/morceau puis
on clique sur « ▶ Play » et on vérifie que le morceau est chargé et visualisé.
"""
import os
import shutil
from pathlib import Path

import boto3
import pytest
import streamlit as st
from moto import mock_aws
from streamlit.testing.v1 import AppTest

from conftest import AWS_REGION, TEST_BUCKET, TEST_DATA_DIR

APP_PATH = os.path.abspath(os.environ.get(
    "STREAMLIT_APP_PATH",
    str(Path(__file__).resolve().parent.parent / "apps" / "frontend" / "streamlit_music_app4.py"),
))
GENRES_PREFIX = "music-database/gtzan-dataset-music-genre-classification/Data/genres_original/"

# genre -> (fichier source dans test_data, nom du morceau dans la base S3)
DB_TRACKS = {
    "blues":  ("blues00001.wav", "blues.00001"),
    "rock":   ("rock00016.wav", "rock.00016"),
    "hiphop": ("disco00012.wav", "hiphop.00012"),  # pas de wav hiphop dans test_data : on réutilise un wav
}


@pytest.fixture
def db_app():
    """AppTest de l'app avec un bucket S3 moto contenant un morceau par genre."""
    if not Path(APP_PATH).exists():
        pytest.skip(f"Fichier app introuvable : {APP_PATH}")
    missing = [src for src, _ in DB_TRACKS.values() if not (TEST_DATA_DIR / src).is_file()]
    if missing:
        pytest.skip(f"Fichiers absents de test_data : {missing}")

    st.cache_data.clear()  # list_genres()/list_tracks() sont en cache entre les tests
    with mock_aws():
        s3 = boto3.client("s3", region_name=AWS_REGION)
        s3.create_bucket(Bucket=TEST_BUCKET,
                         CreateBucketConfiguration={"LocationConstraint": AWS_REGION})
        for genre, (src, track) in DB_TRACKS.items():
            s3.put_object(Bucket=TEST_BUCKET, Key=f"{GENRES_PREFIX}{genre}/{track}.wav",
                          Body=(TEST_DATA_DIR / src).read_bytes())
        at = AppTest.from_file(APP_PATH, default_timeout=60)
        at.run()
        assert not at.exception, at.exception
        yield at
    st.cache_data.clear()


def test_genre_selector_lists_the_three_genres(db_app):
    assert set(DB_TRACKS) <= set(db_app.selectbox(key="db_genre").options)


@pytest.mark.timeout(180)
@pytest.mark.parametrize("genre", list(DB_TRACKS))
def test_load_one_track_per_genre(db_app, genre):
    _, track = DB_TRACKS[genre]
    at = db_app

    at.selectbox(key="db_genre").select(genre).run()
    assert not at.exception, at.exception
    assert at.selectbox(key="db_track").options == [track]

    at.selectbox(key="db_track").select(track)
    at.button(key="btn_play_db").click().run()

    assert not at.exception, at.exception
    assert not any(track in e.value for e in at.error), [e.value for e in at.error]
    assert at.session_state["db_show_visu"] is True
    assert len(at.session_state["db_audio_bytes"]) > 1000
    assert len(at.session_state["db_y"]) > 0 and at.session_state["db_sr"] > 0
    assert at.session_state["fig_db_wave"] and at.session_state["fig_db_spect"]


@pytest.mark.timeout(300)
def test_load_blues_then_rock_then_hiphop_in_sequence(db_app):
    """Enchaîne les 3 chargements dans la même session : chaque Play remplace le précédent."""
    at = db_app
    seen_lengths = []
    for genre, (_, track) in DB_TRACKS.items():
        at.selectbox(key="db_genre").select(genre).run()
        at.selectbox(key="db_track").select(track)
        at.button(key="btn_play_db").click().run()
        assert not at.exception, at.exception
        assert at.session_state["_genre_sel"] == genre
        assert at.session_state["_track_sel"] == track
        seen_lengths.append(len(at.session_state["db_audio_bytes"]))
    assert all(n > 1000 for n in seen_lengths)
