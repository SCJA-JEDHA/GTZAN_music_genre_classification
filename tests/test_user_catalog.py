import io
import json
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import streamlit as st
from botocore.exceptions import ClientError
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from streamlit.testing.v1 import AppTest

import musicai_catalog as catalog


BUCKET = "test-bucket"
TRACK_ID = "11111111-1111-4111-8111-111111111111"
OTHER_ID = "22222222-2222-4222-8222-222222222222"
APP_PATH = os.environ.get(
    "STREAMLIT_APP_PATH",
    str(Path(__file__).resolve().parents[1] / "apps" / "frontend" / "streamlit_music_app4.py"),
)


@pytest.fixture
def catalogue_inputs(s3_mock):
    features, images = [], []
    rate = 22050
    audio = io.BytesIO()
    sf.write(audio, 0.1 * np.sin(np.arange(rate) * 0.1), rate, format="WAV")
    for index, track_id in enumerate((TRACK_ID, OTHER_ID)):
        features.append({
            **{column: float(index + 1) for column in catalog.FEATURE_COLUMNS},
            "filename": f"local_{track_id}.wav", "track_id": track_id,
            "original_name": "same name.wav", "genre_user": "rock", "label": "rock",
        })
        images.append({
            "track_id": track_id, "label": "rock",
            "path_wav": f"{catalog.MUSIC_FILES_PREFIX}{track_id}.wav",
            **{f"path_{kind}": f"{catalog.SPECTRO_USER_PREFIX}{track_id}_{kind}.png" for kind in ("harmo", "percu")},
            "path": f"{catalog.SPECTRO_USER_PREFIX}{track_id}_disp.png",
        })
        s3_mock.put_object(Bucket=BUCKET, Key=images[-1]["path_wav"], Body=audio.getvalue())
        for field in ("path_harmo", "path_percu", "path"):
            s3_mock.put_object(Bucket=BUCKET, Key=images[-1][field], Body=b"image")
        s3_mock.put_object(Bucket=BUCKET, Key=f"{catalog.INGESTION_COMMIT_PREFIX}{track_id}.json", Body="{}")
    features = pd.DataFrame([{"filename": "historic.wav", "label": "blues"}, *features])
    images = pd.DataFrame([{"filename": "historic.png", "label": "blues"}, *images])
    for key, frame in ((catalog.OUTPUT_KEY_FEATURES, features), (catalog.OUTPUT_KEY_SPECTRO, images)):
        s3_mock.put_object(Bucket=BUCKET, Key=key, Body=frame.to_csv(index=False))
    return features, images


def test_catalogue_is_published_only_after_etl_and_is_idempotent(s3_mock, catalogue_inputs):
    assert catalog.collect_user_tracks(s3_mock, BUCKET).empty
    before = s3_mock.get_object(Bucket=BUCKET, Key=catalog.OUTPUT_KEY_FEATURES)["Body"].read()
    catalog.publish_user_catalog(s3_mock, BUCKET)
    tracks = catalog.collect_user_tracks(s3_mock, BUCKET)
    assert set(tracks["track_id"]) == {TRACK_ID, OTHER_ID}
    assert tracks["filename"].nunique() == 2
    assert tracks["original_name"].tolist() == ["same name.wav", "same name.wav"]
    assert tracks[catalog.FEATURE_COLUMNS].notna().all().all()
    assert s3_mock.get_object(Bucket=BUCKET, Key=catalog.OUTPUT_KEY_FEATURES)["Body"].read() == before
    first = s3_mock.get_object(Bucket=BUCKET, Key=catalog.USER_CATALOG_LATEST_KEY)["Body"].read()
    catalog.publish_user_catalog(s3_mock, BUCKET)
    assert s3_mock.get_object(Bucket=BUCKET, Key=catalog.USER_CATALOG_LATEST_KEY)["Body"].read() == first


@pytest.mark.parametrize("invalid", ["ids", "label", "feature", "audio"])
def test_invalid_catalogue_never_replaces_a_published_snapshot(s3_mock, catalogue_inputs, invalid):
    features, images = catalogue_inputs
    catalog.publish_user_catalog(s3_mock, BUCKET)
    before = s3_mock.get_object(Bucket=BUCKET, Key=catalog.USER_CATALOG_LATEST_KEY)["Body"].read()
    if invalid == "ids":
        images = images.iloc[:-1]
    elif invalid == "label":
        features.loc[1, "genre_user"] = "jazz"
    elif invalid == "feature":
        features.loc[1, catalog.FEATURE_COLUMNS[0]] = np.inf
    else:
        s3_mock.delete_object(Bucket=BUCKET, Key=images.iloc[1]["path_wav"])
    for key, frame in ((catalog.OUTPUT_KEY_FEATURES, features), (catalog.OUTPUT_KEY_SPECTRO, images)):
        s3_mock.put_object(Bucket=BUCKET, Key=key, Body=frame.to_csv(index=False))
    with pytest.raises((ValueError, ClientError)):
        catalog.publish_user_catalog(s3_mock, BUCKET)
    assert s3_mock.get_object(Bucket=BUCKET, Key=catalog.USER_CATALOG_LATEST_KEY)["Body"].read() == before


def test_interrupted_pair_publication_preserves_previous_snapshot(s3_mock, catalogue_inputs, monkeypatch):
    features, _ = catalogue_inputs
    catalog.publish_user_catalog(s3_mock, BUCKET)
    before = catalog.collect_user_tracks(s3_mock, BUCKET)
    features.loc[1, catalog.FEATURE_COLUMNS[0]] = 10.0
    s3_mock.put_object(Bucket=BUCKET, Key=catalog.OUTPUT_KEY_FEATURES, Body=features.to_csv(index=False))
    put = s3_mock.put_object

    def interrupt(**kwargs):
        if kwargs["Key"].startswith(catalog.USER_CATALOG_PREFIX) and kwargs["Key"].endswith("/spectro.csv"):
            raise RuntimeError("interruption")
        return put(**kwargs)

    monkeypatch.setattr(s3_mock, "put_object", interrupt)
    with pytest.raises(RuntimeError, match="interruption"):
        catalog.publish_user_catalog(s3_mock, BUCKET)
    pd.testing.assert_frame_equal(catalog.collect_user_tracks(s3_mock, BUCKET), before)


def test_pca_transforms_users_in_reference_feature_order(s3_mock, catalogue_inputs):
    catalog.publish_user_catalog(s3_mock, BUCKET)
    tracks = catalog.collect_user_tracks(s3_mock, BUCKET)
    columns = list(reversed(catalog.FEATURE_COLUMNS))
    values = pd.DataFrame(np.random.default_rng(42).normal(size=(8, len(columns))), columns=columns)
    pipeline = make_pipeline(StandardScaler(), PCA(n_components=3)).fit(values)
    base = pd.DataFrame({
        "filename": ["rock.00001.wav"], "label": ["rock"],
        **{f"principal component {index}": [0.0] for index in (1, 2, 3)},
    })
    merged = catalog.append_user_pca(base, tracks, pipeline)
    np.testing.assert_allclose(
        merged.iloc[1:][[f"principal component {index}" for index in (1, 2, 3)]],
        pipeline.transform(tracks[columns]),
    )
    assert len(merged) == 3
    assert base["filename"].tolist() == ["rock.00001.wav"]


def test_unavailable_catalogue_is_reported_in_the_ui(s3_mock):
    st.cache_data.clear()
    s3_mock.put_object(Bucket=BUCKET, Key=catalog.USER_CATALOG_LATEST_KEY, Body=b"invalid json")
    try:
        at = AppTest.from_file(APP_PATH, default_timeout=60).run()
        assert not at.exception
        assert any("Catalogue utilisateur ETL indisponible" in error.value for error in at.error)
        assert any("seule la base GTZAN" in caption.value for caption in at.caption)
    finally:
        st.cache_data.clear()


def test_user_without_pca_is_listed_but_not_given_unprojected_recommendations(s3_mock, catalogue_inputs):
    st.cache_data.clear()
    catalog.publish_user_catalog(s3_mock, BUCKET)
    base = pd.DataFrame({
        "filename": ["rock.00001.wav"], "label": ["rock"],
        **{f"principal component {index}": [0.0] for index in (1, 2, 3)},
    })
    s3_mock.put_object(
        Bucket=BUCKET, Key=catalog.MUSIC_DATABASE_PREFIX + "PCA/X_pca.csv",
        Body=base.to_csv(index=False),
    )
    try:
        at = AppTest.from_file(APP_PATH, default_timeout=60).run()
        assert not at.exception
        assert len(at.selectbox(key="db_track").options) == 2
        assert not at.button(key="btn_play_db").disabled
        assert at.button(key="btn_play_rec").disabled
        assert any("projection PCA indisponible" in warning.value for warning in at.warning)
    finally:
        st.cache_data.clear()


def test_database_lists_user_tracks_first_for_each_genre(s3_mock, catalogue_inputs):
    st.cache_data.clear()
    features, images = catalogue_inputs
    features.loc[2, ["label", "genre_user"]] = "jazz"
    images.loc[2, "label"] = "jazz"
    for key, frame in ((catalog.OUTPUT_KEY_FEATURES, features), (catalog.OUTPUT_KEY_SPECTRO, images)):
        s3_mock.put_object(Bucket=BUCKET, Key=key, Body=frame.to_csv(index=False))
    for genre in ("blues", "jazz", "rock"):
        for number in ("00002", "00001"):
            s3_mock.put_object(Bucket=BUCKET, Key=f"{catalog.GENRES_PREFIX}{genre}/{genre}.{number}.wav", Body=b"wav")
    catalog.publish_user_catalog(s3_mock, BUCKET)
    try:
        at = AppTest.from_file(APP_PATH, default_timeout=60).run()
        assert not at.exception
        assert at.selectbox(key="db_track").options == ["blues.00001", "blues.00002"]
        for genre, track_id in (("jazz", OTHER_ID), ("rock", TRACK_ID)):
            at.selectbox(key="db_genre").select(genre).run()
            assert not at.exception
            assert at.selectbox(key="db_track").options == [
                f"same name.wav [user {track_id[:8]}]", f"{genre}.00001", f"{genre}.00002",
            ]
    finally:
        st.cache_data.clear()


@pytest.mark.timeout(180)
def test_user_tracks_refresh_play_and_recommend_without_refitting(s3_mock, catalogue_inputs):
    st.cache_data.clear()
    # Fit the reference once; publish the user catalogue after the app starts.
    values = pd.DataFrame(
        np.random.default_rng(42).normal(size=(8, len(catalog.FEATURE_COLUMNS))),
        columns=catalog.FEATURE_COLUMNS,
    )
    pipeline = make_pipeline(StandardScaler(), PCA(n_components=3)).fit(values)
    coordinates = pipeline.transform(values.iloc[:1])
    base = pd.DataFrame(coordinates, columns=[f"principal component {index}" for index in (1, 2, 3)])
    base["filename"], base["label"] = "rock.00001.wav", "rock"
    pca_prefix = catalog.MUSIC_DATABASE_PREFIX + "PCA/"
    for key, body in (
        (pca_prefix + "X_pca.csv", base.to_csv(index=False).encode()),
        (pca_prefix + "pca_pipeline.pkl", pickle.dumps(pipeline)),
    ):
        s3_mock.put_object(Bucket=BUCKET, Key=key, Body=body)
    audio_key = f"{catalog.MUSIC_FILES_PREFIX}{TRACK_ID}.wav"
    wav = s3_mock.get_object(Bucket=BUCKET, Key=audio_key)["Body"].read()
    s3_mock.put_object(Bucket=BUCKET, Key=catalog.GENRES_PREFIX + "rock/rock.00001.wav", Body=wav)
    try:
        at = AppTest.from_file(APP_PATH, default_timeout=60).run()
        assert not at.exception
        assert at.selectbox(key="db_track").options == ["rock.00001"]
        catalog.publish_user_catalog(s3_mock, BUCKET)
        at.button(key="refresh_database_catalog").click().run()
        assert not at.exception
        user_track = f"user_{TRACK_ID}"
        assert at.selectbox(key="db_track").options == [
            f"same name.wav [user {TRACK_ID[:8]}]",
            f"same name.wav [user {OTHER_ID[:8]}]",
            "rock.00001",
        ]
        at.selectbox(key="db_track").select(user_track).run()
        assert not at.exception
        assert any("same name.wav [user" in option for option in at.selectbox(key="db_track").options)
        assert len(at.selectbox(key="pca_click_track").options) == 4
        at.button(key="btn_play_db").click().run()
        assert not at.exception
        assert at.session_state["db_audio_bytes"] == wav
        assert isinstance(at.session_state["fig_db_wave"], bytes)
        # A small genre must not recommend the selected user track itself.
        assert len(at.selectbox(key="rec_track").options) == 2
        assert at.selectbox(key="rec_track").value != f"{user_track}.wav"
        at.selectbox(key="rec_track").select(f"user_{OTHER_ID}.wav")
        at.button(key="btn_play_rec").click().run()
        assert not at.exception
        assert not at.error, [error.value for error in at.error]
        assert at.session_state["db_rec_audio_bytes"] == wav
    finally:
        st.cache_data.clear()
