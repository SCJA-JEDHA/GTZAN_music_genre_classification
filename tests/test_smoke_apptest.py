"""
Smoke test de bout en bout : charge le script complet via le framework officiel
streamlit.testing.v1.AppTest (aucun navigateur requis, exécute le script comme
le ferait `streamlit run`). Sert de garde-fou générique en plus des tests
unitaires ciblés : si l'app plante au chargement (erreur d'import, exception
dans le rendu initial...), ce test l'attrape.
"""
from pathlib import Path
import json
import os
import re
import tomllib

import boto3
import pandas as pd
import pytest
from moto import mock_aws
from streamlit.testing.v1 import AppTest

APP_PATH = os.path.abspath(os.environ.get(
    "STREAMLIT_APP_PATH",
    str(Path(__file__).resolve().parent.parent / "apps" / "frontend" / "streamlit_music_app4.py"),
))
TEST_BUCKET = "test-bucket"
AWS_REGION = "eu-west-3"

def test_streamlit_theme_colors_are_valid():
    config_path = Path(APP_PATH).parent / ".streamlit" / "config.toml"
    with config_path.open("rb") as config_file:
        theme = tomllib.load(config_file).get("theme", {})
    for name in ("primaryColor", "backgroundColor", "secondaryBackgroundColor", "textColor"):
        if name in theme:
            assert re.fullmatch(r"#[0-9a-fA-F]{6}", theme[name]), f"Invalid {name}"


@pytest.mark.timeout(60)
def test_app_loads_without_exception():
    print(f"path de tests/test_smoke_apptest.py {Path(__file__).resolve()}")
    print(f"APP_PATH: {APP_PATH}")
    if not Path(APP_PATH).exists():
        pytest.skip(f"Fichier app introuvable : {APP_PATH} (ajuste STREAMLIT_APP_PATH)")

    with mock_aws():
        boto3.client("s3", region_name=AWS_REGION).create_bucket(Bucket=TEST_BUCKET,
                             CreateBucketConfiguration={"LocationConstraint": AWS_REGION}
            )
        at = AppTest.from_file(APP_PATH, default_timeout=30)
        at.run()
        assert not at.exception, f"Exception au chargement de l'app : {at.exception}"


@pytest.mark.timeout(60)
def test_volume_slider_widget_absent():
    """Régression bug #1 : le widget slider volume ne doit plus apparaître dans l'UI."""
    if not Path(APP_PATH).exists():
        pytest.skip(f"Fichier app introuvable : {APP_PATH} (ajuste STREAMLIT_APP_PATH)")
    with mock_aws():
        boto3.client("s3", region_name=AWS_REGION).create_bucket(Bucket=TEST_BUCKET,
                             CreateBucketConfiguration={"LocationConstraint": AWS_REGION}
            )
        at = AppTest.from_file(APP_PATH, default_timeout=30)
        at.run()
        slider_labels = [s.label for s in at.slider]
        assert "🔊 Volume" not in slider_labels


@pytest.mark.timeout(60)
@pytest.mark.parametrize("enabled", [False, True])
def test_catalog_admin_is_opt_in(monkeypatch, enabled):
    monkeypatch.setenv("ENABLE_CATALOG_ADMIN", "true" if enabled else "false")
    with mock_aws():
        boto3.client("s3", region_name=AWS_REGION).create_bucket(
            Bucket=TEST_BUCKET, CreateBucketConfiguration={"LocationConstraint": AWS_REGION}
        )
        at = AppTest.from_file(APP_PATH, default_timeout=30).run()
        assert not at.exception
        keys = {button.key for button in at.button}
        assert ("btn_merge_features" in keys) == enabled
        assert ("btn_merge_spectro" in keys) == enabled


@pytest.mark.timeout(60)
def test_retry_button_between_load_and_up_recovers_failed_api(s3_mock, monkeypatch):
    import requests

    calls = []

    def predict(url, json, timeout):
        calls.append(url)
        assert url.endswith("predict_f")
        response = requests.Response()
        response.status_code = 200
        response._content = b'{"prediction":["jazz"]}'
        response.headers["Content-Type"] = "application/json"
        return response

    monkeypatch.setattr(requests, "post", predict)
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at.exception
    assert at.button(key="btn_retry_predictions").disabled
    at.session_state["df_user_music_temp"] = pd.DataFrame([{
        "name": "song.wav", "original_name": "song.wav", "track_id": "retry-test",
        "genre_pred_feat": "Erreur API : timeout", "genre_pred_CNN": "rock", "genre_user": None,
    }])
    at.session_state["batch_features_cache"] = {
        "song.wav": pd.DataFrame([{"filename": "song.wav", "length": 100, "tempo": 120}]),
    }
    at.run()
    keys = [button.key for button in at.button]
    start = keys.index("btn_load")
    assert keys[start:start + 3] == ["btn_load", "btn_retry_predictions", "btn_up"]
    assert not at.button(key="btn_retry_predictions").disabled
    at.button(key="btn_retry_predictions").click().run()
    assert not at.exception
    row = at.session_state["df_user_music_temp"].iloc[0]
    assert row["genre_pred_feat"] == "jazz"
    assert row["genre_pred_CNN"] == "rock"
    assert pd.isna(row["genre_user"])
    assert len(calls) == 1
    assert at.button(key="btn_retry_predictions").disabled


@pytest.mark.timeout(60)
@pytest.mark.parametrize("state", ["local", "deployed", "invalid_json", "missing_date", "no_timezone"])
def test_sidebar_version_info(s3_mock, monkeypatch, state):
    version_path = Path(APP_PATH).with_name("version.json")
    info = json.loads(version_path.read_text(encoding="utf-8"))
    info["version"] = "2.3.4"
    if state != "local":
        info.update(commit="a" * 40, commit_date="2025-01-02T03:04:05+02:00")
    if state == "missing_date":
        info["commit_date"] = None
    elif state == "no_timezone":
        info["commit_date"] = "2025-01-02T03:04:05"
    serialized = "invalid json" if state == "invalid_json" else json.dumps(info)
    read_text = Path.read_text

    def read_version(path, *args, **kwargs):
        if path == version_path:
            return serialized
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_version)
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at.exception
    if state in {"invalid_json", "missing_date", "no_timezone"}:
        assert any("Informations de version indisponibles" in error.value for error in at.sidebar.error)
        assert not at.sidebar.caption
        return
    captions = [caption.value for caption in at.sidebar.caption]
    assert captions[0] == "Version : **2.3.4**"
    assert info["description"] in captions[2]
    assert f'[{info["project_url"]}]({info["project_url"]})' in captions[2]
    elements = list(at.sidebar.children.values())
    assert elements.index(at.sidebar.button(key="wake_all")) < elements.index(at.sidebar.caption[0])
    if state == "local":
        assert "Développement local" in captions[1]
        assert "Mise à jour" not in captions[1]
    else:
        assert captions[1] == "Mise à jour : 02/01/2025 01:04 UTC · commit `aaaaaaaa`"
