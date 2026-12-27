"""
conftest.py
-----------
Fixtures partagées pour les tests de l'app Streamlit MusicAI.

Le script app n'est pas structuré en package (code d'exécution au niveau module,
comme la plupart des apps Streamlit) : l'importer exécute donc tout le rendu de
la page. On mocke S3 (via moto) et les variables d'environnement AVANT chaque
import pour que ça ne casse jamais en CI (pas de vrai AWS/API nécessaire).


2eme partie : 

- Localise la racine du repo (via .git) pour que les tests fonctionnent quel que soit
  le répertoire depuis lequel pytest est lancé (local, CI, etc.).
- Ajoute apps/frontend/ au sys.path pour pouvoir `import audio_pipeline` sans dépendre
  du reste de l'app (pas de Streamlit/S3 chargés).
- Expose TEST_DATA_DIR (racine_repo/tests/test_data), ajustable via la variable
  d'environnement TEST_DATA_DIR si besoin.
"""
import os
import sys
from pathlib import Path

import pytest
import importlib.util
import io
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from moto import mock_aws
import boto3

AWS_REGION = "eu-west-3"

# ── Chemin vers le script de l'app — À ADAPTER si l'arborescence du repo diffère ──
APP_PATH = os.path.abspath(os.environ.get(
    "STREAMLIT_APP_PATH",
    str(Path(__file__).resolve().parent.parent / "apps" / "frontend" / "streamlit_music_app4.py"),
))

TEST_BUCKET = "test-bucket"
TEST_ENV = {
    "AWS_BUCKET": TEST_BUCKET,
    "MLFLOW_URI": "http://fake-mlflow.local",
    "API_URL": "http://fake-api.local",
    "API_MODEL_CNN_URL": "http://fake-api.local/cnn",
    "API_CALCUL_URL": "http://fake-api.local/calcul",
    "AWS_ACCESS_KEY_ID": "testing",
    "AWS_SECRET_ACCESS_KEY": "testing",
    "AWS_DEFAULT_REGION": "eu-west-3",
}


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    """Applique des variables d'environnement factices à chaque test."""
    for k, v in TEST_ENV.items():
        monkeypatch.setenv(k, v)


@pytest.fixture
def s3_mock():
    """Bucket S3 en mémoire (moto) avec le bucket de test déjà créé."""
    with mock_aws():
        client = boto3.client("s3", region_name=AWS_REGION)
        client.create_bucket(Bucket=TEST_BUCKET,
                             CreateBucketConfiguration={"LocationConstraint": AWS_REGION},
                             )
        yield client


@pytest.fixture
def app(s3_mock, _env):
    """
    Importe (ou réimporte) le module de l'app dans un environnement S3 mocké.
    Un import frais par test évite les fuites de session_state entre tests.
    """
    if not Path(APP_PATH).exists():
        pytest.skip(f"Fichier app introuvable : {APP_PATH} (ajuste STREAMLIT_APP_PATH)")

    spec = importlib.util.spec_from_file_location("streamlit_music_app", APP_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules["streamlit_music_app"] = module
    spec.loader.exec_module(module)
    yield module
    sys.modules.pop("streamlit_music_app", None)


@pytest.fixture
def sample_audio(app):
    """Signal audio synthétique (2s, sinus) — évite de dépendre d'un vrai fichier .wav."""
    sr = app.TARGET_SR
    y = np.sin(2 * np.pi * 440 * np.linspace(0, 2, sr * 2)).astype(np.float32)
    return y, sr


@pytest.fixture
def batch_session(app, tmp_path):
    """
    Prépare un session_state minimal représentant UNE ligne taguée prête à être
    sauvegardée (utilisé par les tests de régression sur _save_tagged_rows).
    """
    st = app.st
    spectros_dir = tmp_path / "spectros"
    spectros_dir.mkdir()

    name = "song1.wav"
    (tmp_path / name).write_bytes(b"original audio")
    sr = app.TARGET_SR
    y = np.sin(2 * np.pi * 220 * np.linspace(0, 2, sr * 2)).astype(np.float32)

    percu_path = tmp_path / "song1_percu.png"
    harmo_path = tmp_path / "song1_harmo.png"
    disp_path = tmp_path / "song1_spectrog_affichage.png"
    percu_path.write_bytes(b"fake-png")
    harmo_path.write_bytes(b"fake-png")
    disp_path.write_bytes(b"fake-png")

    feats = app.compute_features(y, sr, filename=name)
    feats["user_name"] = "tester"
    feats["date_heure"] = "2026-07-17"
    feats["session_id"] = "sess123"

    st.session_state.batch_temp_dir = str(tmp_path)
    st.session_state.session_id = "sess123"
    st.session_state.user_name = "tester"
    st.session_state.df_user_music_temp = pd.DataFrame([{
        "name": name, "original_name": name, "track_id": "11111111-1111-4111-8111-111111111111",
        "genre_pred_feat": "rock", "genre_pred_CNN": "rock", "genre_user": "rock",
    }])
    st.session_state.features_user_temp = feats
    st.session_state.spectro_user = pd.DataFrame([{
        "name": name, "spectro_percu": str(percu_path), "spectro_harmo": str(harmo_path),
        "spectro_disp": str(disp_path),
    }])
    st.session_state.batch_audio_cache = {name: (y, sr)}
    st.session_state.batch_features_cache = {name: feats}
    st.session_state.batch_display_spectro_cache = {name: b"x"}
    st.session_state.fig_my_wave = b"x"
    st.session_state.fig_my_spect = b"x"
    st.session_state.fig_batch_wave = b"x"
    st.session_state.fig_batch_spect = b"x"
    st.session_state.my_show_visu = True
    st.session_state.my_y = y
    st.session_state.my_sr = sr
    st.session_state.my_features = feats
    st.session_state.predicted_genre = "rock"

    return {"name": name, "y": y, "sr": sr}





def _find_repo_root(start: Path) -> Path:
    for parent in [start.resolve()] + list(start.resolve().parents):
        if (parent / ".git").exists():
            return parent
    raise RuntimeError(f"Racine du repo introuvable depuis {start}")


REPO_ROOT = _find_repo_root(Path(__file__))
STREAMLIT_DIR = REPO_ROOT / "apps" / "frontend"

if str(STREAMLIT_DIR) not in sys.path:
    sys.path.insert(0, str(STREAMLIT_DIR))

TEST_DATA_DIR = Path(os.environ.get("TEST_DATA_DIR", REPO_ROOT / "tests" / "test_data"))


@pytest.fixture(scope="session")
def test_data_dir() -> Path:
    if not TEST_DATA_DIR.is_dir():
        pytest.skip(f"Répertoire test_data introuvable : {TEST_DATA_DIR} "
                    f"(ajuste via la variable d'environnement TEST_DATA_DIR)")
    return TEST_DATA_DIR
