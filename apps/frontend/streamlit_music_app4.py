"""
MusicAI — Analyse & Classification de Genre Musical
Streamlit app : sélection base GTZAN, upload audio, prédiction SVM + CNN,
recommandations PCA et visualisations waveform / spectrogramme.
update of 18 juillet 26 
update des formats des spectro**.csv pour matcher avec train_CNN
formats FLAC acceptés 

en attente : un seul bouton load
"""
# developped in streamlit==1.58.0
# to launch the streamlit in local : 
# streamlit run .\streamlit_music_app4.py --server.runOnSave true --logger.level=debug

import io
import time
import re
import unicodedata
import warnings
import requests
import concurrent.futures as cf
import queue
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import librosa
import librosa.display
import streamlit as st
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.exceptions import InconsistentVersionWarning
import plotly.express as px
import plotly.graph_objects as go
import mlflow
import mlflow.pyfunc
import boto3
import json
import pickle
from PIL import Image
import base64
import os
import tempfile
import uuid
from datetime import datetime, timezone
import soundfile as sf
from dotenv import load_dotenv
from typing import Tuple, Any
from audio_pipeline import load_and_validate_audio, validate_audio_duration
from musicai_catalog import (
    MUSIC_DATABASE_PREFIX, GENRES_PREFIX, MUSIC_USER_PREFIX, SPECTRO_USER_PREFIX,
    FEATURES_USER_PREFIX, SPECTRO_CSV_PREFIX, MUSIC_FILES_PREFIX, ORIGINAL_MUSIC_PREFIX,
    INGESTION_COMMIT_PREFIX, LIST_GENRES, collect_user_tracks, append_user_pca,
)

load_dotenv()


# CONFIG
MLFLOW_URI        = os.getenv("MLFLOW_URI")
API_URL           = os.getenv("API_URL")
API_MODEL_CNN_URL = os.getenv("API_MODEL_CNN_URL")
API_CALCUL_URL    = os.getenv("API_CALCUL_URL")

s3 = boto3.client('s3')

BUCKET               = os.getenv("AWS_BUCKET")
PCA_PREFIX           = MUSIC_DATABASE_PREFIX + "PCA/"
PCA_PIPELINE         = "pca_pipeline.pkl"
PCA_X_PCA            = "X_pca.csv"

TARGET_SR      = 22050
CLIP_DURATION  = 30
N_FFT          = 2048
HOP            = 512
IMAGE_NX       = 432
IMAGE_NY       = 288

# commentaire  

# CONFIG — MODE BATCH (colonne 2)
N_MUSIC_FILES   = 20                          # nb max de fichiers en file d'attente
M_DISPLAY_ROWS  = 12                          # nb de lignes affichées dans liste_music
TIME_THRESHOLD  = 15                          # début du segment analysé (s)
TIME_SEGMENT    = 30                          # durée du segment analysé (s)
FEATURES_USER_MERGED_CSV = MUSIC_USER_PREFIX + "features_music_user.csv"  # fusion de tous les CSV /features
SPECTRO_USER_MERGED_CSV  = MUSIC_USER_PREFIX + "spectro_music_user.csv"   # fusion de tous les CSV /spectro
BATCH_MAX_WORKERS = 4   # nb de fichiers analysés en parallèle (threads I/O-bound : appels API)
DEFAULT_VOLUME_PCT = 50 # volume de lecture par défaut (%)


# HELPERS — AUDIO
from botocore.exceptions import BotoCoreError, ClientError


@st.cache_data(show_spinner=False, ttl=60, max_entries=4)
def load_user_tracks_s3(bucket: str) -> pd.DataFrame:
    return collect_user_tracks(boto3.client("s3"), bucket)

@st.cache_data(show_spinner=False)
def s3_key_exists(bucket: str, key: str) -> bool:
    s3c = boto3.client('s3')
    try:
        s3c.head_object(Bucket=bucket, Key=key)
        return True
    except ClientError as e:
        if e.response['Error']['Code'] == '404':
            return False
        raise

@st.cache_data(show_spinner=False)
def list_s3_subdirectories_sorted(bucket_name: str, prefix: str):
    s3c = boto3.client('s3')
    paginator = s3c.get_paginator('list_objects_v2')
    if prefix and not prefix.endswith('/'):
        prefix += '/'
    result = paginator.paginate(Bucket=bucket_name, Prefix=prefix, Delimiter='/')
    subdirs = []
    for page in result:
        if 'CommonPrefixes' in page:
            for cp in page['CommonPrefixes']:
                full_path = cp['Prefix']
                subdir_name = full_path.rstrip('/').split('/')[-1]
                subdirs.append(subdir_name)
    return sorted(subdirs)

@st.cache_data(show_spinner=False)
def list_genres() -> list:
    return list_s3_subdirectories_sorted(BUCKET, GENRES_PREFIX)

@st.cache_data(show_spinner=False)
def list_tracks(genre: str) -> list:
    s3c = boto3.client('s3')
    prefix = f"{GENRES_PREFIX}{genre}/"
    paginator = s3c.get_paginator('list_objects_v2')
    pages = paginator.paginate(Bucket=BUCKET, Prefix=prefix)
    tracks = []
    for page in pages:
        if 'Contents' in page:
            for obj in page['Contents']:
                key = obj['Key']
                if key.endswith('.wav'):
                    tracks.append(key.split('/')[-1].rsplit('.', 1)[0])
    return sorted(tracks)

@st.cache_data(show_spinner=False)
def load_audio_s3(s3_key: str) -> tuple:
    s3c = boto3.client('s3')
    obj = s3c.get_object(Bucket=BUCKET, Key=s3_key)
    audio_bytes_data = obj['Body'].read()
    audio_buffer = io.BytesIO(audio_bytes_data)
    y, sr = librosa.load(audio_buffer, sr=None)
    return y, sr

def trim_audio(y, sr) -> np.ndarray:
    audio_trimmed, _ = librosa.effects.trim(y)
    return audio_trimmed

def preprocess_signal(y, sr) -> tuple:
    y_trimmed, _ = librosa.effects.trim(y)
    n_samples = int(CLIP_DURATION * TARGET_SR)
    y_resampled = librosa.resample(y_trimmed, orig_sr=sr, target_sr=TARGET_SR)
    y_clip = y_resampled[:n_samples] if len(y_resampled) >= n_samples else np.pad(
        y_resampled, (0, n_samples - len(y_resampled))
    )
    return y_clip, TARGET_SR

def compute_features(y, sr, filename: str = 'user.file') -> pd.DataFrame:
    features, column_names = [], []
    features.append(filename); column_names.append('filename')
    features.append(len(y));      column_names.append('length')

    chroma             = librosa.feature.chroma_stft(y=y, sr=sr)
    rms                = librosa.feature.rms(y=y)
    spectral_centroid  = librosa.feature.spectral_centroid(y=y, sr=sr)
    spectral_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    rolloff            = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
    zero_crossing_rate = librosa.feature.zero_crossing_rate(y)
    harmony, perceptr  = librosa.effects.hpss(y)
    tempo, _           = librosa.beat.beat_track(y=y, sr=sr)
    mfccs              = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)

    feature_dict = {
        'chroma_stft': chroma, 'rms': rms,
        'spectral_centroid': spectral_centroid,
        'spectral_bandwidth': spectral_bandwidth,
        'rolloff': rolloff, 'zero_crossing_rate': zero_crossing_rate,
        'harmony': harmony, 'perceptr': perceptr,
    }
    for name, data in feature_dict.items():
        features.extend([data.mean(), data.var()])
        column_names.extend([f'{name}_mean', f'{name}_var'])

    features.append(float(tempo) if np.isscalar(tempo) else tempo.mean())
    column_names.append('tempo')

    for idx, x in enumerate(mfccs):
        features.extend([np.mean(x), np.var(x)])
        column_names.extend([f"mfcc{idx+1}_mean", f"mfcc{idx+1}_var"])

    features.append('user'); column_names.append('label')

    df_features = pd.DataFrame(columns=column_names)
    df_features.loc[0] = features
    return df_features

def compute_melspectrogram(y, sr) -> np.ndarray:
    spect = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=N_FFT, hop_length=HOP)
    spect = librosa.power_to_db(spect, ref=np.max)
    spect.resize(IMAGE_NY, IMAGE_NX, refcheck=False)
    return spect

def audio_bytes_s3(s3_key: str) -> bytes:
    s3c = boto3.client('s3')
    obj = s3c.get_object(Bucket=BUCKET, Key=s3_key)
    return obj['Body'].read()

def image_to_base64(img):
    i_bytes = io.BytesIO()
    img.save(i_bytes, format="PNG")
    i_bytes.seek(0)
    return base64.b64encode(i_bytes.getvalue()).decode("utf-8")


# HELPERS — VISUALISATION
def fig_waveform(y_bytes: bytes, sr: int, title: str) -> plt.Figure:
    y = np.frombuffer(y_bytes, dtype=np.float32)
    fig, ax = plt.subplots(figsize=(10, 2))
    librosa.display.waveshow(y=y, sr=sr, color="royalblue", ax=ax)
    ax.set_title(title, fontsize=12)
    ax.set_xlabel("Temps (s)")
    ax.set_ylabel("Amplitude")
    fig.tight_layout()
    return fig

def fig_spectrogram(y_bytes: bytes, sr: int, n_fft: int, hop_length: int, title: str) -> plt.Figure:
    y = np.frombuffer(y_bytes, dtype=np.float32)
    D  = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))
    DB = librosa.amplitude_to_db(D, ref=np.max)
    fig, ax = plt.subplots(figsize=(10, 3))
    img = librosa.display.specshow(
        DB, sr=sr, hop_length=hop_length,
        x_axis="time", y_axis="log",
        cmap="inferno", ax=ax
    )
    fig.colorbar(img, ax=ax, format="%+2.0f dB")
    ax.set_title(title, fontsize=12)
    fig.tight_layout()
    return fig

def _y_bytes(y: np.ndarray) -> bytes:
    """Convertit un array float32 en bytes pour le cache."""
    return y.astype(np.float32).tobytes()

def _fig_to_png(fig: plt.Figure) -> bytes:
    """Convertit une figure matplotlib en bytes PNG."""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=100)
    plt.close(fig)
    buf.seek(0)
    return buf.read()

def _show_png(png_bytes: bytes) -> None:
    """Affiche un PNG bytes via HTML base64 — aucun re-render Streamlit."""
    b64 = base64.b64encode(png_bytes).decode()
    st.markdown(
        f'<img src="data:image/png;base64,{b64}" style="width:100%;display:block;margin-bottom:0.4rem">',
        unsafe_allow_html=True
    )


# HELPERS — MLFLOW
@st.cache_data(show_spinner=False)
def list_mlflow_models(tracking_uri: str) -> list:
    try:
        mlflow.set_tracking_uri(tracking_uri)
        client = mlflow.MlflowClient()
        models = [m.name for m in client.search_registered_models()]
        return models if models else ["(aucun modèle trouvé)"]
    except Exception as e:
        return [f"Erreur MLflow : {e}"]

def revert_pred(prediction):
    unique_labels = LIST_GENRES
    mapping_LI = {l: unique_labels.index(l) for l in unique_labels}
    reverse_LI = {v: k for v, k in enumerate(mapping_LI)}
    return reverse_LI[prediction]


# HELPERS — PCA & RECOMMANDATIONS

@st.cache_data(show_spinner=False)
def load_pca_df_s3(PCA_PREFIX: str) -> Tuple[pd.DataFrame, Any]:
    s3c = boto3.client('s3')
    x_pca_key        = PCA_PREFIX + PCA_X_PCA
    pca_pipeline_key = PCA_PREFIX + PCA_PIPELINE

    X_pca_df     = None
    pca_pipeline = None

    try:
        obj      = s3c.get_object(Bucket=BUCKET, Key=x_pca_key)
        X_pca_df = pd.read_csv(io.BytesIO(obj['Body'].read()))
    except s3c.exceptions.NoSuchKey:
        X_pca_df = None
    except Exception as exc:
        st.error(f"Impossible de charger les coordonnées PCA : {exc}")

    try:
        obj          = s3c.get_object(Bucket=BUCKET, Key=pca_pipeline_key)
        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            pca_pipeline = pickle.load(obj['Body'])
    except s3c.exceptions.NoSuchKey:
        pca_pipeline = None
    except InconsistentVersionWarning as exc:
        st.error(
            f"Pipeline PCA incompatible : créé avec scikit-learn "
            f"{exc.original_sklearn_version}, version installée "
            f"{exc.current_sklearn_version}. Installez la version d'origine "
            "dans l'environnement du frontend ou réentraînez et republiez "
            "ensemble le pipeline PCA et X_pca.csv."
        )
    except Exception as exc:
        st.error(f"Impossible de charger le pipeline PCA : {exc}")

    return X_pca_df, pca_pipeline

def get_recommendations(df_pca, track_name, genre, n_neighbors=4):
    keywords = ["principal component", "princ_comp"]
    pc_cols = [c for c in df_pca.columns if any(k in c.lower() for k in keywords)]
    if not pc_cols or "label" not in df_pca.columns:
        return pd.DataFrame()

    genre_df = df_pca[df_pca["label"] == genre].copy()
    if genre_df.empty:
        return genre_df

    name_col_list = [c for c in df_pca.columns if c.lower() in ("filename","name","track","file")]
    if not name_col_list:
        return genre_df.head(n_neighbors)
    name_col = name_col_list[0]

    source = genre_df[genre_df[name_col].isin([track_name, f"{track_name}.wav"])]
    candidates = genre_df.drop(index=source.index)
    if source.empty:
        return genre_df.head(n_neighbors)
    if len(candidates) <= n_neighbors:
        return candidates

    nbrs = NearestNeighbors(n_neighbors=n_neighbors, metric="euclidean").fit(candidates[pc_cols].values)
    _, indices = nbrs.kneighbors(source[pc_cols].iloc[:1].values)
    return candidates.iloc[indices[0]]

def get_recommendations_my_music(df_pca, pca_pipeline, my_features_clean, genre, n_neighbors=4):
    keywords = ["principal component", "princ_comp"]
    pc_cols = [c for c in df_pca.columns if any(k in c.lower() for k in keywords)]
    if not pc_cols or "label" not in df_pca.columns:
        return pd.DataFrame()

    genre_df = df_pca[df_pca["label"] == genre].copy()
    if genre_df.empty or len(genre_df) <= n_neighbors:
        return genre_df

    name_col_list = [c for c in df_pca.columns if c.lower() in ("filename","name","track","file")]
    if not name_col_list:
        return genre_df.head(n_neighbors)

    X_my_music = pca_pipeline.transform(my_features_clean)
    X = genre_df[pc_cols].values
    nbrs = NearestNeighbors(n_neighbors=n_neighbors, metric="euclidean").fit(X)
    _, indices = nbrs.kneighbors(X_my_music)
    return genre_df.iloc[indices[0]]

def project_new_point(pca_pipeline, features):
    return pca_pipeline.transform(features)[0]


# HELPERS — API PRÉDICTION
def calcul_image_pour_CNN(y, sr):
    n_fft, hop_length, n_mels = N_FFT, HOP, 128
    y_harmonic, y_percussive = librosa.effects.hpss(y)

    def _make_img(signal):
        S = librosa.feature.melspectrogram(y=signal, sr=sr, n_fft=n_fft,
                                           hop_length=hop_length, n_mels=n_mels)
        S_db = librosa.power_to_db(S, ref=np.max)
        S_db = np.flipud(S_db)
        norm = (S_db - S_db.min()) / (S_db.max() - S_db.min() + 1e-8)
        return Image.fromarray((norm * 255).astype(np.uint8), mode="L").resize(
            (256, 128), Image.Resampling.LANCZOS
        )

    img_h = _make_img(y_harmonic)
    img_p = _make_img(y_percussive)

    S_base = librosa.feature.melspectrogram(y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels)
    S_DB   = np.flipud(librosa.power_to_db(S_base, ref=np.max))

    payload_spectro = {"harmo_file": image_to_base64(img_h), "percu_file": image_to_base64(img_p)}
    return payload_spectro, S_DB

def post_with_retry(url: str, payload: dict, timeout: int = 65, max_retries: int = 4):
    """POST avec retry/backoff sur 429/502/503/504 (rate limit ou Space HF en réveil)."""
    resp = None
    for attempt in range(max_retries + 1):
        resp = requests.post(url, json=payload, timeout=timeout)
        if resp.status_code not in (429, 502, 503, 504):
            break
        if attempt < max_retries:
            retry_after = resp.headers.get("Retry-After")
            delay = float(retry_after) if retry_after and retry_after.isdigit() else 2 ** (attempt + 1)
            time.sleep(min(delay, 30))
    return resp

def call_predict_api_CNN(payload_img: dict) -> int:
    try:
        resp = post_with_retry(API_MODEL_CNN_URL + 'predict-cnn', payload_img)
        resp.raise_for_status()
        return resp.json()["prediction"]
    except Exception as e:
        return f"Erreur API : {e}"

def call_predict_api(list_features_obj: list) -> str:
    features_df  = list_features_obj[0]
    num_features = features_df.iloc[0].to_dict()
    payload_f    = {"model_name": "model_dummy", "num_features": num_features}
    try:
        resp = post_with_retry(API_URL + 'predict_f', payload_f)
        resp.raise_for_status()
        return resp.json()["prediction"][0]     # take first element of list 
    except Exception as e:
        return f"Erreur API : {e}"


# HELPERS — MODE BATCH (colonne 2)
def extract_segment(y: np.ndarray, sr: int,
                     t_start: float = TIME_THRESHOLD,
                     t_dur: float = TIME_SEGMENT) -> np.ndarray:
    """Extrait un segment de t_dur secondes à partir de t_start (pad si trop court)."""
    i0 = int(t_start * sr)
    i1 = i0 + int(t_dur * sr)
    if i0 >= len(y):
        i0, i1 = 0, min(len(y), int(t_dur * sr))
    seg = y[i0:i1]
    n_target = int(t_dur * sr)
    if len(seg) < n_target:
        seg = np.pad(seg, (0, n_target - len(seg)))
    return seg.astype(np.float32)

def preprocess_and_extract_segment(y: np.ndarray, sr: int,
                                    t_start: float = TIME_THRESHOLD,
                                    t_dur: float = TIME_SEGMENT) -> tuple:
    """Trim + resample à TARGET_SR (preprocess_signal), puis extrait le segment [t_start, t_start+t_dur]."""
    y_trimmed, _ = librosa.effects.trim(y)
    y_resampled  = librosa.resample(y_trimmed, orig_sr=sr, target_sr=TARGET_SR)
    seg = extract_segment(y_resampled, TARGET_SR, t_start, t_dur)
    return seg, TARGET_SR

def _save_b64_png(b64_str: str, path: Path) -> None:
    with open(path, "wb") as f:
        f.write(base64.b64decode(b64_str))

def _remaining_slots() -> int:
    return N_MUSIC_FILES - len(st.session_state.df_user_music_temp)

def _effective_genre(row: pd.Series) -> str:
    """Genre à utiliser pour la recherche des musiques les plus proches.
    Priorité : genre_user (validé par l'utilisateur) > genre_pred_CNN > genre_pred_feat."""
    for col in ("genre_user", "genre_pred_CNN", "genre_pred_feat"):
        val = row.get(col)
        if pd.notna(val) and val in LIST_GENRES:
            return val
    return "—"

def _failed_prediction_columns(row: pd.Series) -> list[str]:
    return [
        column for column in ("genre_pred_feat", "genre_pred_CNN")
        if not isinstance(row[column], str) or row[column] not in LIST_GENRES
    ]


def _retry_failed_predictions() -> None:
    """Relance les API en échec en réutilisant les features et PNG de la session."""
    st.session_state.load_locked = True
    try:
        with st.spinner("Relance des prédictions en échec…"):
            for idx, row in st.session_state.df_user_music_temp.iterrows():
                columns = _failed_prediction_columns(row)
                if not columns:
                    continue
                name = row["name"]
                display_name = row.get("original_name", name)
                with cf.ThreadPoolExecutor(max_workers=2) as pool:
                    futures = {}
                    for column in columns:
                        try:
                            if column == "genre_pred_feat":
                                features = st.session_state.batch_features_cache.get(name)
                                if features is None or features.empty:
                                    raise ValueError("features de session manquantes")
                                future = pool.submit(call_predict_api, [features])
                            else:
                                images = st.session_state.spectro_user
                                images = images[images["name"] == name]
                                if len(images) != 1:
                                    raise ValueError("spectrogrammes de session manquants")
                                payload = {
                                    f"{kind}_file": base64.b64encode(
                                        Path(images.iloc[0][f"spectro_{kind}"]).read_bytes()
                                    ).decode("ascii")
                                    for kind in ("harmo", "percu")
                                }
                                future = pool.submit(call_predict_api_CNN, payload)
                        except (OSError, ValueError, KeyError) as exc:
                            st.error(f"Relance impossible — {display_name} ({column}) : {exc}")
                            continue
                        futures[future] = column
                    for future in cf.as_completed(futures):
                        column = futures[future]
                        prediction = future.result()
                        genre = revert_pred(prediction) if isinstance(prediction, (int, np.integer)) else prediction
                        st.session_state.df_user_music_temp.loc[idx, column] = genre
                        if not isinstance(genre, str) or genre not in LIST_GENRES:
                            st.warning(f"Prédiction toujours en échec — {display_name} ({column}) : {genre}")
            idx = st.session_state.active_row_idx
            df = st.session_state.df_user_music_temp
            if st.session_state.get("_active_played", False) and 0 <= idx < len(df):
                st.session_state.predicted_genre = _effective_genre(df.iloc[idx])
    finally:
        st.session_state.load_locked = False


def _sanitize_filename(filename: str) -> str:
    """Nettoie un nom de fichier uploadé pour un usage sûr comme clé S3 et comme valeur
    dans les colonnes filename/filename_wav des CSV : supprime les accents/diacritiques,
    remplace espaces et caractères spéciaux par des underscores. Conserve l'extension
    d'origine (en minuscules). Ex: "Mon Morceau (été) 2.wav" -> "Mon_Morceau_ete_2.wav"
    """
    stem, ext = Path(filename).stem, Path(filename).suffix.lower()
    # Décompose les caractères accentués puis retire les diacritiques (é -> e, à -> a…)
    stem = unicodedata.normalize("NFKD", stem).encode("ascii", "ignore").decode("ascii")
    # Remplace tout ce qui n'est pas alphanumérique/tiret/underscore par un underscore
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")
    if not stem:
        stem = "fichier"
    return f"{stem}{ext}"

def _analyze_one_file(name: str, tmp_dir: Path, out_dir: Path, status_q: "queue.Queue") -> dict:
    """
    Traitement complet d'UN fichier, conçu pour tourner dans un thread :
    - aucun appel st.* / session_state ici (non thread-safe) -> tout est retourné dans un dict,
      écrit dans session_state par le thread principal.
    - les 2 appels API (features / CNN) sont indépendants -> lancés en parallèle en interne.
    - status_q reçoit des messages texte consommés par le thread principal pour la barre de progression.
    """
    status_q.put(f"{name} : chargement audio…")
    y_raw, sr_raw = load_and_validate_audio(
        str(tmp_dir / name), min_duration=TIME_THRESHOLD + TIME_SEGMENT
    )
    y_trimmed = trim_audio(y_raw, sr_raw)
    validate_audio_duration(y_trimmed, sr_raw, min_duration=TIME_THRESHOLD + TIME_SEGMENT)
    y_seg, sr_seg = preprocess_and_extract_segment(y_raw, sr_raw)

    status_q.put(f"{name} : calcul des features + spectrogrammes…")
    feats_df = compute_features(y_seg, sr_seg, filename=name)
    payload_spectro, _ = calcul_image_pour_CNN(y_seg, sr_seg)

    status_q.put(f"{name} : appel API model_features + model-CNN…")
    with cf.ThreadPoolExecutor(max_workers=2) as api_pool:
        fut_feat = api_pool.submit(call_predict_api, [feats_df])
        fut_cnn  = api_pool.submit(call_predict_api_CNN, payload_spectro)
        pred_feat = fut_feat.result()
        pred_cnn  = fut_cnn.result()

    genre_feat = revert_pred(pred_feat) if isinstance(pred_feat, (int, np.integer)) else pred_feat
    genre_cnn  = revert_pred(pred_cnn) if isinstance(pred_cnn, (int, np.integer)) else pred_cnn

    status_q.put(f"{name} : génération des spectrogrammes PNG…")
    stem = Path(name).stem
    harmo_path = out_dir / f"{stem}_harmo.png"
    percu_path = out_dir / f"{stem}_percu.png"
    _save_b64_png(payload_spectro["harmo_file"], harmo_path)
    _save_b64_png(payload_spectro["percu_file"], percu_path)

    disp_spect_png = _fig_to_png(fig_spectrogram(_y_bytes(y_seg), sr_seg, N_FFT, HOP, f"Spectrogramme — {name}"))
    disp_path = out_dir / f"{stem}_spectrog_affichage.png"
    disp_path.write_bytes(disp_spect_png)

    status_q.put(f"{name} : terminé ✓")
    return {
        "name": name, "y_seg": y_seg, "sr_seg": sr_seg,
        "feats_df": feats_df,
        "genre_feat": genre_feat, "genre_cnn": genre_cnn,
        "harmo_path": str(harmo_path), "percu_path": str(percu_path),
        "disp_path": str(disp_path),
        "disp_spect_png": disp_spect_png,
    }

def _process_loaded_files(files: list) -> None:
    """Traite les fichiers reçus via [load] : sauvegarde disque, features + CNN, MAJ liste_music."""
    st.session_state.load_locked = True
    try:
        _process_loaded_files_inner(files)
    finally:
        st.session_state.load_locked = False


def _process_loaded_files_inner(files: list) -> None:
    st.session_state.analysis_errors = []
    if st.session_state.session_id is None:
        st.session_state.session_id = str(uuid.uuid4())
    st.session_state.date_heure_load = datetime.now(timezone.utc)

    tmp_dir = Path(st.session_state.batch_temp_dir) if st.session_state.batch_temp_dir \
        else Path(tempfile.mkdtemp(prefix="musicai_"))
    st.session_state.batch_temp_dir = str(tmp_dir)

    new_names = []
    original_names = []
    track_ids = []
    for f in files:
        track_id = str(uuid.uuid4())
        path = tmp_dir / f"{track_id}_{_sanitize_filename(f.name)}"
        try:
            path.write_bytes(f.read())
        except Exception as e:
            path.unlink(missing_ok=True)
            st.session_state.analysis_errors.append(f"{f.name} : {e}")
            continue
        storage_name = path.name
        new_names.append(storage_name)
        original_names.append(f.name)
        track_ids.append(track_id)

    if not new_names:
        return

    was_empty_before_load = st.session_state.df_user_music_temp.empty

    new_rows = pd.DataFrame({
        "name": new_names, "original_name": original_names, "track_id": track_ids,
        "genre_pred_feat": None,
        "genre_pred_CNN": None, "genre_user": None,
    })
    st.session_state.df_user_music_temp = pd.concat(
        [st.session_state.df_user_music_temp, new_rows], ignore_index=True
    )
    # la ligne active n'est fixée à 0 qu'une fois la 1ère ligne effectivement calculée (cf. boucle ci-dessous)
    if st.session_state.active_row_idx is None:
        st.session_state.active_row_idx = 0
    first_row_highlighted = not was_empty_before_load

    liste_ph = st.empty()
    liste_ph.dataframe(st.session_state.df_user_music_temp.drop(columns=["name", "track_id"]), hide_index=True, width='stretch')

    out_dir = tmp_dir / "spectros"
    out_dir.mkdir(exist_ok=True)

    n_files = len(new_names)
    progress = st.progress(0.0, text=f"Analyse de {n_files} fichier(s)…")
    done = 0
    status_q: "queue.Queue[str]" = queue.Queue()
    last_status = ""

    # les fichiers sont soumis en une fois -> pendant l'attente des 2 appels API d'un fichier,
    # les autres fichiers avancent en parallèle (preprocessing + leurs propres appels API)
    with cf.ThreadPoolExecutor(max_workers=min(BATCH_MAX_WORKERS, n_files)) as pool:
        futures = {pool.submit(_analyze_one_file, name, tmp_dir, out_dir, status_q): name for name in new_names}
        pending = set(futures)

        while pending:
            done_now, pending = cf.wait(pending, timeout=0.25, return_when=cf.FIRST_COMPLETED)

            # affiche l'action en cours (dernier message publié par les threads), même sans fichier terminé
            while not status_q.empty():
                last_status = status_q.get_nowait()
            if not done_now and last_status:
                progress.progress(done / n_files, text=f"{done}/{n_files} — {last_status}")

            for future in done_now:
                name = futures[future]
                try:
                    r = future.result()
                except Exception as e:
                    idx = st.session_state.df_user_music_temp.index[
                        st.session_state.df_user_music_temp["name"] == name][0]
                    original_name = st.session_state.df_user_music_temp.loc[idx, "original_name"]
                    st.session_state.analysis_errors.append(f"{original_name} : {e}")
                    if idx < st.session_state.active_row_idx:
                        st.session_state.active_row_idx -= 1
                    st.session_state.df_user_music_temp = (
                        st.session_state.df_user_music_temp.drop(index=idx).reset_index(drop=True)
                    )
                    (tmp_dir / name).unlink(missing_ok=True)
                    for suffix in ("harmo", "percu", "spectrog_affichage"):
                        (out_dir / f"{Path(name).stem}_{suffix}.png").unlink(missing_ok=True)
                    done += 1
                    progress.progress(done / n_files, text=f"{done}/{n_files} — échec sur {name}")
                    continue

                # à partir d'ici : uniquement des écritures dans session_state, faites depuis le thread principal
                idx = st.session_state.df_user_music_temp.index[
                    st.session_state.df_user_music_temp["name"] == r["name"]][0]
                st.session_state.df_user_music_temp.loc[idx, "genre_pred_feat"] = r["genre_feat"]
                st.session_state.df_user_music_temp.loc[idx, "genre_pred_CNN"]  = r["genre_cnn"]

                feats_row = r["feats_df"].copy()
                feats_row["user_name"]  = st.session_state.user_name
                feats_row["date_heure"] = st.session_state.date_heure_load
                feats_row["session_id"] = st.session_state.session_id
                st.session_state.features_user_temp = pd.concat(
                    [st.session_state.features_user_temp, feats_row], ignore_index=True
                )

                st.session_state.spectro_user = pd.concat([
                    st.session_state.spectro_user,
                    pd.DataFrame([{"name": r["name"], "spectro_percu": r["percu_path"],
                                    "spectro_harmo": r["harmo_path"], "spectro_disp": r["disp_path"]}])
                ], ignore_index=True)

                st.session_state.batch_display_spectro_cache[r["name"]] = r["disp_spect_png"]
                st.session_state.batch_audio_cache[r["name"]] = (r["y_seg"], r["sr_seg"])
                st.session_state.batch_features_cache[r["name"]] = r["feats_df"]

                if not first_row_highlighted:
                    st.session_state.active_row_idx = idx
                    first_row_highlighted = True

                done += 1
                progress.progress(done / n_files, text=f"{done}/{n_files} analysés — dernier : {r['name']}")
                liste_ph.dataframe(st.session_state.df_user_music_temp.drop(columns=["name", "track_id"]), hide_index=True, width='stretch')

    progress.empty()
    if st.session_state.df_user_music_temp.empty:
        st.session_state.active_row_idx = 0


def _play_active_row() -> None:
    idx = st.session_state.active_row_idx
    df = st.session_state.df_user_music_temp
    if idx is None or idx >= len(df):
        return
    row = df.iloc[idx]
    name = row["name"]
    display_name = row.get("original_name", name)
    y_seg, sr = st.session_state.batch_audio_cache.get(name, (None, None))
    if y_seg is None:
        fpath = Path(st.session_state.batch_temp_dir) / name
        y_raw, sr_raw = librosa.load(str(fpath), sr=None)
        y_seg, sr = preprocess_and_extract_segment(y_raw, sr_raw)

    buf = io.BytesIO()
    volume = DEFAULT_VOLUME_PCT / 100.0
    y_out = np.clip(y_seg * volume, -1.0, 1.0).astype(np.float32)
    sf.write(buf, y_out, sr, format="WAV")
    st.session_state.batch_play_audio = buf.getvalue()
    st.session_state.fig_batch_wave = _fig_to_png(fig_waveform(_y_bytes(y_seg), sr, f"Forme d'onde — {display_name}"))

    disp_png = st.session_state.batch_display_spectro_cache.get(name)
    if disp_png is None:
        disp_path = Path(st.session_state.batch_temp_dir) / "spectros" / f"{Path(name).stem}_spectrog_affichage.png"
        if disp_path.exists():
            disp_png = disp_path.read_bytes()
        else:
            disp_png = _fig_to_png(fig_spectrogram(_y_bytes(y_seg), sr, N_FFT, HOP, f"Spectrogramme — {name}"))
        st.session_state.batch_display_spectro_cache[name] = disp_png
    st.session_state.fig_batch_spect = disp_png
    st.session_state["_active_played"] = True

    # Réutilisation par le module Recommandations (colonne 3) qui s'appuie sur
    # my_features / predicted_genre / fig_my_* — on les repointe vers la ligne active.
    st.session_state.fig_my_wave  = st.session_state.fig_batch_wave
    st.session_state.fig_my_spect = st.session_state.fig_batch_spect
    st.session_state.my_show_visu = True
    st.session_state.my_y  = y_seg
    st.session_state.my_sr = sr
    st.session_state.my_features = st.session_state.batch_features_cache.get(name)
    st.session_state.predicted_genre = _effective_genre(df.iloc[idx])

def _append_df_to_s3_csv(s3_client, bucket: str, key: str, df_new: pd.DataFrame) -> None:
    """Ajoute df_new au CSV S3 `key` (lecture existant + concat + écriture). Ne jamais écraser :
    si le fichier existe déjà, ses lignes sont préservées et les nouvelles y sont ajoutées."""
    if df_new.empty:
        return
    try:
        obj = s3_client.get_object(Bucket=bucket, Key=key)
        df_existing = pd.read_csv(io.BytesIO(obj['Body'].read()))
        df_out = pd.concat([df_existing, df_new], ignore_index=True)
    except ClientError as e:
        if e.response['Error']['Code'] in ('NoSuchKey', '404'):
            df_out = df_new
        else:
            raise
    csv_buf = io.StringIO()
    df_out.to_csv(csv_buf, index=False)
    s3_client.put_object(Bucket=bucket, Key=key, Body=csv_buf.getvalue())


def _save_one_tagged_row(s3c, row: pd.Series, feats: pd.DataFrame, spectro: pd.DataFrame) -> None:
    name = row["name"]
    track_id = row["track_id"]
    feature_rows = feats[feats["filename"] == name].copy()
    spectro_rows = spectro[spectro["name"] == name]
    if len(feature_rows) != 1 or len(spectro_rows) != 1:
        raise ValueError(f"Données d'analyse incomplètes pour {row['original_name']}")
    y_seg, sr_seg = st.session_state.batch_audio_cache.get(name, (None, None))
    if y_seg is None:
        raise ValueError(f"Audio analysé manquant pour {row['original_name']}")

    image_row = spectro_rows.iloc[0]
    image_keys = {
        kind: f"{SPECTRO_USER_PREFIX}{track_id}_{kind}.png"
        for kind in ("percu", "harmo", "disp")
    }
    wav_key = f"{MUSIC_FILES_PREFIX}{track_id}.wav"
    original_path = Path(st.session_state.batch_temp_dir) / name
    original_key = f"{ORIGINAL_MUSIC_PREFIX}{track_id}{original_path.suffix.lower()}"
    feature_key = f"{FEATURES_USER_PREFIX}features_track_{track_id}.csv"
    spectro_key = f"{SPECTRO_CSV_PREFIX}spectro_track_{track_id}.csv"
    commit_key = f"{INGESTION_COMMIT_PREFIX}{track_id}.json"
    try:
        existing = s3c.get_object(Bucket=BUCKET, Key=commit_key)
    except ClientError as e:
        if e.response["Error"]["Code"] not in ("NoSuchKey", "404"):
            raise
    else:
        marker = json.loads(existing["Body"].read())
        expected = {"track_id": track_id, "features": feature_key, "spectro": spectro_key}
        if marker == {**expected, "original": original_key}:
            return
        if marker != expected:
            raise ValueError(f"Marqueur d'ingestion incohérent pour {track_id}")
        if not original_path.is_file():
            raise FileNotFoundError(f"Fichier audio original manquant pour {row['original_name']}")
        s3c.upload_file(str(original_path), BUCKET, original_key)
        s3c.put_object(
            Bucket=BUCKET, Key=commit_key,
            Body=json.dumps({**expected, "original": original_key}),
            ContentType="application/json",
        )
        return
    if not original_path.is_file():
        raise FileNotFoundError(f"Fichier audio original manquant pour {row['original_name']}")
    metadata = {
        "track_id": track_id,
        "session_id": st.session_state.session_id,
        "original_name": row["original_name"],
        "genre_user": row["genre_user"],
        "genre_pred_feat": row["genre_pred_feat"],
        "genre_pred_CNN": row["genre_pred_CNN"],
        "pipeline_version": "1",
    }
    for key, value in metadata.items():
        feature_rows[key] = value
    feature_rows["label"] = row["genre_user"]
    spectro_output = pd.DataFrame([{
        **metadata,
        "user_name": feature_rows.iloc[0]["user_name"],
        "date_heure": feature_rows.iloc[0]["date_heure"],
        "filename": Path(image_keys["disp"]).name,
        "label": row["genre_user"],
        "filename_wav": Path(wav_key).name,
        "path_harmo": image_keys["harmo"],
        "path_percu": image_keys["percu"],
        "path": image_keys["disp"],
        "path_wav": wav_key,
    }])

    wav_buf = io.BytesIO()
    sf.write(wav_buf, y_seg, sr_seg, format="WAV")
    s3c.upload_file(str(original_path), BUCKET, original_key)
    s3c.put_object(Bucket=BUCKET, Key=wav_key, Body=wav_buf.getvalue())
    for kind, key in image_keys.items():
        s3c.upload_file(image_row[f"spectro_{kind}"], BUCKET, key)
    for key, frame in ((feature_key, feature_rows), (spectro_key, spectro_output)):
        s3c.put_object(Bucket=BUCKET, Key=key, Body=frame.to_csv(index=False).encode("utf-8"))
    s3c.put_object(
        Bucket=BUCKET, Key=commit_key,
        Body=json.dumps({
            "track_id": track_id, "features": feature_key, "spectro": spectro_key, "original": original_key,
        }),
        ContentType="application/json",
    )


def _save_tagged_rows() -> None:
    """Sauvegarde chaque morceau indépendamment et ne purge que les enregistrements terminés."""
    df = st.session_state.df_user_music_temp
    tagged_mask = df["genre_user"].notna() & (df["genre_user"] != "")
    if not tagged_mask.any():
        return
    feats = st.session_state.features_user_temp
    spectro = st.session_state.spectro_user
    tmp_dir = Path(st.session_state.batch_temp_dir)
    names_transfer = []
    s3c = boto3.client("s3")
    for _, row in df[tagged_mask].iterrows():
        try:
            _save_one_tagged_row(s3c, row, feats, spectro)
        except Exception as e:
            st.error(f"Erreur lors de la sauvegarde de {row['original_name']} : {e}. Réessayez.")
            break
        names_transfer.append(row["name"])
    if not names_transfer:
        return

    spectro_transfer_paths = spectro[spectro["name"].isin(names_transfer)]
    st.session_state.df_user_music_temp = df[~df["name"].isin(names_transfer)].reset_index(drop=True)
    st.session_state.features_user_temp = feats[~feats["filename"].isin(names_transfer)].reset_index(drop=True)
    st.session_state.spectro_user = spectro[~spectro["name"].isin(names_transfer)].reset_index(drop=True)

    for name in names_transfer:
        # fichier musique temporaire
        (tmp_dir / name).unlink(missing_ok=True)
        # caches mémoire
        st.session_state.batch_audio_cache.pop(name, None)
        st.session_state.batch_features_cache.pop(name, None)
        st.session_state.batch_display_spectro_cache.pop(name, None)
        # spectrogramme d'affichage sur disque
        (tmp_dir / "spectros" / f"{Path(name).stem}_spectrog_affichage.png").unlink(missing_ok=True)

    # fichiers spectrogrammes CNN (percussif + harmonique) sur disque
    for _, r in spectro_transfer_paths.iterrows():
        Path(r["spectro_percu"]).unlink(missing_ok=True)
        Path(r["spectro_harmo"]).unlink(missing_ok=True)

    st.session_state.active_row_idx  = 0
    st.session_state["_active_played"] = False
    st.session_state.load_locked     = False   # au moins un fichier sauvé -> [load] réactivable
    st.session_state.batch_play_audio = None
    # purge des affichages forme d'onde / spectrogramme (batch + colonne 'ma musique', repointée par _play_active_row)
    st.session_state.fig_batch_wave  = None
    st.session_state.fig_batch_spect = None
    st.session_state.fig_my_wave     = None
    st.session_state.fig_my_spect    = None
    st.session_state.my_show_visu    = False
    st.session_state.my_y            = None
    st.session_state.my_sr           = None
    st.session_state.my_features     = None
    st.session_state.predicted_genre = "—"
    # NB : st.session_state.user_name (clé du text_input) n'est volontairement pas touché ici,
    # afin que le nom saisi reste renseigné pour les prochains chargements de la même session.
    st.success(f"{len(names_transfer)} fichier(s) sauvegardé(s) sur S3 (utilisateur : {st.session_state.user_name}).")


def _is_committed_csv(s3_client, key: str) -> bool:
    match = re.fullmatch(r"(?:features|spectro)_track_([0-9a-f-]{36})\.csv", Path(key).name)
    if not match:
        return True
    try:
        s3_client.head_object(Bucket=BUCKET, Key=f"{INGESTION_COMMIT_PREFIX}{match.group(1)}.json")
    except ClientError as e:
        if e.response["Error"]["Code"] in ("404", "NoSuchKey"):
            return False
        raise
    return True


def merge_session_csvs(s3_client, prefix: str, merged_key: str) -> int:
    """
    Fusionne les CSV historiques et les CSV par morceau dont le marqueur existe.
    À exécuter ponctuellement : deux fusions simultanées réécrivent le même catalogue.
    """
    keys = []
    paginator = s3_client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=BUCKET, Prefix=prefix):
        for obj in page.get("Contents", []):
            if obj["Key"].endswith(".csv") and _is_committed_csv(s3_client, obj["Key"]):
                keys.append(obj["Key"])
    if not keys:
        return 0

    dfs = []
    for key in keys:
        obj = s3_client.get_object(Bucket=BUCKET, Key=key)
        dfs.append(pd.read_csv(io.BytesIO(obj["Body"].read())))
    df_merged = pd.concat(dfs, ignore_index=True)

    buf = io.StringIO()
    df_merged.to_csv(buf, index=False)
    s3_client.put_object(Bucket=BUCKET, Key=merged_key, Body=buf.getvalue())
    return len(keys)


def _render_admin_sidebar():
    """Fusion manuelle des catalogues CSV par session (features + spectro) en un fichier unique."""
    with st.sidebar.expander("🛠 Administration — fusion des catalogues"):
        st.caption("Fusionne tous les CSV par session en un seul fichier consolidé sur S3.")
        if st.button("🔀 Fusionner features_music_user.csv", key="btn_merge_features"):
            try:
                n = merge_session_csvs(boto3.client('s3'), FEATURES_USER_PREFIX, FEATURES_USER_MERGED_CSV)
                st.success(f"{n} fichier(s) de session fusionné(s) dans {FEATURES_USER_MERGED_CSV}.")
            except Exception as e:
                st.error(f"Erreur lors de la fusion : {e}")
        if st.button("🔀 Fusionner spectro_music_user.csv", key="btn_merge_spectro"):
            try:
                n = merge_session_csvs(boto3.client('s3'), SPECTRO_CSV_PREFIX, SPECTRO_USER_MERGED_CSV)
                st.success(f"{n} fichier(s) de session fusionné(s) dans {SPECTRO_USER_MERGED_CSV}.")
            except Exception as e:
                st.error(f"Erreur lors de la fusion : {e}")


# PAGE CONFIG & STYLE
st.set_page_config(
    page_title="MusicAI — Genre Classification",
    page_icon="🎵",
    layout="wide",
)

# Invalider les figures corrompues en session state (guard)
for _fk in ['fig_db_wave','fig_db_spect','fig_my_wave','fig_my_spect',
            'fig_dbrec_wave','fig_dbrec_spect','fig_myrec_wave','fig_myrec_spect']:
    if _fk in st.session_state and not isinstance(st.session_state.get(_fk), (bytes, type(None))):
        del st.session_state[_fk]

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;700;800&family=DM+Mono:wght@400;500&display=swap');
  html, body, [class*="css"] { font-family: 'Syne', sans-serif; }
  code, .stCode { font-family: 'DM Mono', monospace; }

  /* ── Espaces globaux réduits ── */
  .block-container {
      padding-top: 0.4rem !important;
      padding-bottom: 0.4rem !important;
  }
  h1 { margin-top: 0.3rem !important; margin-bottom: 0.3rem !important; }
  h2, h3 { margin-top: 0.2rem !important; margin-bottom: 0.2rem !important; }

  /* Réduit l'espace autour des dividers */
  hr { margin: 0.4rem 0 !important; }

  /* Réduit l'espace entre widgets Streamlit */
  [data-testid="stVerticalBlock"] > [data-testid="stVerticalBlock"] {
      gap: 0.3rem !important;
  }
  div[data-testid="stVerticalBlockBorderWrapper"] {
      padding: 0 !important;
  }

  /* Paragraphes intro */
  [data-testid="stMarkdownContainer"] p { margin-bottom: 0.3rem !important; }

  /* ── Labels de section ── */
  .section-title {
      font-size: 0.68rem;
      font-weight: 700;
      letter-spacing: 0.16em;
      text-transform: uppercase;
      color: #7c6af7;
      margin-bottom: 0.25rem !important;
      margin-top: 0.1rem !important;
  }

  /* ── Badges genre prédit — centrés, même ligne ── */
  .badge-row {
      display: flex;
      flex-direction: row;
      gap: 0.6rem;
      align-items: center;
      justify-content: center;
      flex-wrap: wrap;
      margin-top: 0.3rem;
      margin-bottom: 0.3rem;
  }
  /* Aligne le bouton Prédire avec les badges */
  [data-testid='stColumns'] [data-testid='stVerticalBlock'] {
      display: flex;
      flex-direction: column;
      justify-content: center;
  }
  .predicted-badge {
      font-size: 1rem;
      font-weight: 800;
      color: #a78bfa;
      background: #1a1730;
      border: 2px solid #7c6af7;
      border-radius: 8px;
      padding: 0.2rem 0.5rem;
      display: inline-block;
      white-space: nowrap;
      max-width: 100%;
      overflow: hidden;
      text-overflow: ellipsis;
  }
  .badge-label {
      font-size: 0.6rem;
      color: #7c6af7;
      letter-spacing: 0.1em;
      text-transform: uppercase;
      display: block;
      text-align: center;
      margin-bottom: 0.1rem;
  }

  /* ── Séparateur ancre visualisation ── */
  .visu-anchor {
      border-top: 1px solid #2a2a3a;
      margin-top: 1rem;
      margin-bottom: 0.4rem;
  }

  /* ── Section box ── */
  .section-box {
      background: #0f0f14;
      border: 1px solid #2a2a3a;
      border-radius: 10px;
      padding: 0.7rem 1rem;
      margin-bottom: 0.6rem;
  }

  /* Figures matplotlib : moins de marge */
  [data-testid="stImage"] { margin-top: 0 !important; margin-bottom: 0 !important; }
</style>
""", unsafe_allow_html=True)


# EN-TÊTE
head_col1, head_col2 = st.columns([3, 1])
with head_col1:
    st.markdown("# 🎵 MusicAI — Analyse & Classification de Genre Musical")
    st.markdown("🎧 Déposez un son. Découvrez son genre. Explorez ce qui lui ressemble.")
with head_col2:
    st.text_input(
        "Utilisateur",
        key="user_name",
        placeholder="please write your user name",
        help="please write your user name",
    )
st.divider()
if os.getenv("ENABLE_CATALOG_ADMIN", "").lower() == "true":
    _render_admin_sidebar()



# SESSION STATE
_defaults = {
    "db_audio_bytes": None, "my_audio_bytes": None, "rec_audio_bytes": None,
    "my_payload_spectro": None,
    "predicted_genre": "—", "predicted_genre_feat": "—", "predicted_genre_CNN": "—",
    "my_y": None, "my_sr": None, "my_user_S_DB": None,
    "db_y": None, "db_sr": None,
    "rec_y": None, "rec_sr": None,
    "my_features": None, "my_coords_pca": None,
    "db_show_visu": False,
    "rec_show_visu": False,
    "db_rec_show_visu": False,
    "db_rec_audio_bytes": None,
    "db_rec_y": None, "db_rec_sr": None,
    "my_rec_show_visu": False,
    "my_rec_audio_bytes": None,
    "my_rec_y": None, "my_rec_sr": None,
    "fig_db_wave": None, "fig_db_spect": None,
    "fig_my_wave": None, "fig_my_spect": None,
    "fig_dbrec_wave": None, "fig_dbrec_spect": None,
    "fig_myrec_wave": None, "fig_myrec_spect": None,
    "my_show_visu": False,
    # — mode batch colonne 2 —
    "user_name": "",
    "session_id": None,
    "date_heure_load": None,
    "df_user_music_temp": pd.DataFrame(columns=["name", "original_name", "track_id", "genre_pred_feat", "genre_pred_CNN", "genre_user"]),
    "features_user_temp": pd.DataFrame(),
    "spectro_user": pd.DataFrame(columns=["name", "spectro_percu", "spectro_harmo"]),
    "batch_temp_dir": None,
    "load_locked": False,
    "analysis_errors": [],
    "show_uploader": False,
    "active_row_idx": 0,
    "batch_audio_cache": {},
    "batch_features_cache": {},
    "batch_display_spectro_cache": {},
    "batch_play_audio": None,
    "fig_batch_wave": None,
    "fig_batch_spect": None,
    "_active_played": False,
}
for k, v in _defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

_pending = st.session_state.df_user_music_temp
if "original_name" not in _pending.columns:
    _pending["original_name"] = _pending["name"]
if "track_id" not in _pending.columns:
    _pending["track_id"] = [str(uuid.uuid4()) for _ in range(len(_pending))]


# SIDEBAR
def wake_space(name: str, base_url: str, timeout_s: int = 180) -> bool:
    """Ping /health jusqu'à réponse de l'API (réveil d'un Space HF endormi)."""
    base = base_url.rstrip("/") + "/"
    deadline = time.time() + timeout_s
    with st.sidebar.status(f"Réveil {name}…", expanded=False) as status:
        while time.time() < deadline:
            try:
                r = requests.get(base + "health", timeout=15)
                ctype = r.headers.get("content-type", "")
                # 200 JSON ou 404/405 = l'app tourne ; page HTML 200 / 429 / 5xx = encore en démarrage
                if (r.status_code == 200 and "json" in ctype) or r.status_code in (404, 405, 422):
                    status.update(label=f"✅ {name} actif", state="complete")
                    return True
            except requests.RequestException:
                pass
            time.sleep(5)
        status.update(label=f"❌ {name} : pas de réponse", state="error")
    return False


def _render_version_info(path: Path) -> None:
    try:
        info = json.loads(path.read_text(encoding="utf-8"))
        version = info["version"]
        if not isinstance(version, str) or not re.fullmatch(
            r"(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)", version,
        ):
            raise ValueError("version attendue au format MAJOR.MINOR.PATCH")
        description, project_url = info["description"], info["project_url"]
        if (
            not isinstance(description, str) or not description
            or not isinstance(project_url, str) or not project_url.startswith("https://")
        ):
            raise ValueError("description ou lien de projet invalide")
        commit, commit_date = info["commit"], info["commit_date"]
        if commit is None and commit_date is None:
            updated = "Développement local — date du commit déployé non renseignée"
        else:
            if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", commit):
                raise ValueError("identifiant de commit invalide")
            date = datetime.fromisoformat(commit_date)
            if date.tzinfo is None:
                raise ValueError("fuseau horaire du commit manquant")
            updated = f"Mise à jour : {date.astimezone(timezone.utc):%d/%m/%Y %H:%M} UTC · commit `{commit[:8]}`"
    except (OSError, ValueError, TypeError, KeyError) as exc:
        st.error(f"Informations de version indisponibles : {exc}")
        return
    st.caption(f"Version : **{version}**")
    st.caption(updated)
    st.caption(f"{description}\n\n[{project_url}]({project_url})")


with st.sidebar:
    st.markdown("### ⚙️ Paramètres spectrogramme")
    n_fft = st.selectbox("n_fft", [512, 1024, 2048, 4096, 8192], index=2)
    hop_length = st.selectbox("hop_length", [128, 256, 512, 1024, 2048, 4096], index=2)
    st.markdown("---")
    st.markdown("### 🔗 MLflow")
    mlflow_uri = st.text_input("Adresse MLflow", value=MLFLOW_URI)
    st.markdown("---")
    st.markdown("### ⏰ Réveil des Spaces")
    _spaces = {
        "MLflow": MLFLOW_URI,
        "API features": API_URL,
        "API CNN": API_MODEL_CNN_URL,
        "API calcul": API_CALCUL_URL,
    }
    for _name, _url in _spaces.items():
        if st.button(f"Réveiller {_name}", key=f"wake_{_name}", disabled=not _url, width='stretch'):
            wake_space(_name, _url)
    if st.button("Tout réveiller", key="wake_all", width='stretch'):
        # MLflow d'abord : l'API features charge le modèle depuis MLflow au démarrage
        for _name, _url in _spaces.items():
            if _url:
                wake_space(_name, _url)
    st.divider()
    _render_version_info(Path(__file__).with_name("version.json"))


# CHARGEMENT PCA (une seule fois par session)
X_pca_df, pca_pipeline = load_pca_df_s3(PCA_PREFIX)
df_pca = X_pca_df if X_pca_df is not None else pd.DataFrame()
user_catalog_available = True
try:
    user_tracks = load_user_tracks_s3(BUCKET)
except (BotoCoreError, ClientError, ValueError, KeyError, TypeError) as exc:
    st.error(f"Catalogue utilisateur ETL indisponible : {exc}")
    user_tracks = pd.DataFrame()
    user_catalog_available = False
if not user_tracks.empty:
    if pca_pipeline is None:
        st.warning("Morceaux utilisateur disponibles à l'écoute, mais projection PCA indisponible sans pipeline compatible.")
    else:
        try:
            df_pca = append_user_pca(df_pca, user_tracks, pca_pipeline)
        except (ValueError, KeyError, TypeError) as exc:
            st.error(f"Projection PCA des morceaux utilisateur impossible : {exc}")


def _database_track_label(track: str) -> str:
    if not user_tracks.empty:
        filename = track if track.endswith(".wav") else f"{track}.wav"
        match = user_tracks[user_tracks["filename"] == filename]
        if not match.empty:
            row = match.iloc[0]
            return f"{row['original_name']} [user {row['track_id'][:8]}]"
    return track


def _database_audio_key(genre: str, track: str) -> str:
    filename = track if track.endswith(".wav") else f"{track}.wav"
    if not user_tracks.empty:
        match = user_tracks[(user_tracks["filename"] == filename) & (user_tracks["label"] == genre)]
        if not match.empty:
            return match.iloc[0]["audio_key"]
    return f"{GENRES_PREFIX}{genre}/{filename}"


# RANGÉE HAUTE — Sélection / Upload / Recommandations
row1_col1, row1_col2, row1_col3 = st.columns([1, 1, 1], gap="small")

# RANGÉE HAUTE COL 1 — Base de données
def _ctrl_db():
    st.markdown('<div class="section-title">📂 Sélection — Base de données</div>', unsafe_allow_html=True)

    st.button(
        "Actualiser le catalogue", key="refresh_database_catalog",
        help="Relire les morceaux publiés par l'ETL, sans relancer les API ni écrire sur S3.",
        on_click=load_user_tracks_s3.clear, width="stretch",
    )
    if user_catalog_available:
        st.caption(f"{len(user_tracks)} morceau(x) utilisateur publié(s) par l'ETL.")
    else:
        st.caption("Catalogue utilisateur indisponible ; seule la base GTZAN est affichée.")
    genres = sorted(set(list_genres()) | (set(user_tracks["label"]) if not user_tracks.empty else set()))
    genre_sel = st.selectbox("Genre", genres or ["(vide)"], key="db_genre") if genres else None
    st.session_state['_genre_sel'] = genre_sel
    tracks = list_tracks(genre_sel) if genre_sel else []
    if genre_sel and not user_tracks.empty:
        tracks = [
            Path(name).stem for name in user_tracks.loc[user_tracks["label"] == genre_sel, "filename"]
        ] + tracks
    track_sel = st.selectbox("Morceau", tracks, key="db_track", format_func=_database_track_label) if tracks else None
    st.session_state['_track_sel'] = track_sel
    s3_key = _database_audio_key(genre_sel, track_sel) if genre_sel and track_sel else None

    if st.button("▶ Play", key="btn_play_db", disabled=(s3_key is None), width='stretch'):
        if s3_key and s3_key_exists(BUCKET, s3_key):
            st.session_state.db_audio_bytes = audio_bytes_s3(s3_key)
            y_db, sr_db = load_audio_s3(s3_key)
            st.session_state.db_y           = trim_audio(y_db, sr_db)
            st.session_state.db_sr          = sr_db
            st.session_state.db_show_visu   = True
            _ydb = st.session_state.db_y
            st.session_state.fig_db_wave  = _fig_to_png(fig_waveform(_y_bytes(_ydb), sr_db, f"Forme d'onde — {track_sel}"))
            st.session_state.fig_db_spect = _fig_to_png(fig_spectrogram(_y_bytes(_ydb), sr_db, N_FFT, HOP, f"Spectrogramme — {track_sel}"))
        else:
            st.error(f"Fichier introuvable : {s3_key}")

    if st.session_state.db_audio_bytes:
        st.audio(st.session_state.db_audio_bytes, format="audio/wav")


# RANGÉE HAUTE COL 2 — Batch load / retry / up / down / play / save + liste_music
def _render_liste_music():
    df = st.session_state.df_user_music_temp.reset_index(drop=True)
    if df.empty:
        st.info("Aucun fichier chargé. Renseignez votre nom puis cliquez sur [Load].")
        return

    active_idx = st.session_state.active_row_idx

    def _highlight(row):
        if row.name == active_idx:
            return ['background-color:#e0e0e0; color:#111111'] * len(row)
        return [''] * len(row)

    st.dataframe(
        df.style.apply(_highlight, axis=1),
        height=int((min(len(df), M_DISPLAY_ROWS) + 1) * 35 + 3),
        width='stretch', hide_index=True,
        column_config={
            "name":            None,
            "track_id":        None,
            "original_name":   st.column_config.TextColumn("Fichier", width="medium"),
            "genre_pred_feat": st.column_config.TextColumn("Genre (feat.)", width="small"),  # ≈ 8 caractères
            "genre_pred_CNN":  st.column_config.TextColumn("Genre (CNN)",   width="small"),
            "genre_user":      st.column_config.TextColumn("Genre (user)",  width="small"),
        },
    )

    if 0 <= active_idx < len(df):
        row = df.iloc[active_idx]
        track_id = row["track_id"]
        played = st.session_state.get("_active_played", False)
        default_genre = row["genre_pred_CNN"] if row["genre_pred_CNN"] in LIST_GENRES else LIST_GENRES[0]

        c_select, c_confirm = st.columns([3, 1])
        with c_select:
            genre_choice = st.selectbox(
                f"Genre corrigé — {row.get('original_name', row['name'])}",
                LIST_GENRES,
                index=LIST_GENRES.index(default_genre),
                key=f"genre_user_select_{track_id}",
                disabled=not played,
            )
        with c_confirm:
            st.markdown("<div style='height:1.6rem'></div>", unsafe_allow_html=True)
            if st.button("✔ Valider", key=f"btn_valider_genre_{track_id}",
                          disabled=not played, width='stretch'):
                st.session_state.df_user_music_temp.loc[active_idx, "genre_user"] = genre_choice
                st.session_state.predicted_genre = _effective_genre(st.session_state.df_user_music_temp.loc[active_idx])
                st.rerun()

        current_tag = st.session_state.df_user_music_temp.loc[active_idx, "genre_user"]
        if pd.notna(current_tag) and current_tag != "":
            st.caption(f"Genre validé pour cette ligne : **{current_tag}**")

def _ctrl_my():
    st.markdown('<div class="section-title">🎙 Vos musiques (batch)</div>', unsafe_allow_html=True)
    st.caption("Après validation et sauvegarde, le fichier audio complet, le segment analysé, le nom saisi et les résultats sont stockés sur S3.")
    for error in st.session_state.analysis_errors:
        st.warning(f"Analyse impossible : {error}")

    load_disabled = (
        not st.session_state.user_name.strip()
        or st.session_state.load_locked
        or _remaining_slots() <= 0
    )
    df = st.session_state.df_user_music_temp
    n_rows = len(df)
    can_up   = st.session_state.active_row_idx > 0
    next_idx = st.session_state.active_row_idx + 1
    can_down = next_idx < n_rows and pd.notna(df.iloc[next_idx]["genre_pred_CNN"])
    can_play = 0 <= st.session_state.active_row_idx < n_rows
    can_save = df["genre_user"].notna().any() and (df["genre_user"] != "").any()
    can_retry = not st.session_state.load_locked and any(
        _failed_prediction_columns(row) for _, row in df.iterrows()
    )

    b_load, b_retry, b_up, b_down, b_play, b_save = st.columns(6)
    with b_load:
        if st.button("📥", key="btn_load", disabled=load_disabled, width='stretch',
                      help="Load"):
            st.session_state.show_uploader = True
    with b_retry:
        st.button(
            ":material/refresh:", key="btn_retry_predictions", disabled=not can_retry,
            width="stretch", help="Relancer uniquement les prédictions API en échec",
            on_click=_retry_failed_predictions,
        )
    with b_up:
        if st.button("⬆", key="btn_up", disabled=not can_up, width='stretch', help="Up"):
            st.session_state.active_row_idx -= 1
            st.session_state["_active_played"] = False
    with b_down:
        if st.button("⬇", key="btn_down", disabled=not can_down, width='stretch', help="Down"):
            st.session_state.active_row_idx += 1
            st.session_state["_active_played"] = False
    with b_play:
        if st.button("▶", key="btn_play_batch", disabled=not can_play, width='stretch', help="Play"):
            _play_active_row()
    with b_save:
        if st.button("💾", key="btn_save", disabled=not can_save, width='stretch', help="Save"):
            _save_tagged_rows()

    if st.session_state.show_uploader:
        k = _remaining_slots()
        files = st.file_uploader(
            f"Sélectionnez jusqu'à {k} fichier(s) audio (.wav / .mp3 / .ogg / .flac) d'au moins 45 s après retrait des silences en début et fin. Le segment 15–45 s sera analysé.",
            type=["wav", "mp3", "ogg", "flac"], accept_multiple_files=True, key="batch_uploader",
        )
        if files:
            _process_loaded_files(files[:k])
            if len(files) > k:
                st.session_state.analysis_errors.append(f"Seuls les {k} premiers fichiers ont été analysés.")
            st.session_state.show_uploader = False
            st.rerun()

    _render_liste_music()

    if st.session_state.batch_play_audio:
        st.audio(st.session_state.batch_play_audio, format="audio/wav", autoplay=True)


# RANGÉE HAUTE COL 3 — Recommandations
def _ctrl_rec():
    st.markdown('<div class="section-title">🔀 Recommandations</div>', unsafe_allow_html=True)

    source_choice = st.radio("Source", ["database choice", "my music"],
                             horizontal=True, key="rec_source")
    st.session_state['_source_choice'] = source_choice

    my_pca_coords     = None
    my_features_clean = None
    if st.session_state.my_features is not None and pca_pipeline is not None:
        cols_to_drop = ["filename", "length", "label"]
        my_features_clean = st.session_state.my_features.drop(
            columns=[c for c in cols_to_drop if c in st.session_state.my_features.columns]
        )
        my_pca_coords = project_new_point(pca_pipeline, my_features_clean)
        st.session_state.my_coords_pca = my_pca_coords
        st.session_state['_my_pca_coords'] = my_pca_coords

    name_col_candidates = (
        [c for c in df_pca.columns if c.lower() in ("filename","name","track","file")]
        if not df_pca.empty else []
    )
    name_col = name_col_candidates[0] if name_col_candidates else None
    st.session_state['_name_col'] = name_col

    _track_sel = st.session_state.get('_track_sel') or ""
    _genre_sel = st.session_state.get('_genre_sel') or ""
    if source_choice == "database choice":
        src_track = _track_sel
        src_genre = _genre_sel
    else:
        src_track = "ma_musique"
        src_genre = st.session_state.predicted_genre if st.session_state.predicted_genre != "—" else ""
        if st.session_state.predicted_genre == "—":
            st.session_state.my_rec_show_visu   = False
            st.session_state.my_rec_audio_bytes = None
    st.session_state['_src_track'] = src_track

    rec_options = []
    if not df_pca.empty and src_genre:
        if source_choice == "database choice":
            if src_track.startswith("user_") and (
                name_col is None or f"{src_track}.wav" not in df_pca[name_col].values
            ):
                rec_df = pd.DataFrame()
            else:
                rec_df = get_recommendations(df_pca, src_track, src_genre)
        elif my_features_clean is not None:
            rec_df = get_recommendations_my_music(df_pca, pca_pipeline, my_features_clean, src_genre)
        else:
            rec_df = pd.DataFrame()
        if name_col and not rec_df.empty:
            rec_options = rec_df[name_col].tolist()

    rec_sel = st.selectbox(
        "Recommandation",
        rec_options if rec_options else ["(aucune recommandation disponible)"],
        key="rec_track", format_func=_database_track_label,
    )

    if st.button("▶ Play", key="btn_play_rec",
                 disabled=(rec_sel == "(aucune recommandation disponible)" or not src_genre),
                 width='stretch'):
        s3_key_rec = _database_audio_key(src_genre, rec_sel)
        if s3_key_exists(BUCKET, s3_key_rec):
            _ab = audio_bytes_s3(s3_key_rec)
            _y, _sr = load_audio_s3(s3_key_rec)
            _yt = trim_audio(_y, _sr)
            if source_choice == "database choice":
                st.session_state.db_rec_audio_bytes = _ab
                st.session_state.db_rec_y           = _yt
                st.session_state.db_rec_sr          = _sr
                st.session_state.db_rec_show_visu   = True
                st.session_state.fig_dbrec_wave  = _fig_to_png(fig_waveform(_y_bytes(_yt), _sr, f"Forme d'onde — {rec_sel}"))
                st.session_state.fig_dbrec_spect = _fig_to_png(fig_spectrogram(_y_bytes(_yt), _sr, N_FFT, HOP, f"Spectrogramme — {rec_sel}"))
            else:
                st.session_state.my_rec_audio_bytes = _ab
                st.session_state.my_rec_y           = _yt
                st.session_state.my_rec_sr          = _sr
                st.session_state.my_rec_show_visu   = True
                st.session_state.fig_myrec_wave  = _fig_to_png(fig_waveform(_y_bytes(_yt), _sr, f"Forme d'onde — {rec_sel}"))
                st.session_state.fig_myrec_spect = _fig_to_png(fig_spectrogram(_y_bytes(_yt), _sr, N_FFT, HOP, f"Spectrogramme — {rec_sel}"))
        else:
            st.error(f"Fichier introuvable : {s3_key_rec}")

    _cur_ab = st.session_state.db_rec_audio_bytes if source_choice == "database choice" else st.session_state.my_rec_audio_bytes
    if _cur_ab:
        st.audio(_cur_ab, format="audio/wav")


# Appels rangée haute
with row1_col1: _ctrl_db()
with row1_col2: _ctrl_my()
with row1_col3: _ctrl_rec()

# SÉPARATEUR
st.divider()

# RANGÉE BASSE — Visualisations (fragments indépendants)
row2_col1, row2_col2, row2_col3 = st.columns([1, 1, 1], gap="small")

@st.fragment
def _visu_db():
    st.markdown('<div class="section-title">📈 Visualisation — Base</div>', unsafe_allow_html=True)
    if st.session_state.db_show_visu and isinstance(st.session_state.get("fig_db_wave"), bytes):
        _show_png(st.session_state.fig_db_wave)
        _show_png(st.session_state.fig_db_spect)
    else:
        st.info("Sélectionnez un morceau et cliquez sur ▶ Play.")

@st.fragment
def _visu_my():
    st.markdown('<div class="section-title">📈 Visualisation — Ma musique</div>', unsafe_allow_html=True)
    if st.session_state.my_show_visu and isinstance(st.session_state.get("fig_my_wave"), bytes):
        _show_png(st.session_state.fig_my_wave)
        _show_png(st.session_state.fig_my_spect)
    else:
        st.info("Cliquez sur Prédire pour afficher la visualisation.")

with row2_col1:
    _visu_db()

with row2_col2:
    _visu_my()

# RANGÉE BASSE COL 3 — Plot & PCA
@st.fragment
def _visu_rec(src_choice):
    tab_plot, tab_pca = st.tabs(["📊 Plot", "🔵 Composantes principales"])
    _src = src_choice
    name_col    = st.session_state.get('_name_col')
    src_track   = st.session_state.get('_src_track', '')
    my_pca_coords = st.session_state.get('_my_pca_coords')
    track_sel   = st.session_state.get('_track_sel', '')

    with tab_plot:
        if _src == "my music" and st.session_state.predicted_genre == "—":
            st.info("Chargez et prédisez votre musique (colonne centrale) pour obtenir des recommandations.")
        elif _src == "database choice" and st.session_state.db_rec_show_visu and isinstance(st.session_state.get("fig_dbrec_wave"), bytes):
            _show_png(st.session_state.fig_dbrec_wave)
            _show_png(st.session_state.fig_dbrec_spect)
        elif _src == "my music" and st.session_state.my_rec_show_visu and isinstance(st.session_state.get("fig_myrec_wave"), bytes):
            _show_png(st.session_state.fig_myrec_wave)
            _show_png(st.session_state.fig_myrec_spect)
        else:
            st.info("Lancez une recommandation pour visualiser le signal.")

    with tab_pca:
        if df_pca.empty:
            st.warning(f"Aucun fichier PCA trouvé dans `{PCA_PREFIX}`.")
        else:
            keywords = ["principal component", "princ_comp"]
            pc_cols  = [c for c in df_pca.columns if any(k in c.lower() for k in keywords)]

            color_map = {
                "base": "#4a4a6a",
                "sélection DB": "#de2626",
                "ma musique": "#033688",
            }

            if len(pc_cols) < 3:
                if len(pc_cols) >= 2:
                    pc1, pc2 = pc_cols[0], pc_cols[1]
                    hover_data = {}
                    if name_col: hover_data[name_col] = True
                    if "label" in df_pca.columns: hover_data["label"] = True
                    fig_pca = px.scatter(
                        df_pca, x=pc1, y=pc2, color="label",
                        opacity=0.8, hover_data=hover_data,
                        title="Espace PCA — 2 composantes",
                    )
                    st.plotly_chart(fig_pca, width='stretch')
                st.warning("Le DataFrame PCA doit contenir au moins 3 composantes.")
            else:
                pc1, pc2, pc3 = pc_cols[0], pc_cols[1], pc_cols[2]
                df_plot = df_pca.copy()
                df_plot["_highlight"] = "base"
                if name_col and src_track in df_plot[name_col].values:
                    df_plot.loc[df_plot[name_col] == src_track, "_highlight"] = "sélection DB"

                hover_data = {}
                if name_col: hover_data[name_col] = True
                if "label" in df_plot.columns: hover_data["label"] = True

                fig_pca = px.scatter_3d(
                    df_plot, x=pc1, y=pc2, z=pc3,
                    color="label", opacity=0.8,
                    hover_data=hover_data,
                    title="Espace PCA — 3 composantes",
                )
                fig_pca.update_traces(marker=dict(size=4))

                if my_pca_coords is not None and len(my_pca_coords) >= 3:
                    fig_pca.add_trace(go.Scatter3d(
                        x=[my_pca_coords[0]], y=[my_pca_coords[1]], z=[my_pca_coords[2]],
                        mode="markers+text",
                        marker=dict(size=10, color="#3b82f6", symbol="diamond"),
                        text=["Ma musique"], textposition="top center",
                        name="ma musique",
                    ))

                if name_col and track_sel:
                    sel_filename = f"{track_sel}.wav"
                    idx_matches  = df_pca.index[df_pca[name_col] == sel_filename]
                    if len(idx_matches) > 0:
                        idx_sel = idx_matches[0]
                        fig_pca.add_trace(go.Scatter3d(
                            x=[df_pca[pc1][idx_sel]],
                            y=[df_pca[pc2][idx_sel]],
                            z=[df_pca[pc3][idx_sel]],
                            mode="markers+text",
                            marker=dict(size=10, color="#a01a10", symbol="diamond"),
                            text=["Database sel."], textposition="top center",
                            name="Database sel.",
                        ))

                fig_pca.update_layout(
                    legend_title_text="Catégorie",
                    scene=dict(xaxis_title=pc1, yaxis_title=pc2, zaxis_title=pc3),
                    margin=dict(l=0, r=0, b=0, t=40),
                    height=480,
                )
                st.plotly_chart(fig_pca, width='stretch', key="pca_chart")

                if name_col:
                    all_tracks = df_pca[name_col].dropna().tolist()
                    clicked_track = st.selectbox(
                        "Sélectionner un morceau sur le graphique PCA",
                        ["(aucun)"] + all_tracks,
                        key="pca_click_track"
                    )
                    if clicked_track and clicked_track != "(aucun)":
                        if "label" in df_pca.columns:
                            row = df_pca[df_pca[name_col] == clicked_track]
                            if not row.empty:
                                new_genre = row["label"].values[0]
                                st.info(
                                    f"Sélection : **{clicked_track}** ({new_genre}). "
                                    "Revenez en colonne gauche pour charger ce morceau."
                                )
                                st.query_params["db_genre"] = new_genre
                                st.query_params["db_track"] = clicked_track

with row2_col3:
    _visu_rec(st.session_state.get('_source_choice', 'database choice'))

