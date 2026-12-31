import os
from types import SimpleNamespace
import pytest
pytest.importorskip("torchinfo")

import mlflow
import mlflow.pytorch
import requests
from torch import nn
from fastapi.testclient import TestClient
import base64
import io
from PIL import Image

# Faux mlflow serveur
os.environ["MLFLOW_TRACKING_URI"] = "http://fake-mlflow"

# Faux modèle plus simple pour les tests
fake_model = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(2, 10))
fake_reg = [SimpleNamespace(name="cnn_lite", aliases={"production_cnn": "1"})]
fake_client = SimpleNamespace(search_registered_models=lambda: fake_reg)

# Surcharge des fonctions des modules importés
requests.get = lambda *args, **kwargs: SimpleNamespace(status_code=200)
mlflow.MlflowClient = lambda: fake_client
mlflow.pytorch.load_model = lambda *args, **kwargs: fake_model

from API_music_predict_image import app
client = TestClient(app)

# Test 1 : Endpoint racine
def test_racine():
    assert client.get("/").status_code == 200

# Test 2 : Endpoint production_cnn
def test_modele_en_production():
    reponse = client.get("/production-model")
    assert reponse.json() == "cnn_lite/1"

# Test 3 : Endpoint prediction
def test_prediction():
    # Fabrication d'une image en mémoire
    fichier = io.BytesIO()
    Image.new("L", (64, 64)).save(fichier, format="PNG")
    image = base64.b64encode(fichier.getvalue()).decode()

    # Envoi à l'API de prédiction
    reponse = client.post("/predict-cnn", json={"harmo_file": image, "percu_file": image})

    # Réponse de classification multiple de l'API 10
    assert reponse.status_code == 200
    assert reponse.json()["prediction"] in range(10)

# Test 4 : Envoi d'une mauvaise image en prédiction
def test_image_invalide():
    reponse = client.post("/predict-cnn", json={"harmo_file": "abc", "percu_file": "abc"})
    assert reponse.status_code == 500