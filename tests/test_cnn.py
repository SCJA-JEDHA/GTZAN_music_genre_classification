# Tests effectués sur le modèle CNN
import hashlib
import io
import pytest

# Gamme de test dans image docker donc pas de training.cnn.train_cnn
train_cnn = pytest.importorskip("train_cnn")

import mlflow
import numpy as np
import torch
from PIL import Image
from torch import nn, optim
from torch.utils.data import DataLoader

import image_dataset
from cnn_model import CNN_AudioSpectralV2, CNN_AudioSpectralV3, CNN_AudioSpectralV4

# Modèles testés à MAJ selon les évolutions de training/cnn/cnn_model.py
MODELES = [CNN_AudioSpectralV2, CNN_AudioSpectralV3, CNN_AudioSpectralV4]
# Mapping des genres pour tests
MAPPING = { "jazz": 0, "classical": 1, "country": 2, "disco": 3, "hiphop": 4, 
           "metal": 5, "pop": 6, "reggae": 7, "rock": 8, "blues": 9 }

# Classe simulant un objet S3 pour les tests unitaires
class FakeS3:
    def __init__(self, contenu):
        self.contenu = contenu
    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(self.contenu)}

# Fabrication de 20 faux morceaux audio pour les tests unitaires
@pytest.fixture
def creer_faux_morceaux(monkeypatch):
    # Création d'une image PNG avec pixels random
    pixels = np.random.randint(0, 256, (128, 256), dtype=np.uint8)
    fichier = io.BytesIO()
    Image.fromarray(pixels).save(fichier, format="PNG")
    contenu_image = fichier.getvalue()

    monkeypatch.setattr(image_dataset.boto3, "client", lambda nom: FakeS3(contenu_image))

    image = {"location": "s3://fake-bucket/fake-image.png", "sha256": hashlib.sha256(contenu_image).hexdigest()}
    images = {"harmo": image, "percu": image}
    return [{"label": label, "images": images} for label in list(MAPPING.keys()) * 2]

# Test 1 : vérification de format de sortie de scores à partir de 2 spectrogrammes simulés
@pytest.mark.parametrize("modele", MODELES)
def test_sortie_scores(modele):
    # Création d'un modèle CNN
    model = modele(num_classes=10)
    model.eval()
    # Création de 2 spectrogrammes simulés (2 canaux, 128x256)
    spectrogrammes = torch.randn(1, 2, 128, 256)
    # Passage des spectrogrammes dans le modèle
    with torch.no_grad():
        sortie = model(spectrogrammes)
    # Vérification du format de sortie : (batch_size, num_classes)
    assert sortie.shape == (1, 10), f"Format de sortie incorrect : {sortie.shape}"


# Test 2 : véfication de la préparation des images
def test_preparation_images(creer_faux_morceaux):
    # Création du dataset
    dataset = image_dataset.ImageDataset(creer_faux_morceaux, MAPPING, augment=True)
    # Chargement d'un morceau de classique
    images, label = dataset[1]
    # Tests
    assert len(dataset) == 20, f"Nombre d'éléments dans le dataset incorrect : {len(dataset)}"
    assert images.shape == (2, 128, 256), f"Format des images incorrect : {images.shape}"
    assert images.min() >= -1 and images.max() <= 1, f"Valeurs des images hors plage [0, 1] : min={images.min()}, max={images.max()}"
    assert label == 1, f"Label incorrect : {label}"

# Test 3 : vérification de la détection d'une image modifiée
def test_image_modifiee(creer_faux_morceaux):
    creer_faux_morceaux[0]["images"]["harmo"]["sha256"] = "mauvaise_empreinte"
    with pytest.raises(ValueError, match="Image modifiée depuis le manifeste"):
        image_dataset.ImageDataset(creer_faux_morceaux, MAPPING)

# Test 4 : Simulation d'un entraînement rapide avec log factice
@pytest.mark.parametrize("modele", MODELES)
@pytest.mark.parametrize("early_stop", ["none", "min", "max"])
def test_entraînement_rapide(modele, early_stop, creer_faux_morceaux, tmp_path, monkeypatch):
    # Ecriture dans un dossier tmp
    monkeypatch.chdir(tmp_path)
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
    # Variables de définition dans le main
    monkeypatch.setattr(train_cnn, "DEVICE", "cpu", raising=False)
    monkeypatch.setattr(train_cnn, "EARLY_STOP", early_stop, raising=False)
    # Création du faux dataset, loader et modèle
    dataset = image_dataset.ImageDataset(creer_faux_morceaux, MAPPING)
    loader = DataLoader(dataset, batch_size=10)
    model = modele(num_classes=10)

    # Entraînement
    with mlflow.start_run():
        d_history = train_cnn.train_process(
            model=model,
            train_loader=loader,
            val_loader=loader,
            criterion=nn.CrossEntropyLoss(),
            optimizer=optim.AdamW(model.parameters(), lr=1e-4),
            epochs=2
        )

    # Tests sur les epochs et les loss
    assert len(d_history["loss"]) == 2, "L'entraînement n'a pas fait 2 épochs"
    assert np.isfinite(d_history["loss"]).all(), "Train loss invalide"
    assert np.isfinite(d_history["val_loss"]).all(), "Val loss invalide"
    # Test sauvegarde et chargement
    best_model = modele(num_classes=10)
    best_model.load_state_dict(torch.load("best_model_gtzan.pth"))
