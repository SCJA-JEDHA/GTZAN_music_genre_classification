"""Entraîne le CNN audio (script d'Adrien adapté) sur une machine GPU distante, avec le manifeste figé partagé.

Différences avec le script original (train_cnn/train_cnn.py, branche dev_adrien) :
- les données viennent du manifeste de partitions figé (pas de découpage aléatoire) :
  un morceau garde toujours sa partition, comme pour le SVM et la validation ;
- seules les images harmoniques et percussives listées sont téléchargées, en parallèle,
  avec vérification de leur empreinte SHA-256 et de leur taille (256 x 128) ;
- l'augmentation retourne les deux images ensemble, et seulement pour l'entraînement ;
- le modèle est enregistré dans MLflow sous MGC_images_CNN_challenger avec l'alias « challenger »,
  avec le manifeste et le mapping des genres attendus par training/validate_challenger.py ;
- plus de torchviz (il demandait Graphviz sur la machine) ; le résumé torchinfo reste, s'il est installé.

Lancement (depuis la racine du dépôt) :
    python -m training.cnn.train_cnn_lightning --gtzan s3://.../features_30_sec.csv \
        --production s3://.../MUSIC_PROD/features/catalogs/<id>.csv \
        --shared-manifest s3://.../MUSIC_PROD/partitions/history/<empreinte>.json
"""

import argparse
import datetime
import hashlib
import inspect
import io
import json
import os
import random
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # pas d'écran sur la machine distante
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import mlflow.pytorch  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from mlflow.models import infer_signature  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score  # noqa: E402
from torch import nn, optim  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from training.shared_dataset import _read_bytes, validate_manifest  # noqa: E402
from training.svm.train_model_features import _read_csv  # noqa: E402

####### VARIABLES GENERALES #######
# Nom attendu par training/validate_challenger.py pour la famille « cnn »
REGISTERED_MODEL_NAME = "MGC_images_CNN_challenger"
CHALLENGER_ALIAS = "challenger"
EXPERIMENT_NAME = "audio_classifier"
IMAGE_SIZE = (256, 128)  # (largeur, hauteur) des spectrogrammes
####### FIN VARIABLES #######


####### CLASSES #######
# Les trois architectures du script original, inchangées (v1 = architecture du CNN actuel)
class CNN_AudioSpectral(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(2, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2, 2),
        )
        self.flatten_size = 128 * 16 * 32
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.flatten_size, 512), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class CNN_AudioSpectralV2(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(2, 32, kernel_size=3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1), nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d(2, 2),
        )
        self.flatten_size = 256 * 8 * 16
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.flatten_size, 512), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class CNN_AudioSpectralV3(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(2, 64, kernel_size=3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1), nn.BatchNorm2d(256), nn.ReLU(), nn.MaxPool2d(2, 2),
        )
        self.flatten_size = 256 * 16 * 32
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.flatten_size, 512), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


MODEL_VERSIONS = {"v1": CNN_AudioSpectral, "v2": CNN_AudioSpectralV2, "v3": CNN_AudioSpectralV3}


class ModelCheckpoint:
    """Early stopping du script original : garde les meilleurs poids et arrête après « patience » époques.

    mode « min » : surveille une valeur qui doit baisser (val_loss) ;
    mode « max » : une valeur qui doit monter (val_acc) ;
    mode « diff » : garde le modèle tant que val_loss - train_loss reste sous 0,2 ;
    mode « none » : pas d'early stopping, garde le dernier modèle.
    """

    def __init__(self, filepath, patience=7, min_delta=0.001, mode="min"):
        self.filepath = filepath
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.count = 0
        self.best_score = None
        self.best_epoch = 0
        self.early_stop = False

    def _save(self, model, score, epoch):
        self.best_score = score
        self.best_epoch = epoch
        self.count = 0
        torch.save(model.state_dict(), self.filepath)

    def __call__(self, model, val_score, epoch):
        if self.best_score is None:
            self._save(model, val_score, epoch)
            return False
        improved = (
            (self.mode == "min" and val_score < self.best_score - self.min_delta)
            or (self.mode == "max" and val_score > self.best_score + self.min_delta)
            or (self.mode == "diff" and val_score <= 0.2)
            or self.mode == "none"
        )
        if improved:
            self._save(model, val_score, epoch)
            return False
        self.count += 1
        self.early_stop = self.count >= self.patience
        return self.early_stop


class SpectrogramDataset(Dataset):
    """Paires (harmonique, percussif) en tenseur 2 x 128 x 256, normalisées dans [-1, 1].

    Même normalisation que l'ancien ToDtype(scale=True) + Normalize(0.5, 0.5),
    et que le jeu de données utilisé par la validation et par l'API : x / 127,5 - 1.
    """

    def __init__(self, items, augment=False):
        self.items = items  # liste de (tableau uint8 2 x 128 x 256, label encodé)
        self.augment = augment

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        pixels, label = self.items[index]
        image = torch.from_numpy(pixels.astype(np.float32) / 127.5 - 1.0)
        # Retournement horizontal identique pour les deux images, uniquement à l'entraînement
        if self.augment and torch.rand(()) < 0.5:
            image = torch.flip(image, dims=(-1,))
        return image, label
####### FIN CLASSES #######


####### DONNEES #######
def read_json(location):
    return json.loads(_read_bytes(location).decode("utf-8"))


def _load_image(image):
    """Télécharge une image du manifeste, vérifie son empreinte et sa taille, la renvoie en uint8."""
    content = _read_bytes(image["location"])
    if hashlib.sha256(content).hexdigest() != image["sha256"]:
        raise ValueError(f"Image modifiée depuis la préparation du manifeste : {image['location']}")
    with Image.open(io.BytesIO(content)) as loaded:
        if loaded.size != IMAGE_SIZE:
            raise ValueError(f"Dimensions incorrectes pour {image['location']} : {loaded.size}")
        return np.array(loaded.convert("L"), dtype=np.uint8)


def download_split(rows, mapping, workers):
    """Télécharge en parallèle les deux images de chaque morceau d'une partition."""
    def load_row(row):
        channels = [_load_image(row["images"][kind]) for kind in ("harmo", "percu")]
        return np.stack(channels), mapping[row["label"]]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(load_row, rows))
####### FIN DONNEES #######


####### ENTRAINEMENT #######
def run_epoch(model, loader, criterion, device, optimizer=None):
    """Une passe sur un loader : entraînement si un optimizer est fourni, sinon évaluation."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            if training:
                optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(labels)
            correct += (outputs.argmax(dim=1) == labels).sum().item()
            count += len(labels)
    return total_loss / count, correct / count


def train_process(model, loaders, *, criterion, optimizer, device, epochs, patience, early_stop, filepath):
    """Boucle d'entraînement du script original, avec les métriques par époque dans MLflow."""
    min_delta = 0.01 if early_stop == "max" else 0.001
    checkpoint = ModelCheckpoint(filepath, patience=patience, min_delta=min_delta, mode=early_stop)
    history = {"loss": [], "val_loss": [], "accuracy": [], "val_accuracy": [], "diff_loss": []}
    model.to(device)
    for epoch in range(epochs):
        train_loss, train_acc = run_epoch(model, loaders["train"], criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, loaders["validation"], criterion, device)
        if not np.isfinite(val_loss):
            raise ValueError("Loss de validation non finie : entraînement arrêté")
        diff_loss = val_loss - train_loss
        mlflow.log_metrics({"train_loss": train_loss, "train_acc": train_acc, "val_loss": val_loss,
                            "val_acc": val_acc, "loss_diff": diff_loss}, step=epoch)
        for key, value in zip(history, (train_loss, val_loss, train_acc, val_acc, diff_loss)):
            history[key].append(value)
        print(f"Époque {epoch + 1}/{epochs} : loss {train_loss:.4f}, acc {train_acc:.4f}, "
              f"val_loss {val_loss:.4f}, val_acc {val_acc:.4f}, écart {diff_loss:.4f}", flush=True)
        score = {"min": val_loss, "max": val_acc, "diff": diff_loss}.get(early_stop, 1)
        if checkpoint(model, score, epoch + 1):
            print(f"Early stopping à l'époque {epoch + 1}", flush=True)
            break
        # Sécurité du script original : une loss d'entraînement quasi nulle ne peut plus progresser
        if train_loss < 1e-5:
            print("Arrêt de sécurité : loss d'entraînement quasi nulle", flush=True)
            break
    model.load_state_dict(torch.load(filepath, map_location=device))
    return history, checkpoint.best_epoch


def predict(model, loader, device):
    actual, predicted = [], []
    model.eval()
    with torch.no_grad():
        for inputs, labels in loader:
            predicted.extend(model(inputs.to(device)).argmax(dim=1).cpu().tolist())
            actual.extend(labels.tolist())
    return np.array(actual), np.array(predicted)
####### FIN ENTRAINEMENT #######


####### LOGS MLFLOW #######
def log_history(history):
    """Courbes du script original : loss, accuracy et écart entre loss de validation et d'entraînement."""
    plots = [
        ("history_loss.png", "Loss d'entraînement et de validation", "Cross entropy",
         [("loss", "Entraînement"), ("val_loss", "Validation")]),
        ("history_acc.png", "Accuracy d'entraînement et de validation", "Accuracy",
         [("accuracy", "Entraînement"), ("val_accuracy", "Validation")]),
        ("diff_loss.png", "Écart val_loss - train_loss", "Écart de loss", [("diff_loss", "Écart")]),
    ]
    for filename, title, ylabel, curves in plots:
        fig, ax = plt.subplots(figsize=(10, 4))
        for key, label in curves:
            ax.plot(range(1, len(history[key]) + 1), history[key], label=label)
        ax.set_title(title)
        ax.set_xlabel("Époque")
        ax.set_ylabel(ylabel)
        ax.legend()
        mlflow.log_figure(fig, filename)
        plt.close(fig)


def log_confusion_matrix(actual, predicted, class_names):
    fig, ax = plt.subplots(figsize=(10, 8))
    ConfusionMatrixDisplay.from_predictions(
        actual, predicted, labels=list(range(len(class_names))), display_labels=class_names,
        normalize="true", colorbar=False, cmap="Blues", xticks_rotation=45, values_format=".0%", ax=ax,
    )
    ax.set_title("Matrice de confusion du CNN sur le test")
    mlflow.log_figure(fig, "confusion_matrix_audio_classifier_cnn.png")
    plt.close(fig)


def log_model_summary(model):
    try:
        from torchinfo import summary
    except ImportError:
        print("torchinfo absent : résumé du modèle non enregistré")
        return
    mlflow.log_text(str(summary(model, input_size=(1, 2, 128, 256), verbose=0, device="cpu")), "model_summary.txt")


def register_challenger(model, registered_model_name):
    """Enregistre le modèle en version challenger. La promotion reste une étape séparée, validée par un humain."""
    model = model.cpu().eval()
    example = np.zeros((1, 2, 128, 256), dtype=np.float32)
    with torch.no_grad():
        signature = infer_signature(example, model(torch.from_numpy(example)).numpy())
    serialization = {}
    if "serialization_format" in inspect.signature(mlflow.pytorch.save_model).parameters:
        serialization["serialization_format"] = "pickle"
    info = mlflow.pytorch.log_model(
        model, name="model", registered_model_name=registered_model_name,
        signature=signature, input_example=example, **serialization,
    )
    mlflow.MlflowClient().set_registered_model_alias(registered_model_name, CHALLENGER_ALIAS,
                                                     info.registered_model_version)
    return info.registered_model_version
####### FIN LOGS #######


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gtzan", required=True, help="CSV des features GTZAN (chemin ou s3://)")
    parser.add_argument("--production", required=True, help="CSV des features de production (chemin ou s3://)")
    parser.add_argument("--shared-manifest", required=True, help="Manifeste de partitions figé (chemin ou s3://)")
    parser.add_argument("--production-snapshot", help="Instantané de production à garder dans MLflow (facultatif)")
    parser.add_argument("--model-version", choices=sorted(MODEL_VERSIONS), default="v1")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--early-stop", choices=["min", "max", "diff", "none"], default="min")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--optimizer", choices=["AdamW", "Adam"], default="AdamW")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--download-workers", type=int, default=16)
    parser.add_argument("--registered-model", default=REGISTERED_MODEL_NAME)
    parser.add_argument("--allow-cpu", action="store_true", help="Autorise le CPU (tests) ; sinon un GPU est exigé")
    args = parser.parse_args(argv)
    if min(args.epochs, args.patience, args.batch_size, args.download_workers) < 1:
        parser.error("epochs, patience, batch-size et download-workers doivent être positifs")
    return args


def main(argv=None):
    args = parse_args(argv)

    # Un GPU est exigé, comme dans le script original : sur CPU, l'entraînement durerait des heures
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and not args.allow_cpu:
        print("Aucun GPU CUDA disponible : choisis une machine GPU (ou --allow-cpu pour un test).", file=sys.stderr)
        return 2

    random.seed(args.random_state)
    np.random.seed(args.random_state)
    torch.manual_seed(args.random_state)
    torch.cuda.manual_seed_all(args.random_state)

    # Données : manifeste figé, vérifié contre les CSV de features (mêmes règles que le SVM et la validation)
    reference = _read_csv(args.gtzan)
    production = _read_csv(args.production)
    manifest = read_json(args.shared_manifest)
    validate_manifest(manifest, reference, production, verify_images=False)  # images vérifiées au téléchargement
    included = [row for row in manifest["rows"] if row["split"] != "excluded"]
    # Genres triés : même ordre que la liste du frontend et que label_mapping.json
    mapping = {label: index for index, label in enumerate(sorted({row["label"] for row in included}))}
    class_names = list(mapping)
    print(f"Genres : {mapping}", flush=True)

    rows_by_split = {split: [row for row in included if row["split"] == split]
                     for split in ("train", "validation", "test")}
    datasets = {}
    for split, rows in rows_by_split.items():
        print(f"Téléchargement {split} : {len(rows)} morceaux", flush=True)
        datasets[split] = SpectrogramDataset(download_split(rows, mapping, args.download_workers),
                                             augment=split == "train")
    loaders = {
        "train": DataLoader(datasets["train"], batch_size=args.batch_size, shuffle=True,
                            drop_last=len(datasets["train"]) > args.batch_size),
        "validation": DataLoader(datasets["validation"], batch_size=args.batch_size),
        "test": DataLoader(datasets["test"], batch_size=args.batch_size),
    }

    model = MODEL_VERSIONS[args.model_version](num_classes=len(mapping))
    optimizer_class = optim.AdamW if args.optimizer == "AdamW" else optim.Adam
    optimizer = optimizer_class(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss()

    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    mlflow.set_experiment(EXPERIMENT_NAME)
    run_name = "CNN_audio_classifier_" + datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    with mlflow.start_run(run_name=run_name) as run, tempfile.TemporaryDirectory() as workdir:
        mlflow.log_params({
            "dataset": "GTZAN + production", "shared_manifest": args.shared_manifest,
            # gtzan_input et production_input sont relus par validate_challenger.py
            "gtzan_input": args.gtzan, "production_input": args.production,
            "model_version": args.model_version, "epochs": args.epochs, "patience": args.patience,
            "early_stop": args.early_stop, "batch_size": args.batch_size, "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay, "optimizer": args.optimizer, "random_state": args.random_state,
            "device": str(device),
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "aucun",
            "git_sha": os.getenv("MUSICAI_GIT_SHA", "inconnu"),
            "lightning_job": os.getenv("MUSICAI_JOB_NAME", "local"),
            **{f"rows_{split}": len(rows) for split, rows in rows_by_split.items()},
        })
        mlflow.set_tags({"family": "cnn", "trained_on": "lightning" if os.getenv("MUSICAI_JOB_NAME") else "local"})
        mlflow.log_dict({**manifest, "run_id": run.info.run_id}, "training_data_manifest.json")
        mlflow.log_dict(mapping, "label_mapping.json")
        if args.production_snapshot:
            mlflow.log_dict(read_json(args.production_snapshot), "production_snapshot.json")

        history, best_epoch = train_process(
            model, loaders, criterion=criterion, optimizer=optimizer, device=device, epochs=args.epochs,
            patience=args.patience, early_stop=args.early_stop, filepath=str(Path(workdir) / "best_model.pth"),
        )
        mlflow.log_param("best_epoch", best_epoch)

        # Mêmes noms de métriques que le CNN actuel, plus le F1 macro du script original
        for split in ("validation", "test"):
            actual, predicted = predict(model, loaders[split], device)
            mlflow.log_metrics({
                f"{split}_accuracy": accuracy_score(actual, predicted),
                f"{split}_F1": f1_score(actual, predicted, average="weighted"),
                f"{split}_F1_macro": f1_score(actual, predicted, average="macro"),
            })
        log_confusion_matrix(actual, predicted, class_names)
        log_history(history)
        log_model_summary(model.cpu())

        version = register_challenger(model, args.registered_model)
        print(f"CNN challenger enregistré : {args.registered_model}, version {version} (run {run.info.run_id})",
              flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
