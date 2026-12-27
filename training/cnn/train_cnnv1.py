"""Train the CNN using the same prepared dataset as the mixed SVM."""

import argparse
import hashlib
import inspect
import io
import os
import random

import mlflow
import mlflow.pytorch
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

from training.shared_dataset import _load_shared_manifest, _read_bytes, validate_manifest
from training.svm.train_model_features import _production_from_manifest, _read_csv


MODEL_NAME = "MGC_images_CNN_challenger"


class CNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(2, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(128 * 16 * 32, 512), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, num_classes),
        )

    def forward(self, inputs):
        return self.classifier(self.features(inputs))


class ImageDataset(Dataset):
    def __init__(self, rows, mapping, *, augment=False):
        self.items = []
        self.augment = augment
        for row in rows:
            channels = []
            for kind in ("harmo", "percu"):
                image = row["images"][kind]
                content = _read_bytes(image["location"])
                if hashlib.sha256(content).hexdigest() != image["sha256"]:
                    raise ValueError(f"Image modifiée : {image['location']}")
                with Image.open(io.BytesIO(content)) as loaded:
                    if loaded.size != (256, 128):
                        raise ValueError(f"Dimensions incorrectes : {image['location']}")
                    channels.append(np.array(loaded.convert("L"), dtype=np.float32) / 127.5 - 1.0)
            self.items.append((torch.from_numpy(np.stack(channels)), mapping[row["label"]]))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        image, label = self.items[index]
        if self.augment and torch.rand(()) < 0.5:
            image = torch.flip(image, dims=(-1,))
        return image, label


def fit_model(model, loaders, *, epochs, patience, learning_rate, weight_decay, device):
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()
    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    for epoch in range(epochs):
        model.train()
        for inputs, labels in loaders["train"]:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(inputs), labels)
            loss.backward()
            optimizer.step()
        model.eval()
        total_loss = 0.0
        count = 0
        with torch.no_grad():
            for inputs, labels in loaders["validation"]:
                inputs, labels = inputs.to(device), labels.to(device)
                total_loss += criterion(model(inputs), labels).item() * len(labels)
                count += len(labels)
        validation_loss = total_loss / count
        if not np.isfinite(validation_loss):
            raise ValueError("Loss de validation non finie")
        mlflow.log_metric("validation_loss", validation_loss, step=epoch)
        if validation_loss < best_loss:
            best_loss, best_epoch = validation_loss, epoch + 1
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        elif epoch + 1 - best_epoch >= patience:
            break
    if best_state is None:
        raise ValueError("Aucun modèle CNN valide")
    model.load_state_dict(best_state)
    return best_epoch


def evaluate(model, loader, device):
    actual, predicted = [], []
    model.eval()
    with torch.no_grad():
        for inputs, labels in loader:
            predictions = model(inputs.to(device)).argmax(dim=1).cpu()
            actual.extend(labels.tolist())
            predicted.extend(predictions.tolist())
    return {"accuracy": accuracy_score(actual, predicted), "F1": f1_score(actual, predicted, average="weighted")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gtzan", required=True)
    production_input = parser.add_mutually_exclusive_group(required=True)
    production_input.add_argument("--production")
    production_input.add_argument("--production-manifest")
    parser.add_argument("--shared-manifest", required=True, help="Manifeste commun local ou s3://bucket/clé")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1 or args.patience < 1 or args.batch_size < 1:
        parser.error("epochs, patience et batch-size doivent être positifs")
    reference = _read_csv(args.gtzan)
    production, production_manifest = (
        _production_from_manifest(args.production_manifest) if args.production_manifest
        else (_read_csv(args.production), None)
    )
    manifest = _load_shared_manifest(args.shared_manifest)
    validate_manifest(manifest, reference, production)
    random.seed(args.random_state)
    np.random.seed(args.random_state)
    torch.manual_seed(args.random_state)
    included = [row for row in manifest["rows"] if row["split"] != "excluded"]
    mapping = {label: index for index, label in enumerate(sorted({row["label"] for row in included}))}
    datasets = {
        split: ImageDataset([row for row in included if row["split"] == split], mapping, augment=split == "train")
        for split in ("train", "validation", "test")
    }
    loaders = {split: DataLoader(data, batch_size=args.batch_size, shuffle=split == "train")
               for split, data in datasets.items()}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    mlflow.set_experiment("audio_classifier")
    with mlflow.start_run() as run:
        mlflow.log_params({
            "dataset": "GTZAN + production", "shared_manifest": args.shared_manifest,
            "gtzan_input": args.gtzan, "production_input": args.production_manifest or args.production,
            "epochs": args.epochs, "patience": args.patience, "batch_size": args.batch_size,
            "learning_rate": args.learning_rate, "weight_decay": args.weight_decay,
            "random_state": args.random_state, "device": str(device),
        })
        mlflow.log_dict({**manifest, "run_id": run.info.run_id}, "training_data_manifest.json")
        mlflow.log_dict(mapping, "label_mapping.json")
        if production_manifest is not None:
            mlflow.log_dict(production_manifest, "production_manifest.json")
        model = CNN(len(mapping))
        best_epoch = fit_model(model, loaders, epochs=args.epochs, patience=args.patience,
                               learning_rate=args.learning_rate, weight_decay=args.weight_decay, device=device)
        mlflow.log_param("best_epoch", best_epoch)
        for split in ("validation", "test"):
            for name, value in evaluate(model, loaders[split], device).items():
                mlflow.log_metric(f"{split}_{name}", value)
        serialization = {}
        if "serialization_format" in inspect.signature(mlflow.pytorch.save_model).parameters:
            serialization["serialization_format"] = "pickle"
        model_info = mlflow.pytorch.log_model(
            model.cpu(), name="model", registered_model_name=MODEL_NAME,
            input_example=np.zeros((1, 2, 128, 256), dtype=np.float32), **serialization,
        )
        mlflow.MlflowClient().set_registered_model_alias(MODEL_NAME, "challenger", model_info.registered_model_version)
        print(f"CNN challenger enregistré : {MODEL_NAME}, version {model_info.registered_model_version}")


if __name__ == "__main__":
    main()
