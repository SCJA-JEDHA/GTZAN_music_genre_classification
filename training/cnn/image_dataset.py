# Classe de préparation d'images pour le CNN
import hashlib
import io
from concurrent.futures import ThreadPoolExecutor

import boto3
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


# Télécharge un spectrogramme et le transforme en nombres entre -1 et 1
def lire_image(s3, image):
    
    bucket, cle = image["location"].removeprefix("s3://").split("/", 1)
    contenu = s3.get_object(Bucket=bucket, Key=cle)["Body"].read()

    if hashlib.sha256(contenu).hexdigest() != image["sha256"]:
        raise ValueError(f"Image modifiée depuis le manifeste : {image['location']}")
    
    pixels = np.array(Image.open(io.BytesIO(contenu)).convert("L"), dtype=np.float32)
    pixels = pixels / 255          
    pixels = (pixels - 0.5) / 0.5
    return torch.from_numpy(pixels)

# Prépare les paires de spectrogrammes (harmonique, percussif) avec leur genre
class ImageDataset(Dataset):

    def __init__(self, rows, mapping, augment=False):
        self.augment = augment
        self.labels = [mapping[row["label"]] for row in rows]
        s3 = boto3.client("s3")

        # Téléchargement par 10 maximum
        with ThreadPoolExecutor(10) as pool:
            self.harmo = list(pool.map(lambda row: lire_image(s3, row["images"]["harmo"]), rows))
            self.percu = list(pool.map(lambda row: lire_image(s3, row["images"]["percu"]), rows))

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        image_h = self.harmo[index]  # Harmonique
        image_p = self.percu[index]  # Percussif
        # RandomHorizontalFlip pour chque image
        if self.augment:
            if torch.rand(1) < 0.5:
                image_h = torch.flip(image_h, dims=[-1])
            if torch.rand(1) < 0.5:
                image_p = torch.flip(image_p, dims=[-1])

        # Retourne la paire de tenseurs avec le label associé
        return torch.stack((image_h, image_p)), self.labels[index]