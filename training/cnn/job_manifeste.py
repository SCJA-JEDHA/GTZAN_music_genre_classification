"""Étape 2, exécutée SUR la machine Lightning : lit le manifeste dans S3 et télécharge un échantillon d'images."""
import hashlib
import io
import json
import os
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit

import boto3
from PIL import Image

s3 = boto3.client("s3")


def lire(uri):
    """Télécharge un objet s3://bucket/cle et renvoie son contenu."""
    adresse = urlsplit(uri)
    return s3.get_object(Bucket=adresse.netloc, Key=adresse.path.lstrip("/"))["Body"].read()


# 1. Interrogation du manifeste
manifeste = json.loads(lire(os.environ["MANIFEST_URI"]))
lignes = [ligne for ligne in manifeste["rows"] if ligne["split"] != "excluded"]
print("MANIFEST_PARTITIONS")
print("Morceaux par partition :", dict(Counter(ligne["split"] for ligne in lignes)))
print("Morceaux par source :", dict(Counter(ligne["source"] for ligne in lignes)))
print("Genres :", sorted({ligne["label"] for ligne in lignes}))

manifeste_s = json.loads(lire(os.environ["MANIFEST_URI_S"]))
lignes = [ligne for ligne in manifeste_s["rows"] if ligne["split"] != "excluded"]
print("MANIFEST_GENERAL")
print("Morceaux par partition :", dict(Counter(ligne["split"] for ligne in lignes)))
print("Morceaux par source :", dict(Counter(ligne["source"] for ligne in lignes)))
print("Genres :", sorted({ligne["label"] for ligne in lignes}))


# 2. Récupération d'un échantillon d'images, avec vérification de l'empreinte
def charger(image):
    contenu = lire(image["location"])
    if hashlib.sha256(contenu).hexdigest() != image["sha256"]:
        raise ValueError("Image modifiée depuis la création du manifeste : " + image["location"])
    with Image.open(io.BytesIO(contenu)) as img:
        return img.size


limite = min(int(os.environ.get("LIMIT", "20")), len(lignes))
echantillon = random.Random(42).sample(lignes, limite)
with ThreadPoolExecutor(max_workers=8) as pool:
    tailles = list(pool.map(lambda ligne: [charger(ligne["images"][k]) for k in ("harmo", "percu")], echantillon))
print(f"{len(tailles)} morceaux téléchargés, 2 images chacun, empreintes vérifiées")
print("Tailles des images (largeur, hauteur) :", dict(Counter(t for paire in tailles for t in paire)))
