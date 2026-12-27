"""Montre ce que contient MUSIC_PROD/latest.json et pourquoi les autres morceaux n'y sont pas.

Lecture seule : rien n'est écrit sur S3. Clés AWS lues dans l'environnement ou le .env.
"""
import csv
import io
import json
import os
from collections import Counter

import boto3
from botocore.exceptions import ClientError

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

BUCKET = os.environ.get("BUCKET", "music-classification-project2")
s3 = boto3.client("s3")


def lire(cle):
    try:
        return s3.get_object(Bucket=BUCKET, Key=cle)["Body"].read().decode("utf-8")
    except ClientError as exc:
        if exc.response["Error"]["Code"] in ("404", "NoSuchKey"):
            return None
        raise


def lister(prefixe):
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=prefixe):
        yield from page.get("Contents", [])


def main():
    texte = lire("MUSIC_PROD/latest.json")
    catalogue = {}
    if texte is None:
        print("MUSIC_PROD/latest.json n'existe pas")
    else:
        date = s3.head_object(Bucket=BUCKET, Key="MUSIC_PROD/latest.json")["LastModified"]
        print(f"=== MUSIC_PROD/latest.json, écrit le {date:%d/%m/%Y %H:%M} UTC ===")
        print(texte)
        catalogue = {l["track_id"]: l for l in csv.DictReader(io.StringIO(lire(json.loads(texte)["images"])))}
        print(f"\n=== {len(catalogue)} morceaux dans le catalogue ===")
        for track_id, ligne in catalogue.items():
            print(f"{track_id} | {ligne['label']} | {ligne['dedup_status']}")

    print("\n=== Morceaux déposés par les utilisateurs (MUSIC_USER/committed/) ===")
    bilan, confirmes = Counter(), set()
    for objet in lister("MUSIC_USER/committed/"):
        if not objet["Key"].endswith(".json"):
            continue
        track_id = objet["Key"].rsplit("/", 1)[-1].removesuffix(".json")
        confirmes.add(track_id)
        marqueur = json.loads(lire(objet["Key"]))
        etat = lire(f"MUSIC_PROD/state/{track_id}.json")
        detail = ""
        if track_id in catalogue:
            statut = "dans le catalogue"
        elif etat is not None:
            etat = json.loads(etat)
            statut = {"pending": "EN ATTENTE : doublon suspect à vérifier", "duplicate": "écarté : doublon confirmé"}.get(
                etat["status"], f"validé ({etat['status']}) mais catalogue non republié")
            detail = " | ressemble à " + ", ".join(m["key"].rsplit("/", 1)[-1] for m in etat["matches"]) if etat.get("matches") else ""
        elif "original" not in marqueur:
            statut = "IGNORÉ : ancien dépôt sans audio original"
        else:
            statut = "JAMAIS TRAITÉ : ETL désactivé, pas relancé ou arrêté sur une erreur"
        bilan[statut] += 1
        print(f"{track_id} | {objet['LastModified']:%d/%m %H:%M} | {statut}{detail}")

    for objet in lister("MUSIC_USER/features/features_track_"):
        track_id = objet["Key"].rsplit("features_track_", 1)[1].removesuffix(".csv")
        if track_id not in confirmes:
            bilan["INVISIBLE pour l'ETL : features sans marqueur dans committed/"] += 1

    print("\n=== Bilan ===")
    for statut, nombre in bilan.most_common():
        print(f"{nombre:4d}  {statut}")


if __name__ == "__main__":
    main()