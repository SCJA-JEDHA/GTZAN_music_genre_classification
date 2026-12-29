# Script de configuration des comptes MLFLOW
import configparser
import os
import sys

# Vérification des secrets
for s in ["BACKEND_STORE_URI", 
          "MLFLOW_ADMIN_USERNAME",
          "MLFLOW_ADMIN_PASSWORD",
          "MLFLOW_FLASK_SERVER_SECRET_KEY",
          "MLFLOW_AUTH_CONFIG_PATH"]:
    if not os.environ.get(s):
        sys.exit(f"Secret manquant dans le space : {s}")

# Configuration des éléments d'authentification avant écriture
config_auth = configparser.ConfigParser()
config_auth["mlflow"] = {
    "default_permission": "EDIT",
    "database_uri": os.environ["BACKEND_STORE_URI"].replace("%", "%%"),
    "admin_username": os.environ["MLFLOW_ADMIN_USERNAME"].replace("%", "%%"),
    "admin_password": os.environ["MLFLOW_ADMIN_PASSWORD"].replace("%", "%%")
}

# Ecriture dans ledit fichier
with open(os.environ["MLFLOW_AUTH_CONFIG_PATH"], "w", encoding="utf-8") as fichier_auth:
    config_auth.write(fichier_auth)

print("Configuration des comptes MLFLOW écrite.")