---
title: Music Model Predict API
emoji: 🎵
colorFrom: purple
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
short_description: API FastAPI de prédiction de genre musical (GTZAN)
---

API FastAPI qui charge le modèle `production_classifier` depuis MLflow et expose `/predict_f`, `/health`.

Secrets à définir dans les settings du Space : `MLFLOW_TRACKING_URI`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`.

Le workflow `api_model_predict.yml` teste les pushes et pull requests.
La publication du Space exige un lancement manuel avec `confirm_deploy`
coché, après réussite des contrôles. Le snapshot n'envoie que les fichiers
suivis et exclut notebooks, configurations sensibles et bases locales.
Les notebooks de test restent locaux et ne doivent pas être réajoutés à Git.
