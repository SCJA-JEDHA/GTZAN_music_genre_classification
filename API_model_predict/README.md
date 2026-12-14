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
