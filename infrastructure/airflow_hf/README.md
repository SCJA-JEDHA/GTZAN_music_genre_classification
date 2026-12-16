---
title: Airflow demo
emoji: 👀
colorFrom: red
colorTo: yellow
sdk: docker
pinned: false
app_port: 7860
short_description: streamlit example
---

Check out the configuration reference at https://huggingface.co/docs/hub/spaces-config-reference

## Emplacement dans MusicAI

Le contexte Docker de cette variante est `infrastructure/airflow_hf`, depuis
la racine du dépôt. Les chemins `COPY` restent relatifs à ce dossier :

```powershell
docker build -t musicai-airflow-hf infrastructure\airflow_hf
```

La CI [airflow.yml](../../.github/workflows/airflow.yml) valide la syntaxe des
DAGs et du script de démarrage, sans déploiement automatique. Le Space utilise
sa base PostgreSQL externe via le secret `NEON_DATABASE_URL` ; le déplacement
du code ne migre ni ne réinitialise cette base.
