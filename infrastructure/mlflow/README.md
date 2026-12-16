---
title: Mlflow
emoji: 🦀
colorFrom: yellow
colorTo: purple
sdk: docker
pinned: false
short_description: mlflow demo
---

Check out the configuration reference at https://huggingface.co/docs/hub/spaces-config-reference

## Emplacement dans MusicAI

Le contexte Docker est maintenant `infrastructure/mlflow`. Depuis la racine :

```powershell
docker build -t mlflow-server infrastructure\mlflow
```

Le workflow [mlflow_server.yml](../../.github/workflows/mlflow_server.yml)
utilise ce même dossier pour les dépendances, le build et le snapshot envoyé
au Space. Les fichiers `.env`, bases locales et répertoires d'artefacts ne
font pas partie du contexte Docker. Les secrets du Space (`BACKEND_STORE_URI`,
`ARTIFACT_ROOT`, identifiants AWS) restent configurés côté Hugging Face.
Le déplacement ne change pas les URI du registre ni les artefacts distants.

Les tests composants utilisent un registre SQLite temporaire ; aucun accès
au registre ou au bucket de production n'est nécessaire.

La publication du Space est manuelle, via `workflow_dispatch` et
`confirm_deploy` coché, après réussite des tests. Un push ou une fusion ne
déploie plus automatiquement. Le snapshot ne transporte aucun historique Git.

L'image utilise `PORT=7860` par défaut. `BACKEND_STORE_URI` et `ARTIFACT_ROOT`
doivent être injectés à l'exécution ; le démarrage échoue explicitement s'ils
manquent. Les outils CLI Deta et AWS ne sont pas nécessaires au serveur :
l'accès aux artefacts AWS passe par boto3.