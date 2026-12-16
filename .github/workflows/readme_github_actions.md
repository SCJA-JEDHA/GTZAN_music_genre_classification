# GitHub Actions MusicAI

## Tests automatiques, deploiements manuels

Les pushes et pull requests declenchent les validations prevues par chaque
workflow, mais **aucun deploiement Hugging Face automatique**.

Pour deployer Streamlit, l'API features ou MLflow :

1. Ouvrir le workflow correspondant dans l'onglet Actions.
2. Choisir **Run workflow** et verifier la branche et le commit.
3. Cocher explicitement `confirm_deploy` (desactive par defaut).
4. Les tests doivent reussir avant le job de publication.

Les publications d'un meme composant sont serialisees. Le Space est remplace
par un snapshot du commit teste, sans historique Git. Seuls les fichiers suivis
sont eligibles ; le script [prepare_hf_snapshot.py](../../scripts/prepare_hf_snapshot.py)
exclut les environnements, configurations sensibles, notebooks, bases locales,
caches Python et artefacts MLflow.

| Workflow | Source | Publication |
| --- | --- | --- |
| [frontend_streamlit.yml](frontend_streamlit.yml) | `apps/frontend` | Manuelle, `HF_STREAMLIT_SPACE_REPO` |
| [api_model_predict.yml](api_model_predict.yml) | `apps/api_predict_features` | Manuelle, `HF_API_SPACE_REPO` |
| [mlflow_server.yml](mlflow_server.yml) | `infrastructure/mlflow` | Manuelle, `HF_MLFLOW_SPACE_REPO` |
| [airflow.yml](airflow.yml) | `infrastructure/airflow`, `infrastructure/airflow_hf` | Aucune |
| [train_model.yml](train_model.yml) | `training/svm` | Entrainement manuel, pas de publication de Space |

Configurer `HF_TOKEN`, `HF_USERNAME` et le depot cible dans GitHub Secrets.
La verification de sante MLflow exige aussi la variable `MLFLOW_URI`.
Les secrets applicatifs restent dans les settings du Space, jamais dans l'image.

## Preparation du commit et identifiants historiques

Les configurations Airflow, le notebook de generation Fernet, les notebooks
locaux de chargement des modeles et les fichiers generes ont ete retires du
suivi Git, sans effacer leurs copies locales. Les images ajoutees localement
dans `test_data` ne font pas partie de cette reorganisation.

Retirer un fichier de l'index **ne supprime pas ses anciennes versions**.
Des identifiants AWS et une cle Fernet ont ete detectes dans les fichiers
historiques. Verifier et revoquer/remplacer les identifiants encore valides
avant publication. La rotation Fernet doit conserver l'ancienne cle pendant
le rechiffrement des connexions Airflow ; ne pas la remplacer brutalement.
Une purge d'historique, si necessaire, demande une intervention coordonnee
separee. Aucun historique distant n'est reecrit par cette preparation.

Avant le commit, controler `git diff --cached --stat` et
`git diff --cached --check`. Ne pas utiliser `git add .` sans verification.
