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
| [airflow.yml](airflow.yml) | `infrastructure/airflow` | Aucune |
| [train_model.yml](train_model.yml) | `training/svm` | Entrainement manuel, pas de publication de Space |
| [retrain_svm_at_update.yml](retrain_svm_at_update.yml) | `training/svm/train_model_features.py` | Reentrainement SVM mixte (GTZAN + production), challenger MLflow, pas de promotion |
| [retrain_cnn_at_update.yml](retrain_cnn_at_update.yml) | `training/cnn/train_cnn.py` | Reentrainement CNN mixte (images harmonique/percussive), challenger MLflow, pas de promotion |

Les deux workflows de reentrainement se lancent a la main (**Run workflow**,
en choisissant la branche `record_music_prod`) ou par push sur `main`, `dev` ou
`record_music_prod` modifiant leur script. Ils utilisent le secret
`MLFLOW_TRACKING_URI`, les secrets AWS et la variable `AWS_BUCKET`
(`AWS_DEFAULT_REGION` optionnelle, `eu-west-3` par defaut). Etapes communes :
tests, instantane `MUSIC_PROD/latest.json`, partitions, artefact
(`svm-dataset-*` ou `cnn-dataset-*`), reveil du serveur MLflow, entrainement.
Delais : 120 min pour le SVM, 240 min pour le CNN (CPU).

Configurer `HF_TOKEN`, `HF_USERNAME` et le depot cible dans GitHub Secrets.
La verification de sante MLflow exige aussi la variable `MLFLOW_URI`.
Les secrets applicatifs restent dans les settings du Space, jamais dans l'image.

## Reentrainement SVM et CNN : strategie de partitions train / validation / test

Le workflow [retrain_svm_at_update.yml](retrain_svm_at_update.yml) et son jumeau
[retrain_cnn_at_update.yml](retrain_cnn_at_update.yml) preparent un manifeste de
partitions commun au SVM et au CNN (`training/prepare_shared_dataset.py`).
Les deux partagent le meme groupe de concurrence (`musicai-mixed-training`) :
ils s'executent l'un apres l'autre et ne s'ecrasent pas le manifeste. Le CNN
s'entraine sur CPU (torch CPU) et enregistre un challenger MLflow, sans promotion.
Objectif : **aucune fuite de donnees** entre deux entrainements, pour que les
scores d'un challenger restent comparables a ceux du champion.

Regles :

1. **Un morceau ne change jamais de partition.** Les morceaux deja presents
   dans le manifeste precedent gardent leur partition : un ancien test reste
   en test, une ancienne validation reste en validation, un ancien train reste
   en train. `check_no_leakage` echoue sinon.
2. **Seuls les nouveaux morceaux sont affectes**, par hash deterministe de leur
   identifiant (`filename` pour GTZAN, `track_id` pour la production) et de
   `random_state` : 20 % de test, puis 20 % du reste en validation. Le resultat
   ne depend ni de l'ordre des lignes ni de la date d'ingestion.
3. **Paires d'images identiques** : une paire (harmonique, percussive) deja
   connue suit la partition de sa copie ; plusieurs nouvelles copies sont
   regroupees dans la partition la plus stricte (test, puis validation, puis train).
4. **Exclusions** : un morceau sans paire d'images valides (absente, illisible
   ou differente de 256 x 128) est exclu des deux modeles, avec son motif.
   Seules les lignes de production `clear` ou `reviewed_distinct` sont admises.
5. **Traçabilite** : chaque ligne porte `split` et `split_origin`
   (`inherited` ou `new`), avec les hash des images. Le manifeste et
   l'instantane de production sont conserves en artefact du run.

Persistance : le manifeste est lu puis republie dans
`MUSIC_PROD/partitions/latest.json` (bucket `AWS_BUCKET`). Il est publie avant
l'entrainement : meme si le run echoue, le test reste verrouille. Ne pas
supprimer ce fichier, sauf pour repartir d'un nouveau jeu de test volontairement.

### Premier reentrainement (amorcage)

Sans `latest.json`, [legacy_split.py](../../training/legacy_split.py)
reconstruit les partitions des entrainements initiaux a partir de
`features_30_sec.csv` (`random_state=42`, 20 %) :

| Modele initial | Decoupage |
| --- | --- |
| SVM | split 80/20 stratifie du CSV brut (1000 lignes), sans validation |
| CNN | sans `jazz.00054.wav` (corrompu), CSV trie par genre, split 80/20 puis 20 % du train en validation |

Les deux tests different (200 morceaux chacun, 32 en commun ; 135 morceaux du
test SVM etaient en train du CNN). Le test de depart est donc leur **union**
(368 morceaux), la validation est celle du CNN hors test (127), le reste est en
train (505). Aucun morceau teste par un modele n'a ete appris par l'autre.
Le test est plus gros que 20 % ; il ne change plus ensuite.

Limite : le split CNN est recalcule (tri par genre, version de pandas) ; un
tri different de celui de l'entrainement d'origine pourrait decaler legerement
la liste.

## Preparation du commit et identifiants historiques

Les configurations Airflow, le notebook de generation Fernet, les notebooks
locaux de chargement des modeles et les fichiers generes ont ete retires du
suivi Git, sans effacer leurs copies locales. Les images ajoutees localement
dans `tests/test_data` ne font pas partie de cette reorganisation.

Retirer un fichier de l'index **ne supprime pas ses anciennes versions**.
Des identifiants AWS et une cle Fernet ont ete detectes dans les fichiers
historiques. Verifier et revoquer/remplacer les identifiants encore valides
avant publication. La rotation Fernet doit conserver l'ancienne cle pendant
le rechiffrement des connexions Airflow ; ne pas la remplacer brutalement.
Une purge d'historique, si necessaire, demande une intervention coordonnee
separee. Aucun historique distant n'est reecrit par cette preparation.

Avant le commit, controler `git diff --cached --stat` et
`git diff --cached --check`. Ne pas utiliser `git add .` sans verification.
