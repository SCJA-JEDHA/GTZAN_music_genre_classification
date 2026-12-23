# GTZAN_music_genre_classification

Music Genre Classification project for Jedha Fullstack Datascience and AI Lead by Sandra, Cyril, John and Adrien.

Classification de genre de musiques a partir du classique dataset Kaggle [GTZAN](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification/data)

plus d'infos sur

Repository : [github.com/SCJA-JEDHA/GTZAN_music_genre_classification](https://github.com/SCJA-JEDHA/GTZAN_music_genre_classification)

Have a look at our [Presentation synthesis](https://docs.google.com/presentation/d/1JOfA4HtSO4YcOCctPYvse7PtuaDClwDIyIbTqIlRkzM/edit?slide=id.g3f55c61b1be_0_1#slide=id.g3f55c61b1be_0_1)

L'organisation des scripts d'entraînement et des versions initiales est décrite
dans [training/README.md](training/README.md).

- Le frontend Streamlit se trouve dans [apps/frontend](apps/frontend/README.md).
- Les 2 API de prédiction de genre :
  - model SVM avec 57 features : [apps/api_predict_features](apps/api_predict_features/README.md)
  - Model CNN (reseau de neurones de convolution)  [apps/api_predict_cnn](apps/api_predict_cnn/API_music_predict_image.py)
- Le serveur MLflow se trouve dans [infrastructure/mlflow](infrastructure/mlflow/README.md).
- Airflow local se trouve dans [infrastructure/airflow](infrastructure/airflow/README.md).

<p>Lien du dataset : https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification/data</p>
<p>Lien de l'architecture : https://excalidraw.com/#json=AwdlGt14SUMsoFwYPisCY,k5MgvTOaVuygl5AQTSUjgg</p>
<p>Lien de la revue de classification de musique : https://larevueia.fr/machine-learning-pour-la-classification-automatique-de-musiques-avec-python/</p>

## Architecture de l'application

```mermaid

flowchart TD
    U[Utilisateur] --> F[Frontend Streamlit]
    F -->|features /predict_f| SVM[API de prédiction SVM]
    F -->|spectrogrammes /predict-cnn| CNN[API de prédiction CNN]
    SVM -->|genre prédit| F
    CNN -->|genre prédit| F
    F <-->|audio, catalogue, PCA| S3[(Amazon S3)]

    S3 -->|morceaux utilisateur validés| ETL[Airflow : ETL catalogue]
    ETL -->|catalogue MUSIC_USER| S3
    S3 -->|catalogue publié et référence GTZAN| MON[Airflow : monitoring]
    MON -->|métriques et rapports| ML[MLflow : suivi et registre]
    MON -->|rapport| S3

    S3 -->|audios et référence GTZAN| PROD[ETL MUSIC_PROD expérimental]
    PROD -->|catalogue après contrôles| S3
    S3 -->|GTZAN et MUSIC_PROD| TRAIN[Préparation et entraînement SVM / CNN]
    TRAIN -->|runs, métriques, modèles| ML
    ML -->|chargement des modèles enregistrés| SVM
    ML -->|chargement des modèles enregistrés| CNN
```

![1797632314920](image/README/1797632314920.png)

### Flux principaux

1. **Analyse et prédiction.** Le frontend lit des morceaux GTZAN ou reçoit
   des fichiers utilisateur. Il calcule les caractéristiques et les
   spectrogrammes, puis interroge séparément les API SVM et CNN. Il charge
   aussi depuis S3 les artefacts PCA utilisés pour la projection et les
   recommandations.
2. **Catalogue d'écoute.** Après validation du genre et sauvegarde, le frontend
   écrit les objets et le marqueur du morceau sous `MUSIC_USER/` dans S3.
   L'ETL Airflow publie un catalogue versionné que le frontend peut relire.
3. **Monitoring.** Un DAG Airflow compare le catalogue publié à GTZAN et
   examine l'accord des prédictions avec les genres validés. Les métriques
   et rapports sont enregistrés dans MLflow et S3 ; l'orchestrateur GitHub
   peut consulter les alertes MLflow pour lancer un réentraînement.
4. **Données d'entraînement et modèles.** L'ETL `MUSIC_PROD` prévoit des
   contrôles de doublons et un catalogue distinct de celui d'écoute. Il est
   **expérimental et désactivé par défaut**. Les scripts mixtes préparent un
   manifeste commun, entraînent des challengers SVM et CNN et enregistrent
   leurs résultats dans MLflow. La promotion reste une décision distincte.

L'API d'extraction audio `apps/api_features` expose également `/extract` ;
le frontend actuel calcule ses features et images lui-même pour la prédiction.
La stack Airflow locale utilise Docker Compose, Celery, Redis et PostgreSQL 16
pour ses métadonnées et les résultats des tâches. Le serveur MLflow utilise
son propre backend configuré et son stockage d'artefacts : il ne faut pas
confondre sa base avec celle d'Airflow.

### Organisation du dépôt

```text
apps/
  frontend/              Interface Streamlit et traitement audio
  api_features/          API d'extraction audio
  api_predict_features/  API de prédiction SVM
  api_predict_cnn/       API de prédiction CNN
infrastructure/
  airflow/               DAGs, plugins et stack Airflow locale
  mlflow/                Serveur de suivi et registre des modèles
training/
  svm/                   Entraînement et promotion SVM
  cnn/                   Entraînement CNN
  z_originals/           Scripts et notebooks historiques
  prepare_shared_dataset.py  Préparation du manifeste commun
scripts/                 Préparation des snapshots et reprise historique
tests/
  test_data/             Données utilisées par les tests
docs/					 Documentation, images
.github/workflows/       Validation, entraînement et publication
```

Les workflows GitHub Actions valident les composants ; la publication du
frontend, de l'API SVM et de MLflow sur Hugging Face est manuelle. Le workflow
`train_model.yml` entraîne le SVM sur GTZAN seul et peut promouvoir un modèle si
l'option est choisie ; les entraînements mixtes passent par `orchestrate_retraining`,
qui appelle les workflows SVM et CNN. La comparaison et la promotion validée
passent par `validate_challengers`. Le déploiement de l'API CNN n'est pas
automatisé. Voir le [guide des workflows](.github/workflows/readme_github_actions.md).

# Déploiement de la solution complete

Aucun déploiement n'est automatique : chaque composant se lance ou se publie à
la main. Détail des workflows : [guide GitHub Actions](.github/workflows/readme_github_actions.md).

| Composant                               | Où il tourne                                | Déploiement                                            | Documentation                                                                |
| --------------------------------------- | -------------------------------------------- | ------------------------------------------------------- | ---------------------------------------------------------------------------- |
| MLflow (suivi et registre)              | Space Hugging Face (Docker, port 7860)       | Workflow `mlflow_server.yml`, `confirm_deploy`      | [infrastructure/mlflow](infrastructure/mlflow/README.md)                      |
| API SVM                                 | Space Hugging Face (Docker, port 7860)       | Workflow `api_model_predict.yml`, `confirm_deploy`  | [apps/api_predict_features](apps/api_predict_features/README.md)              |
| API CNN                                 | Docker (`apps/api_predict_cnn`, port 8000) | Manuel : pas de workflow                                | [API_music_predict_image.py](apps/api_predict_cnn/API_music_predict_image.py) |
| Frontend Streamlit                      | Space Hugging Face                           | Workflow `frontend_streamlit.yml`, `confirm_deploy` | [apps/frontend](apps/frontend/README.md)                                      |
| Airflow (ETL, monitoring, rapport)      | Docker Compose local                         | `docker compose up --no-build -d`                     | [infrastructure/airflow](infrastructure/airflow/README.md)                    |
| Réentraînement, validation, promotion | GitHub Actions                               | Réentraînement automatique ou manuel ; validation et promotion manuelles | [guide GitHub Actions](.github/workflows/readme_github_actions.md)            |

## Ordre de mise en place

1. **S3** : un bucket (`AWS_BUCKET`, région `eu-west-3` par défaut) avec les
   préfixes `music-database/` (GTZAN), `MUSIC_USER/` (morceaux utilisateur) et
   `MUSIC_PROD/` (catalogue d'entraînement, partitions, états).
2. **MLflow** : publier le Space, y renseigner `BACKEND_STORE_URI` et
   `ARTIFACT_ROOT`. Les autres composants s'y connectent par
   `MLFLOW_TRACKING_URI` ou `MLFLOW_URI`.
3. **Modèles** : enregistrer un modèle avec l'alias `production_classifier`
   (SVM) et un avec `production_cnn` (CNN). Les API les chargent par alias.
4. **APIs de prédiction** : publier l'API SVM (secrets `MLFLOW_TRACKING_URI`,
   `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`) puis démarrer l'API CNN.
5. **Frontend** : publier le Space avec `API_URL` (SVM), `API_MODEL_CNN_URL`,
   `API_CALCUL_URL`, `AWS_BUCKET` et `MLFLOW_URI`.
6. **Airflow** : voir ci-dessous.
7. **GitHub** : voir « Configuration GitHub ».

## Airflow en local

Depuis `infrastructure/airflow`. Le `.env` local (ignoré par Git) doit contenir
les clés AWS, `AWS_BUCKET`, `MLFLOW_URI`, `POSTGRES_PASSWORD`, les deux URI de
base, la clé Fernet et `AIRFLOW__WEBSERVER__SECRET_KEY` : Compose refuse
une valeur absente (modèle : `airflow.env.example`).

```powershell
cd infrastructure\airflow
docker compose up --no-build -d          # démarrer
docker compose ps                        # état des 7 conteneurs
curl.exe http://127.0.0.1:8080/health    # santé du webserver
docker compose exec airflow-scheduler airflow dags list-import-errors
docker compose down                      # arrêter (jamais « down -v » : supprime la base)
```

Interface : http://127.0.0.1:8080 (aucun compte par défaut ; création avec
`docker compose run --rm airflow-cli users create ...`). Si l'image est absente
ou si `requirements.txt` change : `docker build -t musicai-airflow:2.10.4 infrastructure\airflow`
depuis la racine. Ngrok (profil `tunnel`) n'est pas démarré par défaut.

DAGs : `01b_etl_csv_musicAI2` (ETL du catalogue ; la tâche `process_production`
est désactivée sauf `MUSICAI_PRODUCTION_ETL_ENABLED=true`),
`02_monitoring_drift_musicAI_cyril` (dérive, toutes les 5 minutes) et
`03_retraining_dataset_report_musicAI` (déclenchement manuel : nombre de
morceaux de production nouveaux et candidats au réentraînement). Les DAGs sont
créés en pause : les activer dans l'interface.

## Configuration GitHub

- **Secrets** : `HF_TOKEN`, `HF_USERNAME`, `HF_STREAMLIT_SPACE_REPO`,
  `HF_API_SPACE_REPO`, `HF_MLFLOW_SPACE_REPO`, `MLFLOW_TRACKING_URI`,
  `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`.
- **Variables** : `AWS_BUCKET`, `MLFLOW_URI` et `AWS_DEFAULT_REGION`
  (optionnelle).
- **Environnement `model-promotion`** (Settings → Environments) avec un
  relecteur requis, sinon la promotion n'attend aucune approbation. Les règles
  de protection d'un dépôt privé demandent un plan payant.
- Les workflows n'apparaissent dans l'onglet Actions qu'une fois présents sur
  `main`.

## Cycle de vie d'un modèle

1. Airflow : consulter le rapport `03_retraining_dataset_report_musicAI` et le
   monitoring.
2. GitHub Actions : lancer `orchestrate_retraining` avec `svm`, `cnn` ou `both`
   (partitions stables, alias `challenger`).
3. GitHub Actions : lancer `validate_challengers` ; avec `promote`, un
   relecteur approuve, puis l'alias de production est déplacé et l'ancien
   modèle garde l'alias `previous_production` (retour arrière).
4. Les API chargent le modèle de production par alias : redémarrer leur
   service si elles ne le rechargent pas seules.

## Réentraînement SVM et CNN

Le workflow `orchestrate_retraining` prépare les partitions et appelle les
entraînements SVM et CNN. Le réentraînement mixte
GTZAN + morceaux utilisateur reste aussi réalisable à la main, en local :

1. **Examiner le monitoring et les données.** Une alerte Airflow peut aider à
   déclencher un réentraînement via l'orchestrateur GitHub. Vérifier les labels,
   les doublons et les droits d'accès. Le catalogue d'écoute `MUSIC_USER` n'est
   pas le catalogue d'entraînement `MUSIC_PROD` ; l'ETL qui alimente ce dernier
   est encore expérimental et désactivé par défaut.
2. **Préparer un instantané commun.** Rassembler les features GTZAN, les
   spectrogrammes GTZAN et les catalogues features et images `MUSIC_PROD`
   d'un même instantané. Le script de préparation crée un seul manifeste :
   environ 64 % train, 16 % validation et 20 % test, stratifiés par genre.
   Les morceaux sans paire d'images utilisable sont exclus des deux modèles
   et leur motif figure dans le manifeste. Contrôler ces exclusions.
3. **Entraîner les deux challengers.** Lancer séparément les scripts SVM et
   CNN avec les mêmes entrées et le même manifeste. Le SVM ajuste sur train et
   évalue validation et test ; le CNN ajuste sur train, choisit son époque sur
   validation puis évalue sur test. Les deux vérifient les révisions des
   données avant de commencer.
4. **Contrôler les résultats.** Dans MLflow, vérifier que les deux runs ont
   réussi, comparer leurs manifestes `training_data_manifest.json`, examiner
   les métriques et les exclusions, puis évaluer les challengers. Comparer les
   scores avec prudence si les modèles n'ont pas été évalués sur le même test.
   Conserver l'instantané et le manifeste pour assurer la traçabilité.
5. **Décider de la mise en production séparément.** Les scripts mixtes
   enregistrent un alias `challenger` mais ne promeuvent pas automatiquement
   les modèles. La promotion et le déploiement nécessitent une décision et
   une vérification distinctes.

Les prérequis, commandes et limites sont détaillés dans le
[guide d&#39;entraînement](training/README.md). Le workflow `train_model.yml` utilise
un autre script SVM, limité à GTZAN ; son option de promotion peut être activée
lors de son lancement manuel. Il ne lance pas cette procédure mixte, contrairement
aux workflows `retrain_*_at_update`.

## Caractéristiques audio utilisées par le modele "features" SVM

### 1. Métadonnées et durée

**length** : Le nombre total d'échantillons (samples) dans le fichier audio.
C'est une mesure brute de la durée (30 secondes à 22050 Hz donnent environ 661 500 échantillons).

### 2. Caractéristiques de "Chroma" (Contenu Harmonique)

**chroma_stft_mean / chroma_stft_var** : Ces valeurs calculent la moyenne et la variance d'un chromagramme obtenu par transformée de Fourier à court terme (STFT).
Elles représentent l'intensité des 12 demi-tons de l'octave musicale. C'est l'indicateur principal pour identifier la tonalité ou la progression d'accords.

### 3. Énergie et Volume

**rms_mean / rms_var** : La valeur efficace (Root Mean Square) est la mesure directe de la puissance ou du volume sonore.
La moyenne indique le volume global, tandis que la variance indique si le morceau a une dynamique stable ou s'il y a de grands écarts de volume.

### 4. Forme et Brillance du Spectre

**spectral_centroid_mean / spectral_centroid_var** : Indique le "centre de gravité" du spectre.
Une valeur élevée correspond à un son brillant (beaucoup de hautes fréquences), tandis qu'une valeur faible indique un son plus sourd/sombre.

**spectral_bandwidth_mean / spectral_bandwidth_var** : Mesure l'étendue de la plage de fréquences occupée par le signal.

**rolloff_mean / rolloff_var** : La fréquence de coupure spectrale est le seuil sous lequel se trouve un certain pourcentage (généralement 85 % ou 95 %) de l'énergie.
Elle permet de distinguer les sons riches en hautes fréquences des autres.

### 5. Rugosité et Bruit

**zero_crossing_rate_mean / zero_crossing_rate_var** : Le taux de passage par zéro indique la fréquence à laquelle le signal change de signe.
Des valeurs élevées sont caractéristiques des bruits blancs ou des sons percussifs.

### 6. Séparation HPSS (Harmonique-Percussive)

Ces colonnes proviennent de la technique Harmonic-Percussive Source Separation (HPSS) utilisée par Librosa :
**harmony_mean / harmony_var** : Représente la composante tonale du son (les notes tenues et mélodiques).
**perceptr_mean / perceptr_var** : Souvent noté pour percussive, il représente la composante transitoire (les attaques, les percussions, les bruits brusques).

### 7. Rythme

**tempo** : L'estimation de la vitesse de la musique en battements par minute (BPM).

### 8. Coefficients Cepstraux (MFCC)

**mfcc1_mean à mfcc20_var** : Les 20 coefficients cepstraux sur l'échelle de Mel sont les caractéristiques les plus importantes pour la classification.
Les premiers coefficients (ordres inférieurs) représentent la forme globale de l'enveloppe spectrale et l'identité de l'instrument ou de la voix.
Les coefficients supérieurs capturent des détails spectraux plus fins.

Le dataset fournit la moyenne et la variance pour chacun de ces 20 coefficients sur toute la durée du segment.

Pourquoi Mean et Var ? Pour chaque fenêtre de temps (frame), une valeur est extraite. Comme le morceau dure 30 secondes, le dataset résume ces milliers de valeurs en deux chiffres : la moyenne (l'état général) et la variance (comment cette caractéristique change au cours du temps).
