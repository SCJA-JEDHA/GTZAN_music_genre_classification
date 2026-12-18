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
   et rapports sont enregistrés dans MLflow et S3 ; une alerte ne déclenche
   pas automatiquement de réentraînement.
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
SVM existant entraîne sur GTZAN seul et peut promouvoir un modèle si l'option
est choisie ; les entraînements mixtes et le déploiement CNN ne sont pas
automatisés par ces workflows. Voir le [guide des workflows](.github/workflows/readme_github_actions.md).

## Réentraînement SVM et CNN

Le réentraînement mixte GTZAN + morceaux utilisateur est une procédure
manuelle :

1. **Examiner le monitoring et les données.** Une alerte Airflow peut aider à
   décider d'un réentraînement, mais ne le déclenche pas. Vérifier les labels,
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
[guide d&#39;entraînement](training/README.md). Le workflow GitHub existant utilise
un autre script SVM, limité à GTZAN ; son option de promotion peut être activée
lors de son lancement manuel. Il ne lance pas cette procédure mixte.

## Caractéristiques audio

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
