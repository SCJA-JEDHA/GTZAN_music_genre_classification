# Entraînement du CNN challenger (`train_cnn.py`)

Ce script entraîne un challenger CNN sur les mêmes morceaux et les mêmes
partitions que le SVM mixte. Le mode opératoire est identique à celui du SVM
([train_model_features.py](../svm/train_model_features.py)) : seule la
partie modèle diffère. La préparation commune est décrite dans
[training/README.md](../README.md).

## Prérequis

- Dépendances : `cnn/requirements.txt`, depuis la racine du dépôt.
- Variable d'environnement `MLFLOW_TRACKING_URI` (obligatoire pour l'entraînement).
- Accès S3 (identifiants AWS dans l'environnement) si les entrées sont sur S3.
- Un manifeste commun `partitions.json` préparé **une seule fois** avec
  `python -m training.prepare_shared_dataset` (voir
  [training/README.md](../README.md)).

## Commande

```powershell
python -m training.cnn.train_cnn --gtzan chemin\gtzan.csv --production-manifest s3://<bucket>/MUSIC_PROD/latest.json --shared-manifest s3://<bucket>/MUSIC_PROD/partitions/latest.json
```

Arguments :

| Argument | Obligatoire | Rôle |
| --- | --- | --- |
| `--gtzan` | oui | CSV GTZAN local ou S3 (`features_30_sec.csv`). |
| `--production-manifest` | oui, ou `--production` | Manifeste S3 `MUSIC_PROD/latest.json` : le CSV features et les images sont lus à partir de lui. |
| `--production` | oui, ou `--production-manifest` | CSV production local ou S3, sans manifeste. Les deux options sont exclusives. |
| `--shared-manifest` | oui | Manifeste commun, **local ou `s3://bucket/clé`**. |
| `--epochs` | non | Nombre maximum d'époques (défaut 200). |
| `--patience` | non | Arrêt anticipé sur la loss de validation (défaut 7). |
| `--batch-size` | non | Taille des lots (défaut 32). |
| `--learning-rate` | non | Taux d'apprentissage (défaut 1e-4). |
| `--weight-decay` | non | Décroissance des poids (défaut 0.01). |
| `--random-state` | non | Graine (défaut 42). |

## Déroulement

1. **Lecture des entrées.** Le CSV GTZAN et le catalogue production sont lus
   (local ou S3). Le manifeste commun est chargé par `_load_shared_manifest`
   de [shared_dataset.py](../shared_dataset.py) : une URI `s3://` est lue dans
   S3, un chemin local est lu sur disque. Cette fonction est la même que
   celle utilisée par le SVM.
2. **Validation.** `validate_manifest` vérifie la version du schéma, les
   colonnes, les identités, les labels, les révisions des features et les
   SHA-256 des images. Le script s'arrête si une entrée a changé.
3. **Chargement des images.** Seules les lignes non `excluded` sont utilisées.
   Chaque image est vérifiée (SHA-256 et dimensions 256 × 128), puis convertie
   en deux canaux (`harmo`, `percu`) en niveaux de gris, normalisés dans
   [-1, 1].
4. **Entraînement.** Le CNN est ajusté sur `train` avec AdamW. Les images de
   `train` peuvent être retournées horizontalement ; `validation` et `test`
   ne sont pas augmentés. L'époque retenue est celle de la meilleure loss de
   `validation`, avec arrêt après `--patience` époques sans amélioration.
5. **Évaluation.** Accuracy et F1 pondéré sont calculés sur `validation` et
   `test`. Le modèle retenu n'est pas choisi sur `test`.
6. **Enregistrement MLflow.** Le run est créé dans l'expérience
   `audio_classifier` avec les paramètres (chemins d'entrée, hyperparamètres,
   périphérique), les métriques, le modèle `MGC_images_CNN_challenger` et
   les artefacts suivants :
   - `training_data_manifest.json` : le manifeste commun, avec `run_id` ;
   - `label_mapping.json` ;
   - `production_manifest.json`, si `--production-manifest` est utilisé.

   L'alias MLflow `challenger` est déplacé vers la nouvelle version. Aucune
   promotion en production n'est faite.

## Points de cohérence avec le SVM

| Élément | SVM | CNN |
| --- | --- | --- |
| Manifeste commun | `--shared-manifest` local ou S3 | `--shared-manifest` local ou S3 |
| Lecture du manifeste | `_load_shared_manifest` | `_load_shared_manifest` |
| Validation | `validate_manifest` | `validate_manifest` |
| Artefact `training_data_manifest.json` | oui | oui |
| Alias produit | `challenger` | `challenger` |

Pour comparer deux modèles, utiliser **le même fichier** de manifeste et les
mêmes entrées GTZAN et production.

## Limites

- Le workflow `.github/workflows/retrain_cnn_at_update.yml` se déclenche sur un
  push modifiant `train_cnn.py` et peut être lancé à la main. Son comportement
  n'a pas encore été validé sur GitHub, et `training/README.md` dit que le CNN
  n'est pas lancé automatiquement : voir le guide de reprise ci-dessous.
- Les métriques ne sont comparables que si le manifeste commun et les
  catalogues sont identiques.
- Les images doivent avoir été vérifiées dans le catalogue : la validation
  contrôle les empreintes, pas la correspondance acoustique.

## Guide de reprise pour terminer le travail

Ce guide s'adresse à un développeur qui reprend le travail. Il indique ce qui
est en place, ce qui reste à faire et comment le valider.

### Ce qui est en place

- **Manifeste commun** : `--shared-manifest` accepte un chemin local ou une URI
  `s3://bucket/clé`. Le chargement est fait par `_load_shared_manifest`, défini
  dans [shared_dataset.py](../shared_dataset.py) et utilisé par le SVM
  ([train_model_features.py](../svm/train_model_features.py)) et par le CNN.
- **Vérifications avant entraînement** : `validate_manifest` contrôle le schéma,
  les colonnes, les identités, les labels, les révisions des features et les
  SHA-256 des images. Le CNN contrôle en plus les dimensions 256 × 128.
- **Traçabilité MLflow** : chaque run journalise `training_data_manifest.json`
  (avec `run_id`), `label_mapping.json`, les paramètres d'entrée et, si
  `--production-manifest` est utilisé, `production_manifest.json`. L'alias
  `challenger` est déplacé ; aucune promotion n'est faite.
- **Tests** : dans [test_train_model_features.py](../../tests/test_train_model_features.py),
  `test_shared_manifest_is_loaded_the_same_way_for_svm_and_cnn_from_s3` couvre
  la lecture S3 et locale ; les tests CNN existants vérifient le manifeste et
  l'enregistrement MLflow. Dernière exécution : 21 tests passés dans ce fichier.

### Ce qui reste à faire

Ces points ne sont **pas** faits.

1. **Suite complète** : lancer `C:\Work\venv311_music\Scripts\python.exe -m pytest`
   à la racine, pas seulement `test_train_model_features.py`. Le lint n'a pas
   été fait : `pyflakes` n'est pas installé dans le venv. Utiliser le linter du
   projet, ou l'installer puis lancer `python -m pyflakes` sur
   `training/cnn/train_cnn.py`, `training/svm/train_model_features.py` et
   `training/shared_dataset.py`.
2. **Dépendances** : vérifier que `training/cnn/requirements.txt` existe et que
   le workflow l'utilise (il installe aujourd'hui `torch` et `pytest` à la main).
3. **Workflow GitHub** : `retrain_cnn_at_update.yml` n'a jamais tourné sur
   GitHub. Vérifier les variables et secrets (`vars.AWS_BUCKET`,
   `vars.AWS_DEFAULT_REGION`, `secrets.AWS_ACCESS_KEY_ID`,
   `secrets.AWS_SECRET_ACCESS_KEY`, `secrets.MLFLOW_TRACKING_URI`), la présence
   de `MUSIC_PROD/latest.json` et des catalogues, puis trancher le
   déclenchement : le push sur `train_cnn.py` contredit
   [training/README.md](../README.md). Corriger le workflow ou le README.
   Le workflow SVM partage le même `concurrency` et le même manifeste
   `MUSIC_PROD/partitions/latest.json` : ne pas les lancer à la main en parallèle.
4. **Entraînement réel** : aucun entraînement CNN réel n'a été lancé ; les tests
   utilisent de petites données et un MLflow local. Avant de le considérer prêt :
   - préparer le manifeste commun sur les données réelles
     (`python -m training.prepare_shared_dataset ...`, voir
     [training/README.md](../README.md)) ;
   - lancer `train_cnn.py` avec `MLFLOW_TRACKING_URI` réel ;
   - contrôler les exclusions, `best_epoch`, les métriques `validation_*` et
     `test_*`, et les artefacts du run ;
   - vérifier que `training_data_manifest.json` du CNN est identique à celui du
     SVM pour le même `--shared-manifest` (hors `run_id`).
5. **Airflow et ETL** (même chaîne de données, hors CNN) :
   - le paragraphe README sur le lancement d'Airflow en local, demandé le 20 déc.,
     n'a pas été écrit ;
   - le DAG `03_retraining_dataset_report_musicAI` n'a été testé que sur S3
     simulé : le décompte réel reste à faire, une fois les identifiants AWS
     configurés ;
   - le traitement de production raccordé au DAG `01b` n'a pas été testé de bout
     en bout (état au 16 déc.).
6. **Commit** : rien n'est commité. Relire `train_cnn.py`,
   `train_model_features.py`, `shared_dataset.py`, les tests et les README avant
   tout commit. Ne pas commiter de fichiers sensibles ou générés.

### Procédure de reprise

1. Lire [training/README.md](../README.md), puis le mode opératoire ci-dessus.
2. Lancer la suite de tests complète (point 1).
3. Trancher le déclenchement du workflow CNN (point 3).
4. Entraîner sur données réelles et comparer les manifestes (point 4).
5. Traiter les points Airflow et ETL (point 5).
6. Relire puis commiter (point 6).

### Points d'attention

- Ne jamais mettre d'identifiants AWS ou de secrets dans le code ou le dépôt.
- Ne pas changer le manifeste commun entre deux entraînements sans refaire
  **les deux** modèles, sinon leurs métriques ne sont pas comparables.
- Le test ne sert jamais à choisir le modèle : la sélection d'époque du CNN se
  fait sur `validation`.
