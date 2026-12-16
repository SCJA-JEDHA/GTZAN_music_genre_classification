# Entraînement des modèles

- `svm/` contient le script SVM courant, sa promotion et ses dépendances.
  Le workflow GitHub Actions utilise ce dossier. L'entraînement réel reste
  déclenché manuellement ; son comportement et ses paramètres sont inchangés.
- `svm/train_model_features.py` est un point d'entrée séparé pour entraîner
  un challenger sur GTZAN et un catalogue production. Il attend les colonnes
  de features GTZAN ainsi que `track_id`, `session_id`, `label` et
  `dedup_status` (`clear` ou `reviewed_distinct`) pour chaque ligne production.
  Il rejette les statuts en attente, genres inconnus et valeurs non finies,
  puis journalise les métriques et le challenger dans MLflow sans promotion.
  Exemple local :

  ```powershell
  python training\svm\train_model_features.py --gtzan chemin\gtzan.csv --production chemin\production.csv
  ```

  Le prototype ETL peut publier deux catalogues et un manifeste commun. Pour
  consommer le catalogue features d'un instantané :

  ```powershell
  python training\svm\train_model_features.py --gtzan s3://<bucket>/<gtzan.csv> --production-manifest s3://<bucket>/MUSIC_PROD/latest.json
  ```

  L'URI GTZAN, l'URI du manifeste et le contenu du manifeste sont journalisés
  dans MLflow. Le workflow existant n'utilise pas encore ce script. L'ETL
  reste expérimental et désactivé ; ne pas attribuer manuellement `clear` à un
  morceau non vérifié. Une erreur de détection ou de revue peut introduire des
  doublons et fausser l'évaluation train/test.
- `originals/cnn/` conserve le script CNN initial, ses notebooks et ses notes.
  Il pourra servir de base à un futur entraînement sur EC2, après vérification.
- `originals/svm/` conserve les deux scripts SVM initiaux.
- `originals/pca/` conserve les premières expérimentations PCA.

Les fichiers de `originals/` sont conservés sans modification de leur contenu :
ce ne sont pas des points d'entrée automatisés ni des entraînements validés
après déplacement. Le script PCA contient notamment de la syntaxe de notebook.
Les chemins relatifs, données, versions de dépendances et configurations
historiques doivent être vérifiés avant toute réutilisation. Le script CNN
contient notamment une fonction de suppression de données locales : examiner
ses effets avant exécution.

Les fichiers `.env` et les données locales ne sont pas déplacés. Configurer les
variables nécessaires dans l'environnement d'exécution sans versionner de
secrets. Pour le SVM, `MLFLOW_TRACKING_URI` est nécessaire ; le dataset par
défaut est sur S3 et `--data` permet d'indiquer un autre CSV.

Le notebook `2_model_train/02-Conversion_rate_challenge_template_Cyril.ipynb`
et les données MLflow historiques de `Model_Train/` restent à leur emplacement
actuel en attendant leur identification. Aucune donnée n'a été supprimée.
