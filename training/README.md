# Entraînement des modèles

- `svm/` contient les scripts SVM, leur promotion et leurs dépendances.
  Le workflow `train_model.yml` conserve le déclenchement manuel du modèle
  GTZAN seul ; le workflow SVM mixte est décrit ci-dessous.
- `svm/train_model_features.py` est un point d'entrée séparé pour entraîner
  un challenger sur GTZAN et un catalogue production. `cnn/train_cnn.py`
  entraîne un challenger CNN sur les mêmes morceaux et partitions. Les deux
  utilisent le manifeste commun préparé ci-dessous. Le SVM attend les colonnes
  de features GTZAN ainsi que `track_id`, `session_id`, `label` et
  `dedup_status` (`clear` ou `reviewed_distinct`) pour chaque ligne production.
  Il rejette les statuts en attente, genres inconnus et valeurs non finies,
  puis journalise les métriques et le challenger dans MLflow sans promotion.
  Installer `svm/requirements.txt` pour le SVM et la préparation, ou
  `cnn/requirements.txt` pour le CNN. Les commandes suivantes s'exécutent
  depuis la racine du dépôt et nécessitent `MLFLOW_TRACKING_URI` pour les
  entraînements.

  D'abord préparer **une seule fois** les partitions communes :
  ```powershell
  python -m training.prepare_shared_dataset --gtzan chemin\gtzan.csv --production-manifest s3://<bucket>/MUSIC_PROD/latest.json --gtzan-image-base chemin\Data --output chemin\partitions.json
  ```

  Lors d'un réentraînement, passer le manifeste précédent avec
  `--previous-manifest chemin\partitions_precedentes.json` : les morceaux déjà
  en train, validation ou test y restent (le test ne fuit jamais vers le
  train), seuls les nouveaux morceaux sont répartis par hachage déterministe
  de leur identifiant, et une paire d'images identique à une image existante
  suit sa partition. L'orchestrateur `orchestrate_retraining.yml` conserve ce manifeste dans
  `MUSIC_PROD/partitions/latest.json`. S'il n'existe pas encore (premier
  réentraînement), `python -m training.legacy_split --gtzan chemin\features_30_sec.csv
  --output chemin\partitions_precedentes.json` reconstruit les partitions des
  entraînements initiaux : le SVM (split 80/20 du CSV brut) et le CNN (CSV trié
  sans `jazz.00054.wav`, 80/20 puis validation 20 %) n'ont pas le même test,
  donc le test est leur **union** (368 morceaux), la validation est celle du
  CNN hors test, le reste est en train.

  La préparation lit les deux catalogues de l'instantané `MUSIC_PROD`. Par
  défaut elle cherche les images GTZAN dans `Data/img_harmo/<genre>/` et
  `Data/img_percu/<genre>/`, avec le nom transformé par l'ancien script CNN
  (`.wav` vers `.png`, puis `.0` vers `0`). Un CSV alternatif peut être
  fourni avec `--gtzan-images` : colonnes `filename`, `label`, `harmo_path`,
  `percu_path`. Les chemins relatifs sont résolus depuis `--gtzan-image-base`.

  Pour des catalogues locaux, remplacer `--production-manifest` par
  `--production chemin\features.csv --production-images chemin\images.csv
  --production-image-base chemin\images` ; le CSV images production utilise
  `track_id`, `session_id`, `label`, `dedup_status`, `harmo_key`, `percu_key`.
  Les racines d'images peuvent également être des URI S3. Les métadonnées
  contradictoires et les erreurs d'accès interrompent la préparation.

  Un morceau absent du catalogue images ou dont une image est absente,
  illisible ou de dimensions différentes de 256 × 128 est exclu des **deux**
  modèles et apparaît avec son motif dans `partitions.json`. Aucun fichier
  source n'est supprimé. La préparation échoue si un genre disparaît ou si
  les données restantes ne permettent pas une stratification. Contrôler la
  liste des exclusions avant entraînement ; notamment, l'ancien CNN excluait
  `jazz.00054.wav`.

  Par défaut, on réserve 20 % au test puis 20 % des 80 % restants à la
  validation : environ 64 % train, 16 % validation, 20 % test, avec
  stratification par genre et arrondis selon les effectifs. Les proportions
  et la graine se définissent à la préparation uniquement. Le SVM ajuste son
  modèle sur train et calcule les scores de validation et test ; le CNN ajuste
  sur train, choisit son époque sur la loss de validation, puis évalue le
  modèle retenu sur test. Il ne faut pas utiliser test pour choisir le modèle.
  Les images d'entraînement CNN sont éventuellement retournées horizontalement
  ensemble ; validation et test ne sont pas augmentés.

  Ensuite, réutiliser le **même fichier** et les mêmes entrées :

  ```powershell
  python -m training.svm.train_model_features --gtzan chemin\gtzan.csv --production-manifest s3://<bucket>/MUSIC_PROD/latest.json --shared-manifest chemin\partitions.json
  python -m training.cnn.train_cnn --gtzan chemin\gtzan.csv --production-manifest s3://<bucket>/MUSIC_PROD/latest.json --shared-manifest chemin\partitions.json
  ```

  Avec des CSV locaux, utiliser `--production chemin\features.csv` dans les
  deux commandes. Chaque lancement vérifie les identités, labels, révisions
  des features et SHA-256 des images avant entraînement et échoue si une
  entrée a changé. Il faut donc conserver un instantané stable : si
  `latest.json` a changé, utiliser le catalogue correspondant ou refaire la
  préparation et **les deux** entraînements. Ces vérifications ne prouvent
  pas que des images associées à tort dans un catalogue correspondent
  acoustiquement au morceau : les catalogues doivent être fiables.

  Le workflow `.github/workflows/orchestrate_retraining.yml` lance le SVM mixte
  après un push modifiant `svm/train_model_features.py` sur `main`, `dev` ou
  `record_music_prod`, et le CNN lors d'un changement du code CNN. Il peut aussi
  être lancé manuellement depuis Actions avec le choix `svm`, `cnn` ou `both`.
  Le cron consulte les alertes MLflow toutes les 15 minutes sur la branche par
  défaut ; voir le guide GitHub Actions pour la limite de 24 heures. Pour que GitHub
  propose ce lancement, le workflow doit aussi être présent sur la branche
  par défaut. Il nécessite la variable GitHub `AWS_BUCKET`, les
  secrets `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` et
  `MLFLOW_TRACKING_URI`, et éventuellement la variable `AWS_DEFAULT_REGION`
  (par défaut `eu-west-3`). Le bucket doit contenir le CSV et les images
  GTZAN sous `music-database/gtzan-dataset-music-genre-classification/Data/`,
  ainsi que `MUSIC_PROD/latest.json` et les catalogues référencés. Si le
  manifeste manque, le workflow échoue : il ne remplace pas le catalogue de
  production par `MUSIC_USER`.

  Il fige les clés des catalogues du dernier instantané, prépare les
  partitions et conserve le manifeste de production et les partitions comme
  artefacts GitHub. Examiner les exclusions dans ces partitions. Le modèle
  est enregistré comme challenger, ce qui déplace l'alias MLflow `challenger`,
  sans promotion automatique en production. Les jobs SVM
  mixtes sont sérialisés entre exécutions ; GitHub peut remplacer une exécution
  en attente par une plus récente. Dans une même exécution, SVM et CNN peuvent
  s'entraîner en parallèle sur le même instantané. Le CNN utilise le CPU GitHub.

  L'URI GTZAN, l'URI du catalogue et, si fourni, le manifeste de production
  sont journalisés dans MLflow. L'ETL
  reste expérimental et désactivé ; ne pas attribuer manuellement `clear` à un
  morceau non vérifié. Une erreur de détection ou de revue peut introduire des
  doublons et fausser l'évaluation train/test.

  Chaque nouveau run des deux scripts enregistre l'artefact MLflow
  `training_data_manifest.json`, consultable dans les artefacts du run lié à
  la version du modèle. Comparer les lignes de ces deux artefacts pour confirmer
  qu'ils utilisent le même manifeste. Chaque ligne indique sa source, son rang dans le
  fichier source, son nom GTZAN ou son `track_id` et `session_id` production,
  son label, sa révision et sa partition effective : `train`, `validation`,
  `test` ou `excluded`. Les lignes incluses contiennent aussi les chemins et
  révisions des images.
  La révision SHA-256 couvre le label et les valeurs numériques utilisées,
  avec leurs noms et leur ordre. Elle permet de comparer une ligne à une version
  conservée du catalogue ; elle ne permet pas de reconstituer les features.
  Les chemins des données restent dans les paramètres du run.

  Considérer uniquement les runs terminés avec succès et leur modèle associé.
  `train` signifie utilisé pour ajuster ce modèle ; `validation` sert au suivi
  et à la sélection d'époque CNN ; `test` signifie évalué, pas entraîné,
  **pour ce run**. Une même ligne peut avoir une autre partition
  dans un autre run. Pour savoir si une révision est utilisée par le challenger
  ou le modèle de production, consulter le manifeste du run associé à l'alias
  correspondant. Sans manifeste pour un ancien modèle, son utilisation des
  données est **inconnue**, pas « jamais entraînée ».

  Ce suivi ne modifie ni l'admissibilité des morceaux ni la sélection des
  données : le catalogue d'écoute `MUSIC_USER` n'est pas le catalogue
  `MUSIC_PROD` dédupliqué. Le script GTZAN seul `train.py` ne
  produit pas ce manifeste ; aucune interface globale de statut n'est
  encore fournie.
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
