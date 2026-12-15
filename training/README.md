# Entraînement des modèles

- `svm/` contient le script SVM courant, sa promotion et ses dépendances.
  Le workflow GitHub Actions utilise ce dossier. L'entraînement réel reste
  déclenché manuellement ; son comportement et ses paramètres sont inchangés.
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
