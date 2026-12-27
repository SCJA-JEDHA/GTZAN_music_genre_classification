---
title: Music Streamlit
emoji: 🌍
colorFrom: purple
colorTo: yellow
sdk: docker
pinned: false
short_description: Analyse & Classification Musicale  GTZAN
---

Check out the configuration reference at https://huggingface.co/docs/hub/spaces-config-reference

## Lancement local

Depuis la racine du dépôt, avec l'environnement Python du projet :

```powershell
Set-Location apps\frontend
streamlit run streamlit_music_app4.py
```

Le fichier `.env` local appartient à ce dossier et ne doit pas être versionné.
Le workflow publie le contenu de `apps/frontend` à la racine du Space
Hugging Face ; les pull requests exécutent les tests sans déploiement.
La publication est manuelle : lancer le workflow Streamlit avec
`confirm_deploy` coché. Un push ou une fusion vers `dev` ne déploie plus le
Space. Le snapshot ne contient ni historique Git, ni secrets locaux.

## Version et identification du déploiement

[`version.json`](version.json) centralise la version, la mention du projet et
son lien GitHub. Ces informations s'affichent sous les boutons de réveil
dans la barre latérale.

- Format `MAJOR.MINOR.PATCH` : incrémenter `PATCH` pour une correction, `MINOR`
  pour une fonctionnalité compatible et `MAJOR` pour une rupture de compatibilité.
  Modifier ce seul fichier pour changer le numéro ou la mention du projet ;
  un tag Git `vX.Y.Z` peut identifier les releases correspondantes.
- Dans le dépôt, garder `commit` et `commit_date` à `null`. Sans métadonnées
  de déploiement, l'interface indique explicitement « Développement local ».
- Après validation des tests, le workflow manuel génère le snapshot avec
  `prepare_hf_snapshot.py --stamp-version`. Il renseigne ces deux champs
  **uniquement dans la copie déployée**, sans modifier le fichier source.
  Un checkout non propre est refusé pour ne pas attribuer du code local
  à un autre commit.
- `commit` est le SHA complet du commit source `HEAD` ; `commit_date` est
  sa date Git de commit (`%cI`, avec fuseau), affichée en UTC. Ce n'est
  ni la date de build, ni celle du commit créé dans le Space Hugging Face.
  Le couple version + SHA identifie précisément une révision déployée.
- Des métadonnées absentes ou invalides déclenchent un message d'erreur visible,
  jamais une date inventée.

## Catalogue GTZAN et morceaux utilisateur ETL

[`musicai_catalog.py`](musicai_catalog.py) centralise les chemins S3 partagés
avec les deux DAGs, notamment `OUTPUT_KEY_FEATURES` et `OUTPUT_KEY_SPECTRO`.
Les chemins d'ingestion existants et les deux CSV sous `MUSIC_USER/output/`
restent inchangés : aucune migration ni suppression S3 n'est automatique.

Après les deux concaténations, la tâche `publish_catalog` publie :

```text
MUSIC_USER/catalog/
  snapshots/<sha256>/features.csv
  snapshots/<sha256>/spectro.csv
  latest.json
```

Le manifeste est écrit en dernier, après contrôle des identifiants, genres,
features numériques finies et présence des audios/images. Une publication
interrompue ne remplace pas le dernier snapshot complet. Les fichiers audio
restent sous `MUSIC_USER/music_files/<track_id>.wav` : il s'agit du segment
analysé de 30 secondes, cohérent avec les features, pas de l'original complet.

La fonction `collect_user_tracks` lit uniquement cette publication ETL.
Les morceaux apparaissent dans la sélection database, les recommandations
et le graphique PCA, avec leur nom d'origine et un identifiant distinct.
Dans la liste de chaque genre, les morceaux utilisateur sont affichés avant
ceux de GTZAN.
Leurs features sont transformées dans l'ordre attendu par le pipeline PCA
existant, **sans le réentraîner ni modifier les artefacts GTZAN**.
Un pipeline indisponible n'empêche pas l'écoute ; un message indique
l'impossibilité de projeter les nouveaux morceaux.

Le catalogue utilisateur est mis en cache 60 secondes. Le bouton
« Actualiser le catalogue » permet de relire immédiatement le manifeste,
sans appeler les API de prédiction ni écrire sur S3.

Les anciennes lignes sans `track_id` restent conservées dans les sorties
historiques, mais ne sont pas publiées automatiquement. Leur rapprochement
audio/features/genre exige une reprise contrôlée, notamment en cas de noms
réutilisés ou de labels contradictoires. Les dossiers de tests ne sont pas lus.
Cette disponibilité à l'écoute ne vaut **ni validation anti-doublon audio,
ni admissibilité au train, ni preuve d'utilisation par un entraînement**.
Le catalogue `MUSIC_PROD/` et ses contrôles restent séparés et inchangés.

Pour activer cette évolution : appliquer le montage partagé documenté dans
le README Airflow, exécuter une fois le DAG ETL, puis actualiser le catalogue.
Le Space doit aussi recevoir les nouveaux fichiers via son déploiement manuel.

## Compatibilité du pipeline PCA

Le frontend et ses tests utilisent `scikit-learn==1.8.0`, version indiquée
par le pipeline PCA existant. Les environnements d'entraînement et des API
gardent leurs propres dépendances : ne pas installer leurs requirements dans
le même venv que le frontend.

Un pickle scikit-learn n'est pas garanti compatible entre versions. Le
frontend refuse une version incompatible et affiche les deux versions au
lieu d'utiliser un modèle potentiellement incorrect ou de masquer le problème.
Après un réentraînement, publier ensemble `pca_pipeline.pkl` et `X_pca.csv`
issus du même pipeline, puis aligner la version du frontend et des tests sur
celle de l'entraînement. Ne charger que des artefacts de confiance.

L'ancienne option `global.dataFrameSerialization` a été retirée de la
configuration Streamlit ; la sérialisation par défaut est utilisée.

## Ingestion des morceaux utilisateurs

- Le bouton de relance entre Load et Up réessaie uniquement les prédictions manquantes ou en échec pour les morceaux encore en session. Il réutilise les features et images déjà calculées, sans renvoyer les appels réussis, modifier les genres validés ni sauvegarder sur S3. Il est désactivé si aucune prédiction n'est à relancer. Les nouveaux échecs restent visibles et peuvent être réessayés.
- Un fichier doit durer au moins 45 secondes après retrait des silences en début et fin. Le segment de 15 à 45 secondes est analysé. Après validation du genre et sauvegarde, le fichier original complet est conservé sous `MUSIC_USER/originals/<track_id>.<extension>`, avec le segment, les features, les images et le nom saisi. Les éventuels silences à l'intérieur du segment sont conservés.
- Chaque morceau reçoit un `track_id` unique. Les objets S3 et les deux CSV par morceau sont indépendants des noms d'origine et des autres sessions.
- Le marqueur `MUSIC_USER/committed/<track_id>.json` est créé en dernier et indique la clé du fichier original. Le DAG `01b_etl_csv_musicAI2` ne traite que les nouveaux CSV par morceau disposant de ce marqueur. Réessayer une sauvegarde incomplète utilise les mêmes clés ; une sauvegarde déjà terminée n'est pas réécrite. Un ancien marqueur peut être complété si le fichier original est encore présent dans la session.
- Les CSV comportent `track_id`, `session_id`, `original_name`, `genre_user`, les prédictions et `pipeline_version`. La colonne `label` contient le genre validé dans les deux CSV. `date_heure` est enregistrée en UTC.
- Le DAG lit `MUSIC_USER/features/` et `MUSIC_USER/spectro/` et écrit ses deux catalogues dans `MUSIC_USER/output/`. Il conserve les lignes historiques déjà présentes dans ces catalogues.
- Les rôles AWS doivent notamment permettre la lecture des marqueurs et objets nécessaires, l'écriture des objets concernés et le listage des préfixes utilisés. Vérifier ces autorisations avant le déploiement.
- Les boutons de fusion manuelle sont masqués par défaut. `ENABLE_CATALOG_ADMIN=true` les réactive pour tous les visiteurs : ce réglage **n'est pas une authentification** et nécessite une protection d'accès séparée.

La sauvegarde n'est pas une transaction S3 : des objets sans marqueur peuvent subsister après un échec. Ils sont ignorés par le DAG et par la fusion manuelle ; une nouvelle tentative depuis la session les réutilise. Les originaux complets des anciennes sessions ne sont pas reconstitués. Aucune durée de conservation ni suppression automatique à la déconnexion n'est configurée ici. Définir les droits d'accès, l'information des utilisateurs, la durée de conservation et une politique de nettoyage avant ouverture au public.

## Plan de migration des données historiques

Aucune migration ou suppression n'est exécutée automatiquement. Les anciens CSV par session et objets audio/images restent inchangés ; le nouveau DAG ne réimporte pas automatiquement les anciens CSV.

Déployer le frontend et le DAG de façon coordonnée, après un essai sur un bucket de test. L'ancien frontend ne crée pas les marqueurs exigés par le nouveau DAG ; les morceaux déposés dans l'ancien format pendant la transition nécessiteront le traitement historique ci-dessous.

Avant toute migration : inventorier les CSV et objets existants, sauvegarder les catalogues consolidés, repérer les noms ayant pu être écrasés et vérifier les droits d'utilisation. Définir ensuite un identifiant par morceau, rapprocher et contrôler audio, images et étiquette ; les collisions historiques ne sont pas forcément récupérables. Tester la conversion vers le nouveau contrat et la déduplication sur un préfixe isolé, comparer les résultats, puis demander une validation explicite avant tout transfert en production. Conserver les originaux et prévoir un retour arrière.

Les nouveaux champs de métadonnées ne sont pas directement des variables d'entraînement. Avant réutilisation, sélectionner les colonnes attendues par le modèle, vérifier le schéma et les étiquettes, et éviter d'utiliser les mêmes morceaux dans les jeux d'entraînement et d'évaluation.

## Tests ciblés

Avec l'environnement Python du projet :

```powershell
python -m pytest tests\test_regressions.py tests\test_user_ingestion.py -q
```

Les tests S3 utilisent `moto` ; ils ne vérifient ni les droits AWS réels ni l'exécution d'Airflow en production.
