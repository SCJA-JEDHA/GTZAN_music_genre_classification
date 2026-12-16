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
