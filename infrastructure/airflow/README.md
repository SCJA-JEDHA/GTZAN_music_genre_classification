# 🚀 Introduction à Airflow & ETL

## Emplacement dans MusicAI

La stack locale est maintenant dans `infrastructure/airflow`. Depuis la racine
du dépôt :

```powershell
Set-Location infrastructure\airflow
docker compose config --quiet
```

Le déplacement conserve les DAGs, plugins, fichiers `.env`, configurations,
logs et données locaux. Le nom Compose reste `08_airflow_complete` afin de
réutiliser le volume `08_airflow_complete_postgres-db-volume`. Si l'installation
existante utilisait un autre nom via `-p` ou `COMPOSE_PROJECT_NAME`, conserver
exactement cette surcharge. Vérifier également les éventuels chemins absolus
`AIRFLOW_PROJ_DIR` et `ENV_FILE_PATH` dans la configuration locale.

Le Compose conserve PostgreSQL 16 pour les métadonnées Airflow et le backend
de résultats Celery. Ne pas changer sa version majeure sans migration et
sauvegarde du volume. L'image Airflow utilise le pilote `psycopg2-binary` ;
une connexion et une requête ont été vérifiées sur un PostgreSQL 16 temporaire,
ainsi que la migration initiale des métadonnées Airflow, sans utiliser le
volume existant. Ces tests ne valident pas toute la stack.

Ne pas lancer les anciennes et nouvelles stacks simultanément, ni utiliser
`down -v` pour cette migration : aucun volume ne doit être supprimé ou recréé.
Les conteneurs déjà démarrés gardent leurs anciens bind mounts ; prévoir leur
recréation depuis ce dossier lors d'un arrêt planifié.

Avant cet arrêt, sauvegarder la base PostgreSQL et conserver la clé Fernet
locale pour pouvoir relire les connexions chiffrées. Vérifier le nom du volume
effectivement utilisé et les bind mounts existants. La configuration et le
notebook Fernet ne sont plus suivis par Git, mais leurs copies locales sont
conservées. Ne pas régénérer la clé pendant un simple déplacement.
Aucun conteneur ni volume existant n'est arrêté ou modifié automatiquement.

Les DAGs actifs sont `dags/01b_etl_concat_csv2.py` (catalogues utilisateurs)
et `dags/02_monitoring_AF2.py` (monitoring sans réentraînement automatique).
La CI [airflow.yml](../../.github/workflows/airflow.yml) vérifie leur syntaxe,
la configuration Compose et les tests d'ingestion et de monitoring avec S3
simulé. Elle construit aussi l'image et vérifie les imports réels des DAGs,
les migrations et l'exécution d'une tâche par scheduler/Celery sur des services
temporaires isolés. Elle n'exécute pas les DAGs métier et ne déploie pas de
Space. Elle remplace l'ancien brouillon
`09_airflow.yml.md`, qui n'était pas un workflow exécutable.

### Migration d'Airflow de machine 1 vers machine 2

Il s'agit d'une **migration ponctuelle**, pas d'une synchronisation ni d'un
basculement automatique. Une seule installation doit exécuter les DAGs métier
à la fois.

```text
Machine 1                      Sauvegarde                 Machine 2
PostgreSQL 16          ->      export de la base   ->    PostgreSQL 16
Logs Airflow           ->      copie sécurisée      ->    logs Airflow
Code et configuration  ->      transfert séparé    ->    mêmes versions
```

La base de métadonnées conserve notamment les exécutions et états des tâches,
les XCom, les utilisateurs, les connexions et les variables Airflow. Les
logs locaux sont à copier séparément. Les données et catalogues déjà dans S3,
ainsi que les entraînements et modèles du serveur MLflow distant, ne sont pas
à recopier si la nouvelle installation utilise les mêmes services.

1. **Préparer et tester.** Prévoir une interruption, relever la version
   d'Airflow, l'image Docker, le commit et les configurations nécessaires.
   Préparer un bucket S3 privé dédié aux sauvegardes, avec blocage des accès
   publics, chiffrement, versionnement et droits limités. Avant la migration
   réelle, tester la sauvegarde et la restauration dans un environnement isolé,
   sans exécuter de DAG métier ni écrire sur les services de production.
2. **Arrêter proprement machine 1.** Mettre les DAGs en pause, laisser terminer
   les tâches en cours ou en attente et vérifier les exécutions non terminées.
   Arrêter les composants Airflow en laissant PostgreSQL disponible. Redis et
   sa file de tâches ne sont pas transférés : une tâche en cours ne reprend pas
   automatiquement sur machine 2. Ne pas supprimer le volume PostgreSQL.
3. **Sauvegarder et transférer.** Exporter la base PostgreSQL 16 avec
   `pg_dump`, sauvegarder les logs et vérifier l'intégrité des fichiers avant
   et après transfert vers le stockage sécurisé. Ces données peuvent être
   sensibles : ne pas les commiter dans Git. Conserver et transférer
   **séparément** la clé Fernet d'origine et les secrets nécessaires, par un
   canal sécurisé. La clé Fernet est indispensable pour déchiffrer les
   connexions et variables chiffrées ; ne pas la régénérer pour ce déplacement.
4. **Préparer machine 2.** Installer Docker, récupérer le même code et la
   même version d'Airflow, puis configurer PostgreSQL 16 et les accès requis.
   Reprendre la clé Fernet d'origine et adapter les chemins locaux, les
   certificats et les paramètres réseau si nécessaire. Les composants Airflow
   doivent partager la même clé secrète du webserver.
5. **Restaurer et vérifier.** Démarrer uniquement PostgreSQL avec une base
   cible vide ; restaurer l'export **avant l'initialisation habituelle
   d'Airflow**, puis copier les logs. Vérifier les versions, l'intégrité,
   l'historique, les logs, les connexions et les accès S3/MLflow. Garder les
   DAGs en pause pendant ces contrôles et empêcher toute écriture métier
   involontaire. La sauvegarde reste à conserver tant que la restauration
   n'est pas validée.
6. **Basculer.** Garder machine 1 arrêtée, puis reprendre les DAGs
   progressivement sur machine 2. Examiner les exécutions manquées avant
   relance : elles pourraient produire des doublons. Ne pas redémarrer
   simplement machine 1 en cas de retour arrière si machine 2 a déjà exécuté
   des tâches : les états et données produits depuis la bascule doivent
   d'abord être examinés et réconciliés.

Le script [local_state.py](local_state.py) est un **brouillon non validé pour
des données réelles**. Il prévoit un export PostgreSQL, une copie des logs et
un manifeste d'intégrité, puis une restauration dans une cible vide avec la
même version d'Airflow, PostgreSQL 16 et la même clé Fernet. Il ne transfère
ni le code, ni les secrets, ni la clé, ni les données S3 ou MLflow. Ne pas
l'utiliser pour la migration réelle avant un test isolé concluant.

### Configuration locale obligatoire

Le fichier [airflow.env.example](airflow.env.example) décrit les variables à
renseigner dans le `.env` local, ignoré par Git. Ne pas écraser un `.env`
existant. Les connexions PostgreSQL, la clé Fernet et la clé secrète du
webserver sont désormais obligatoires : Compose refuse une valeur absente
ou vide, plutôt que d'utiliser des identifiants par défaut.

Pour une base existante, conserver ses identifiants et sa clé Fernet.
Changer `POSTGRES_PASSWORD` dans le `.env` ne change pas le mot de passe déjà
stocké dans le volume PostgreSQL. Une rotation nécessite une opération SQL
coordonnée avec la mise à jour des deux URI.

Les URI de la base locale ont ces formes :

```text
AIRFLOW__DATABASE__SQL_ALCHEMY_CONN=postgresql+psycopg2://airflow:<mot-de-passe-encode>@postgres/airflow
AIRFLOW__CELERY__RESULT_BACKEND=db+postgresql://airflow:<mot-de-passe-encode>@postgres/airflow
```

Le mot de passe brut va dans `POSTGRES_PASSWORD` ; l'encoder comme composant
d'URL dans les deux URI. La clé `AIRFLOW__WEBSERVER__SECRET_KEY` doit être
identique pour tous les services Airflow. Pour une installation neuve
uniquement, générer les clés localement, sans les commiter :

```powershell
C:\Work\venv311_music\Scripts\python.exe -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
C:\Work\venv311_music\Scripts\python.exe -c "import secrets; print(secrets.token_hex(32))"
```

Compose utilise son `.env` pour l'interpolation. Si `ENV_FILE_PATH` désigne un
autre fichier, utiliser aussi `docker compose --env-file <chemin>` pour que les
variables requises soient disponibles pendant cette interpolation.

Les ports du webserver, de Flower et de l'inspection ngrok sont liés à
`127.0.0.1`. Ngrok appartient au profil `tunnel` : un simple `docker compose up`
ne le démarre plus. Ne pas activer ce profil avant configuration du contrôle
d'accès ngrok. Aucun compte administrateur Airflow par défaut n'est créé ;
créer un compte explicitement après l'initialisation, avec un mot de passe
saisi interactivement :

```powershell
docker compose run --rm airflow-cli users create --username <nom> --firstname <prenom> --lastname <nom> --role Admin --email <email>
```

### Construction et validation isolée

L'image reste sur Airflow 2.10.4 / Python 3.11. Les contraintes de dépendances
maintiennent la compatibilité avec les providers présents dans l'image de
base. Le build exécute `pip check` et échoue en cas d'incompatibilité ; APT
échoue si un index n'a pas pu être actualisé. Les sources Debian utilisent
HTTPS et aucune vérification TLS n'est désactivée.

Sur un réseau avec une autorité de certification supplémentaire approuvée,
fournir un bundle PEM via un secret BuildKit (pas via `COPY`) :

```powershell
docker build --secret "id=musicai_ca_bundle,src=$env:LOCALAPPDATA\MusicAI\ca-bundle.pem" -t musicai-airflow:2.10.4 infrastructure\airflow
```

Cette commande se lance depuis la racine du dépôt. Le bundle n'est pas
conservé dans l'image et ne configure pas les connexions HTTPS à l'exécution :
celles-ci nécessitent leur propre configuration de confiance si le réseau
l'impose. Hors de ce réseau, `docker build` fonctionne sans ce secret.
Compose utilise ce nom d'image par défaut (`AIRFLOW_IMAGE_NAME` permet de le
changer). Après construction et configuration locale, lancer depuis ce dossier
`docker compose up --no-build -d` pour utiliser l'image sans relancer un build
sans certificat.

Tests d'intégration, avec le VENV du projet et l'image construite :

```powershell
$env:MUSICAI_AIRFLOW_TEST_IMAGE = "musicai-airflow:2.10.4"
C:\Work\venv311_music\Scripts\python.exe -m pytest tests\test_airflow_runtime.py -q --rootdir=. --timeout=600
```

Ces tests créent un réseau interne, PostgreSQL 16, Redis et des processus
Airflow temporaires, sans port hôte, secret réel, appel AWS ni DAG métier
exécuté. Une tâche synthétique doit aboutir et retourner son XCom. Les
ressources créées sont supprimées en fin de test. L'absence de variable
`MUSICAI_AIRFLOW_TEST_IMAGE` ignore explicitement ces tests Docker.

### Catalogue utilisateur partagé avec MusicAI

Les chemins S3, dont `OUTPUT_KEY_FEATURES` et `OUTPUT_KEY_SPECTRO`, et les
57 noms de features sont définis une seule fois dans
[`apps/frontend/musicai_catalog.py`](../../apps/frontend/musicai_catalog.py).
Compose le monte en lecture seule sous `/opt/airflow/plugins/` pour les
deux DAGs. Le frontend embarque le même fichier dans son snapshot HF.
Docker peut créer un fichier vide `plugins/musicai_catalog.py` comme point
de montage local ; il est ignoré par Git, la source reste dans le frontend.

Le graphe ETL devient :

```text
start -> check_for_updates -> [concat_features, concat_spectro] -> publish_catalog
      -> process_production -> mark_execution_success -> end
```

Le DAG vérifie S3 toutes les cinq minutes, mais ignore les traitements si les
entrées validées sont inchangées depuis le dernier succès. Les nouveaux
marqueurs, les modifications des fichiers validés, l'activation de l'ETL de
production et les décisions de revue relancent le traitement. Un échec est
réessayé, même sans nouvelle musique. Les états sont enregistrés sous
`MUSIC_USER/etl/last_execution.json` ; le rôle S3 du worker doit pouvoir lire
et écrire cette clé, et lister les préfixes des entrées et des revues.
La première exécution après installation de ce mécanisme traite les entrées
existantes. Les objets envoyés sans marqueur de validation ne déclenchent pas
l'ETL. Pour forcer exceptionnellement un traitement, lancer le DAG manuellement
avec la configuration JSON `{"force": true}`.

`publish_catalog` valide et publie les morceaux identifiés par `track_id`
dans `MUSIC_USER/catalog/snapshots/<sha256>/{features,spectro}.csv`, puis écrit
`MUSIC_USER/catalog/latest.json` en dernier. Les deux CSV de concaténation
restent sous `MUSIC_USER/output/` pour préserver l'historique.
Les fichiers audio/images existants ne sont ni déplacés ni supprimés.
Les anciens enregistrements sans identifiant sont comptés dans les logs
et restent hors publication, sans être retirés des CSV historiques.

Le catalogue visible dans MusicAI n'est pas le catalogue d'entraînement :
il ne garantit pas la déduplication audio et ne remplace pas `MUSIC_PROD/`.
Le traitement de production reste désactivé tant que son activation n'est
pas explicitement validée.

**Application locale du nouveau montage** : mettre les deux DAGs en pause,
attendre la fin des tâches en cours, puis, depuis `infrastructure/airflow`,
recréer les seuls services Airflow avec l'image déjà construite :

```powershell
docker compose up --no-build -d --no-deps airflow-webserver airflow-scheduler airflow-dag-processor airflow-worker airflow-triggerer
docker compose exec -T airflow-scheduler airflow dags list-import-errors
```

Ne pas utiliser `down -v`, ne pas relancer l'initialisation et ne pas changer
les secrets. Cette évolution ne nécessite pas de rebuild Python. La recréation
n'est pas effectuée automatiquement par les modifications du dépôt.
Après vérification des imports, lancer un seul passage ETL puis remettre
en pause ; `publish_catalog` doit réussir avant l'actualisation dans MusicAI.
Le rôle S3 du worker doit autoriser lecture des entrées/assets et écriture
sous `MUSIC_USER/catalog/` ; celui du frontend doit pouvoir lire ce préfixe
et les segments audio. Un accès refusé remonte comme erreur, sans publication.

### Reprise des anciens segments utilisateur

Depuis la racine du dépôt, le script
[`recover_legacy_user_music.py`](../../scripts/recover_legacy_user_music.py)
inventorie les anciens `features_<uuid>.csv`, sans écrire par défaut :

```powershell
python -m scripts.recover_legacy_user_music --env-file apps\frontend\.env --bucket <bucket>
```

Il associe les noms historiques aux WAV et images CNN existants, conserve les
57 features et utilise `genre_user`, pas l'ancien `label=user`. Il exclut les
dossiers de tests et les nouveaux fichiers `features_track_<uuid>.csv`.
Un conflit de genre peut être résolu explicitement, par exemple :

```powershell
python -m scripts.recover_legacy_user_music --env-file apps\frontend\.env --bucket <bucket> --label-override "MUSIC_USER/music_files/003 - John Lennon - Imagine.wav=rock"
```

Une divergence de features reste bloquante même avec un genre imposé.
Les cas bloqués sont affichés ; le code de sortie est alors **2**, y compris
si les autres morceaux ont été récupérés. Le résumé indique séparément les
nombres récupérables, bloqués et appliqués. La simulation vérifie les CSV et
l'existence des assets ; le format réel des WAV est contrôlé à l'application.

Après vérification, mettre les deux DAGs en pause et attendre la fin des
tâches, puis reprendre la même commande avec `--apply`. Ajouter `--limit 1`
permet un essai pilote. Le script crée un UUID stable par ancienne clé audio,
copie les segments et images vers les chemins UUID et écrit les deux CSV
compatibles ETL. Il régénère uniquement l'image d'affichage manquante, sans
appel aux API de prédiction. Il accepte les WAV mono à 22050 Hz de 30 secondes,
avec un nombre d'échantillons égal au champ `length`.

Les anciennes données ne sont ni écrasées ni supprimées. Les ETag sources
sont vérifiés, les nouveaux objets sont créés conditionnellement sans
écrasement et le marqueur d'ingestion est écrit en dernier. Une relance
identique réutilise les objets ; un contenu différent est refusé. Le
marqueur conserve les clés/ETag sources, lignes CSV, correction de genre et
empreintes des sorties. Ne pas modifier les sources entre deux tentatives.

Ces données restent des **segments historiques** : aucun original complet
n'est inventé, donc le traitement de production les ignore. L'association
par nom ne prouve ni l'unicité acoustique ni la correspondance avec une
version audio antérieure éventuellement remplacée. Une validation pour
l'entraînement reste distincte.

Lancer ensuite un seul passage ETL pour les publier, puis conserver les DAGs
en pause. Le catalogue publié ne contient que les identifiants modernes ;
les CSV historiques de concaténation peuvent encore contenir leurs anciennes
lignes sans UUID ; le monitoring ne les utilise plus.
Sur un réseau d'entreprise, utiliser le bundle CA approuvé adapté à l'hôte ;
ne jamais désactiver la vérification TLS.

### Diagnostic des erreurs de concaténation

Dans Grid/Graph, ouvrir la première tâche `failed` (`concat_features` ou
`concat_spectro`), puis les Logs de la dernière tentative. Les tâches
`upstream_failed` ne donnent pas la cause initiale. Mettre le DAG en pause
pendant une correction ; la pause n'arrête pas une exécution déjà en cours.

Les dates S3 sont normalisées en UTC avant fusion. Les dates historiques
acceptent des formats ISO mixtes, avec ou sans fractions de seconde, pour
conserver le bon ordre des versions et le filtrage incrémental. Cela évite
notamment le crash `TypeError: unhashable type: 'tzlocal'` de Pandas 2.1.4.
Le test Docker `test_incremental_catalog_dates_with_runtime_pandas` vérifie
la fusion et son idempotence avec les dépendances réelles de l'image,
sans réseau ni identifiants de production.

### Prototype ETL des audios complets

La tâche `process_production` est désactivée par défaut. Ne pas l'activer en
production avant validation de l'image Airflow, des droits et de la qualité de
la détection sur les données réelles. Elle ne s'exécute que si
`MUSICAI_PRODUCTION_ETL_ENABLED=true` est présent dans l'environnement du
worker. Aucun accès S3 ni indexation GTZAN n'est effectué par les tests simulés.

Le prototype lit les marqueurs `MUSIC_USER/committed/` contenant un original
complet. Les anciens marqueurs sans original sont ignorés : l'ancien extrait
de 30 secondes ne permet pas de reconstituer le morceau complet. Il compare
chaque nouveau fichier aux audios de production et aux fichiers GTZAN sous
`music-database/gtzan-dataset-music-genre-classification/Data/genres_original/`
dans **le même bucket `AWS_BUCKET`**. Vérifier ce chemin et l'exhaustivité du
référentiel avant activation. La première indexation peut télécharger et
analyser tout GTZAN et prendre du temps ; ses empreintes sont mises en cache
sous `MUSIC_PROD/fingerprints/`.

La version illisible de `jazz/jazz.00054.wav` (ETag
`"320218e302b1807c70cb7f6d660409f4"`) est exclue des références GTZAN avec
un avertissement : un doublon de ce morceau peut ne pas être détecté. Une
version remplacée avec un autre ETag sera à nouveau analysée, mais les morceaux
déjà validés ne seront pas automatiquement réévalués.

Avec `fpcalc` 1.5.1, une fin de fichier peut produire une empreinte et un
code d'erreur 3. Dans ce cas précis, le traitement vérifie la durée de
l'empreinte et décode l'audio entier avec FFmpeg. Pour l'erreur MP3
`Header missing`, il autorise un décodage tolérant si FFmpeg termine et ne
signale aucune autre erreur. Des trames peuvent manquer : des doublons
peuvent ne pas être détectés. Un avertissement est émis et conservé avec
l'empreinte en cache pour être rappelé lors de sa réutilisation. Les autres
erreurs et les fichiers incomplets ou illisibles détectés restent bloquants.
Ces vérifications ne garantissent pas la détection de toute corruption.

Un passage estimé à partir de 14,5 secondes est signalé, afin de tenir compte
de la marge de mesure autour de 15 secondes. La méthode est expérimentale :
elle ne garantit pas la détection de tous les doublons ou réencodages et peut
créer des faux positifs. Les suspects restent en attente et ne sont pas
entraînables. Aucune suppression automatique d'audio n'est réalisée.

Les éléments validés sont recalculés sur le segment de 15 à 45 secondes après
retrait des silences. Les features et images sont stockées respectivement sous
`MUSIC_PROD/features/` et `MUSIC_PROD/images/`. Les catalogues CSV sont
versionnés ; `MUSIC_PROD/latest.json` pointe vers les deux catalogues d'un
même instantané, publié uniquement après leurs écritures. L'UUID de session
frontend et l'identifiant d'exécution Airflow sont conservés séparément.

Les états et correspondances sont disponibles sous `MUSIC_PROD/state/`. Avec
Python, boto3 et des identifiants AWS autorisés, depuis la racine du dépôt :

```powershell
python infrastructure\airflow\dags\musicai_review_duplicates.py --bucket <bucket> list
python infrastructure\airflow\dags\musicai_review_duplicates.py --bucket <bucket> decide --track-id <uuid> --decision duplicate --reviewer <nom> --reason "<justification>"
```

Choisir `distinct` uniquement après avoir vérifié que la correspondance est un
faux positif ; `duplicate` exclut le morceau des catalogues. La décision est
liée à l'identifiant de revue et appliquée au prochain ETL. Une décision
obsolète provoque une erreur. Limiter les droits de modification des décisions
aux réviseurs autorisés. Le rôle ETL doit pouvoir lister et lire les sources et
écrire les préfixes `MUSIC_PROD/` ; le réviseur doit lire les états et écrire
les décisions. Ne pas enregistrer d'identifiants dans le dépôt.

Limites avant mise en production : absence de validation de bout en bout sur
la stack Airflow et S3 réels, de verrouillage entre plusieurs écrivains, et de
réévaluation automatique des morceaux déjà validés si le référentiel GTZAN
change. Conserver un seul écrivain et un référentiel GTZAN immuable ; une
modification nécessite une révision du catalogue avant tout réentraînement.
Vérifier également les droits de stockage et la durée de conservation des
audios complets.

La construction Docker avec bundle CA et `pip check`, les imports des deux
DAGs, ainsi qu'une exécution scheduler/Celery sur PostgreSQL 16 ont été
validés en environnement temporaire. Cela ne valide pas les accès S3/MLflow
réels ni la qualité du traitement audio de production.

### Monitoring des données et des modèles

L'ETL conserve les morceaux utilisateur validés dans les catalogues S3.
Le DAG de monitoring lit le dernier snapshot publié, après validation du
manifeste, de l'intégrité et des identifiants. Il sélectionne les 100 dernières
versions par date ETL UTC, puis compare les distributions numériques à GTZAN
avec Evidently 0.7.21. En cas de date absente ou invalide, il échoue explicitement.
Sans snapshot publié, le monitoring ne se lance pas ; sans morceaux publiés,
les contrôles sont `skipped`.
Les reprises historiques publiées sont incluses et portent leur date de
reprise ETL, pas nécessairement leur date d'enregistrement d'origine.
Les anciennes lignes sans UUID sont exclues, sans suppression des CSV bruts.
Un UUID correspond à un enregistrement : cette sélection ne détecte pas les
doublons acoustiques entre identifiants différents.
Il compare aussi séparément les prédictions SVM et CNN au genre validé par
l'utilisateur. Les contrôles utilisent seulement les lignes exploitables
pour chacun d'eux ; moins de 25 lignes donne le statut `skipped`, pas un succès.

Les seuils provisoires sont une alerte si au moins 50 % des variables dérivent
ou si l'accord d'un modèle est inférieur à 80 %. Ces valeurs sont exploratoires,
notamment parce que le genre validé par l'utilisateur n'est pas une vérité
terrain indépendante et que l'interface peut proposer une prédiction par défaut.
Les statuts et métriques sont enregistrés dans l'expérience MLflow
`music_monitoring`, et le rapport de données est enregistré dans MLflow et S3.
Une alerte apparaît dans les logs Airflow et dans MLflow : aucune notification
externe ni aucun entraînement ou promotion automatique ne sont lancés.
Les deux DAGs sont encore planifiés indépendamment toutes les cinq minutes :
le monitoring peut donc lire le dernier catalogue ETL disponible. Il ignore
le calcul et ne crée pas de run MLflow si le snapshot est inchangé depuis
son dernier succès. Un échec est réessayé ; le suivi est enregistré sous
`MUSIC_USER/monitoring/last_execution.json`, accessible en lecture et écriture
par le worker. Le premier snapshot rencontré est évalué et une exécution
manuelle avec `{"force": true}` permet de le réévaluer.

L'automatisation prévue n'est pas encore implémentée : un workflow GitHub
consulterait les alertes, déclencherait le SVM sur GitHub Actions et le CNN sur
une EC2 temporaire, au maximum une fois par modèle toutes les 24 heures.
Une dérive des données concernerait les deux modèles ; une dérive de modèle
concernerait uniquement le modèle correspondant. Les données d'entraînement
devraient combiner GTZAN et les morceaux utilisateur validés ; la promotion
resterait manuelle. La région envisagée est `eu-west-3` avec GPU ; le type
d'instance, le budget et la durée maximale restent à définir et devront être
des paramètres obligatoires avant activation. L'ancien DAG EC2 dans
`backup_dags/` est une démonstration, pas un pipeline CNN prêt à être lancé.

### Rapport des morceaux de réentraînement

Le DAG `03_retraining_dataset_report_musicAI` (déclenchement manuel, lecture
seule sur S3) dénombre les morceaux de production liés au réentraînement :
- morceaux validés du catalogue `MUSIC_PROD/latest.json`, par genre ;
- contenu du dernier manifeste `MUSIC_PROD/partitions/latest.json` : lignes
  GTZAN et production, production par partition (train/validation/test) et par
  genre, et morceaux **nouveaux** dans ce réentraînement (`split_origin = new`) ;
- **candidats** pour le prochain réentraînement : morceaux du catalogue absents
  du dernier manifeste, par genre ;
- doublons suspects en attente de revue ou exclus.

Le rapport est affiché dans les logs de la tâche `count_retraining_tracks` et
conservé en XCom. Sans manifeste (aucun réentraînement), les candidats valent
tout le catalogue. En ligne de commande, avec des identifiants AWS autorisés :

```powershell
python infrastructure\airflow\dags\musicai_retraining_report.py --bucket <bucket>
```

Le manifeste est réécrit à chaque exécution des workflows de réentraînement,
même si l'entraînement échoue ensuite : « nouveaux » désigne donc le dernier
manifeste préparé, pas forcément un modèle publié.

### Accès distant

La stack Compose contient un service ngrok désactivé par défaut (profil
`tunnel`). Ne pas l'exposer en l'état : la configuration est prévue pour le
développement local et le tunnel nécessite une politique d'accès explicite.
Avant toute exposition, prévoir un accès ngrok réservé aux identités autorisées,
des identifiants Airflow robustes et la protection des ports locaux, puis
vérifier le fonctionnement et la configuration de la stack. Le tunnel entrant
n'est pas nécessaire pour que les DAGs accèdent à S3 ou MLflow.

## 🎯 Objectifs

1. Déployer Airflow en local avec Docker Compose
2. Comprendre l'anatomie d'un DAG et les dépendances entre tâches
3. Structurer un pipeline (parallélisme, TaskGroups, branching)
4. Construire un ETL complet avec XCom et un volume de données
5. Configurer des **Connexions** et **Variables** Airflow pour interagir avec des services externes (S3, PostgreSQL, MLflow)

## 🛠 Prérequis

- **Docker** et **Docker Compose** installés et lancés
- Au moins **4 Go de RAM** alloués à Docker (macOS : Docker Desktop → *Settings* → *Resources* → *Memory*)

Pour l'opérateur custom :
- Un compte **AWS** avec un **bucket S3**
- Une base **PostgreSQL** accessible (NeonDB, RDS, ou un conteneur Docker)

## 📁 Structure du repo

```
.
├── docker-compose.yaml   # Stack Airflow complète (CeleryExecutor + Postgres + Redis)
├── Dockerfile            # Image Airflow 2.10.4 (Python 3.11) + dépendances Python
├── requirements.txt      # pandas, providers Postgres/AWS, mlflow, scikit-learn...
├── dags/                 # DAGs et modules MusicAI
│   ├── 01b_etl_concat_csv2.py        # Catalogue utilisateur
│   ├── 02_monitoring_AF2.py          # Monitoring
│   └── musicai_*.py                 # Modules utilisés par les DAGs
├── plugins/
│   └── s3_to_postgres.py             # Opérateur custom : S3 → PostgreSQL
├── data/                 # Sortie des pipelines (volume monté sur /opt/airflow/data)
└── logs/                 # Logs Airflow (volume monté)
```

## ⚡️ Démarrage

### 1. (Linux uniquement) Configurer l'UID
# specificité à linux 
```bash
echo -e "AIRFLOW_UID=$(id -u)" > .env
```

Sur macOS/Windows, cette étape est inutile.

### 2. Initialiser la base de données Airflow
# creer les 4 repertoires : 
# mkdir avec 4 arguments ne marche pas sous powershell ...
```bash
New-Item -ItemType Directory -Path .dags,.logs,.plugin,.data
```
À faire **une seule fois**, au premier lancement (l'image se build automatiquement, comptez quelques minutes) :

```bash
docker compose up airflow-init
``` 

Attendez le message `airflow-init exited with code 0`.

### 3. Lancer Airflow
# a la racine du dossier de lancement d'airflow 
mkdir ./dags ./logs ./plugin ./data
```bash
docker compose up
```

(ajoutez `-d` pour lancer en arrière-plan)

### notes : s'il faut rebuild le docker-compose, 
par exemple pour des problemes de conteneur postgres deja existant, 
08:04:06.337 UTC [5731] FATAL:  password authentication failed for user "airflow"
postgres-1               
en preliminaire :
C'est un classique : Postgres n'initialise les identifiants qu'une seule fois, à la toute première création du volume. Si postgres-db-volume existe déjà d'un lancement précédent (même avant que tu changes de Dockerfile ou ajoutes init-mlflow-db.sql), les variables POSTGRES_USER/POSTGRES_PASSWORD du docker-compose.yaml sont silencieusement ignorées au démarrage suivant — Postgres utilise ce qui est déjà stocké dans le volume, pas ce que tu as écrit dans le fichier.

Vérifier que c'est bien ça :
```powershell
docker volume ls | Select-String "postgres"
docker compose down
docker volume inspect <nom_du_volume_postgres>
```


#### 1. Arrêter la stack actuelle
docker compose down -v
⚠️ -v supprime le volume Postgres (postgres-db-volume) — à utiliser seulement si tu veux repartir sur une base Airflow vierge, pas juste appliquer un changement de dépendances.

#### 2. Reconstruire l'image avec le Dockerfile modifié (sans cache pour être sûr)
docker compose build --no-cache

#### 3. Réinitialiser/mettre à jour la base de métadonnées Airflow
#    (nécessaire si de nouveaux providers ont été ajoutés au requirements.txt)
docker compose up airflow-init

#### 4. Relancer toute la stack
docker compose up -d


### 4. Accéder à l'interface

- Ouvrez [http://localhost:8080](http://localhost:8080)
- Utiliser le compte créé explicitement (aucun compte par défaut).

## 🧪 Utiliser les DAGs

Les DAGs sont **en pause à la création** (comportement volontaire, configuré dans le compose). Pour en exécuter un :

1. Activez-le avec le toggle à gauche de son nom
2. Déclenchez-le manuellement avec le bouton ▶️ (*Trigger DAG*)
3. Explorez les vues **Graph** et **Grid**, puis les **logs** de chaque tâche

---

## 🔌 Connexions Airflow

Les **Connexions** stockent les credentials des services externes (bases de données, cloud...) de manière centralisée et chiffrée. Vos DAGs y font référence par leur `Conn Id` — **jamais de mot de passe en dur dans le code !**

Elles se configurent dans l'UI : **Admin → Connections → +**

### Connexion AWS (S3)

| Champ | Valeur |
| --- | --- |
| Conn Id | `aws_default` |
| Conn Type | `Amazon Web Services` |
| AWS Access Key ID | votre access key |
| AWS Secret Access Key | votre secret key |
| Extra | `{"region_name": "eu-west-3"}` (adaptez la région) |

💡 Créez de préférence un utilisateur IAM dédié avec des droits limités à votre bucket — inutile (et risqué) d'utiliser vos clés root.

### Connexion PostgreSQL

| Champ | Valeur |
| --- | --- |
| Conn Id | `postgres_default` |
| Conn Type | `Postgres` |
| Host | hôte de votre base (ex : `ep-xxx.eu-central-1.aws.neon.tech`) |
| Database | nom de la base |
| Login | utilisateur |
| Password | mot de passe |
| Port | `5432` |
| Extra | `{"sslmode": "require"}` (obligatoire pour NeonDB et la plupart des bases managées) |

⚠️ Il s'agit de **votre** base de données métier (NeonDB, RDS...), pas de la base Postgres interne du docker-compose — celle-ci est réservée aux métadonnées d'Airflow, on n'y écrit jamais ses propres données.

## 🔑 Variables Airflow

Les **Variables** stockent la configuration de vos DAGs (noms de buckets, URLs, clés d'API...). Elles se configurent dans **Admin → Variables → +**

Variables utilisées dans ce repo :

| Clé | Valeur | Utilisée par |
| --- | --- | --- |
| `S3BucketName` | nom de votre bucket S3 | opérateur `S3ToPostgresOperator` (templating) |

Dans le code, on y accède de deux façons :

```python
# En Python, dans une fonction de tâche
from airflow.models import Variable
bucket = Variable.get("S3BucketName")

# En templating Jinja, dans les paramètres d'un opérateur
bucket = "{{ var.value.S3BucketName }}"
```

💡 Une Variable dont le nom contient `SECRET`, `PASSWORD`, `API_KEY`... est automatiquement masquée dans l'UI et les logs.

# variables env et connexions chargees avec un fichier : 
Pour ajouter automatiquement les variables d'environnement dans votre déploiement airflow, vous pouvez utiliser la solution suivante (qui rentre dans le tout début de votre docker-compose.yaml).
A noter qu'il faudra un .env au même endroit que votre docker-compose.yaml dans votre arborescence.

x-airflow-common:
  &airflow-common
  # In order to add custom dependencies or upgrade provider distributions you can use your extended image.
  # Comment the image line, place your Dockerfile in the directory where you placed the docker-compose.yaml
  # and uncomment the "build" line below, Then run `docker-compose build` to build the images.
  # image: ${AIRFLOW_IMAGE_NAME:-apache/airflow:3.1.3}
  build: .
  env_file:
    - ${ENV_FILE_PATH:-.env}
  
  connexions : 
  dans le .env, les variables s'appellent forcement _CONN_
    Airflow lit les connexions depuis les variables d'environnement au format :
    AIRFLOW_CONN_{CONN_ID_EN_MAJUSCULES}=<URI>
    exemple : 
    # Connexion PostgreSQL
    AIRFLOW_CONN_MY_POSTGRES=postgresql://airflow_user:airflow_pass@localhost:5432/airflow_db

    # Connexion S3 / AWS
    AIRFLOW_CONN_AWS_DEFAULT=aws://AKIAxxxxxx:secretkeyxxxx@?region_name=eu-west-3

    # Connexion HTTP (API)
    AIRFLOW_CONN_MY_API=http://user:pass@api.example.com:443?endpoint=/v1


## 🧩 Plugin : opérateur custom `S3ToPostgresOperator`

Le dossier `plugins/` est monté dans les conteneurs et ajouté au `PYTHONPATH` : tout module qui s'y trouve est importable directement depuis vos DAGs.

`s3_to_postgres.py` montre comment créer son propre opérateur en héritant de `BaseOperator` :

- le constructeur reçoit les paramètres (`bucket`, `key`, `table`, connexions),
- `template_fields` rend ces paramètres compatibles avec le templating Jinja,
- `execute()` contient la logique : téléchargement S3 → lecture pandas → écriture Postgres via `to_sql`.

Utilisation dans un DAG :

```python
from s3_to_postgres import S3ToPostgresOperator

transfer = S3ToPostgresOperator(
    task_id="transfer_to_postgres",
    table="ma_table",
    bucket="{{ var.value.S3BucketName }}",
    key="mon_fichier.csv",
    postgres_conn_id="postgres_default",
    aws_conn_id="aws_default",
)
```

Prérequis : les connexions `aws_default` et `postgres_default` (section Connexions ☝️) et la variable `S3BucketName`.

## 🔧 Commandes utiles

```bash
# Arrêter les conteneurs
docker compose down

# Tout arrêter ET supprimer la base (reset complet)
docker compose down --volumes --remove-orphans

# Rebuilder l'image après modification du requirements.txt
docker compose build

# Lister les erreurs d'import de DAGs
docker compose exec airflow-scheduler airflow dags list-import-errors
```

## 🩺 Dépannage

| Symptôme | Cause probable | Solution |
| --- | --- | --- |
| Le webserver redémarre en boucle | RAM Docker insuffisante | Allouer ≥ 4 Go à Docker |
| `Permission denied` sur `logs/` ou `data/` (Linux) | UID non configuré | Créer le fichier `.env` (étape 1) |
| Un DAG n'apparaît pas dans l'UI | Erreur d'import Python | Bandeau rouge en haut de l'UI, ou `airflow dags list-import-errors` |
| `ModuleNotFoundError` dans une tâche | Dépendance absente de l'image | L'ajouter au `requirements.txt` puis `docker compose build` |
| Erreur SSL sur Postgres | `sslmode` manquant | Ajouter `{"sslmode": "require"}` dans l'Extra de la connexion |
| `NoCredentialsError` sur S3 | Connexion `aws_default` absente ou mal nommée | Vérifier le `Conn Id` exact dans Admin → Connections |
| Modifications d'un DAG invisibles | Cache du scheduler | Attendre ~30 s, ou rafraîchir la page |

## 📚 Pour aller plus loin

- [Documentation officielle Airflow](https://airflow.apache.org/docs/apache-airflow/stable/)
- [Gestion des Connexions](https://airflow.apache.org/docs/apache-airflow/stable/authoring-and-scheduling/connections.html) et [des Variables](https://airflow.apache.org/docs/apache-airflow/stable/core-concepts/variables.html)
- [Créer un opérateur custom](https://airflow.apache.org/docs/apache-airflow/stable/howto/custom-operator.html)
- [Liste des opérateurs et providers](https://airflow.apache.org/docs/apache-airflow-providers/operators-and-hooks-ref/index.html)
- [Bonnes pratiques d'écriture de DAGs](https://airflow.apache.org/docs/apache-airflow/stable/best-practices.html)


## fernet key :
!! il faut ajouter le airflow.cfg dans .gitignore !! 

la fernet key a ete exposée 

Generating Fernet key

If you need to generate a new fernet key you can use the following code snippet.

    from cryptography.fernet import Fernet

    fernet_key = Fernet.generate_key()
    print(fernet_key.decode())  # your fernet_key, keep it in secured place!
