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
la configuration Compose et les tests d'ingestion et de monitoring avec S3 simulé. Elle ne
démarre pas la stack et ne déploie pas de Space. Elle remplace l'ancien brouillon
`09_airflow.yml.md`, qui n'était pas un workflow exécutable.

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

La construction Docker a réussi localement, mais APT a signalé des erreurs de
certificat pour certains dépôts externes et pip des conflits entre dépendances
installées. Ces avertissements restent à résoudre avant mise
en production ; la validation d'une connexion PostgreSQL ne les couvre pas.

### Monitoring des données et des modèles

L'ETL conserve les morceaux utilisateur validés dans les catalogues S3.
Le DAG de monitoring lit les 100 dernières lignes du catalogue de features
et compare les distributions numériques à GTZAN avec Evidently 0.7.21.
Il compare aussi séparément les prédictions SVM et CNN au genre validé par
l'utilisateur. Les contrôles utilisent seulement les lignes exploitables
pour chacun d'eux ; moins de 50 lignes donne le statut `skipped`, pas un succès.

Les seuils provisoires sont une alerte si au moins 50 % des variables dérivent
ou si l'accord d'un modèle est inférieur à 80 %. Ces valeurs sont exploratoires,
notamment parce que le genre validé par l'utilisateur n'est pas une vérité
terrain indépendante et que l'interface peut proposer une prédiction par défaut.
Les statuts et métriques sont enregistrés dans l'expérience MLflow
`music_monitoring`, et le rapport de données est enregistré dans MLflow et S3.
Une alerte apparaît dans les logs Airflow et dans MLflow : aucune notification
externe ni aucun entraînement ou promotion automatique ne sont lancés.
Les deux DAGs sont encore planifiés indépendamment toutes les cinq minutes :
le monitoring peut donc lire le dernier catalogue ETL disponible.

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

### Accès distant

La stack Compose contient déjà un service ngrok actif par défaut. Ne pas
l'exposer en l'état : la configuration est prévue pour le développement local,
publie le port d'inspection ngrok 4040 et comporte des identifiants par défaut.
Avant toute exposition, prévoir un accès ngrok réservé aux identités autorisées,
des identifiants Airflow robustes et la protection des ports locaux, puis
vérifier le fonctionnement et la configuration de la stack. Le tunnel entrant
n'est pas nécessaire pour que les DAGs accèdent à S3 ou MLflow.

Repo de démonstration pour la journée **Intro Airflow + ETL** : installer Airflow proprement avec Docker Compose, comprendre les concepts clés (DAG, tâches, opérateurs, XCom), puis construire de vrais pipelines ETL — du plus simple (fichiers locaux) au plus réaliste (S3, PostgreSQL, MLflow).

## 🎯 Objectifs

1. Déployer Airflow en local avec Docker Compose
2. Comprendre l'anatomie d'un DAG et les dépendances entre tâches
3. Structurer un pipeline (parallélisme, TaskGroups, branching)
4. Construire un ETL complet avec XCom et un volume de données
5. Configurer des **Connexions** et **Variables** Airflow pour interagir avec des services externes (S3, PostgreSQL, MLflow)

## 🛠 Prérequis

- **Docker** et **Docker Compose** installés et lancés
- Au moins **4 Go de RAM** alloués à Docker (macOS : Docker Desktop → *Settings* → *Resources* → *Memory*)

Pour les DAGs `01` à `05` : aucun compte cloud nécessaire ✅

Pour le DAG `06` et l'opérateur custom :
- Un compte **AWS** avec un **bucket S3**
- Une base **PostgreSQL** accessible (NeonDB, RDS, ou un conteneur Docker)
- Un serveur **MLflow** avec un modèle enregistré (DAG `06` uniquement)

## 📁 Structure du repo

```
.
├── docker-compose.yaml   # Stack Airflow complète (CeleryExecutor + Postgres + Redis)
├── Dockerfile            # Image Airflow 2.10.4 (Python 3.11) + dépendances Python
├── requirements.txt      # pandas, providers Postgres/AWS, mlflow, scikit-learn...
├── dags/                 # Les DAGs, dans l'ordre pédagogique 👇
│   ├── 01_parallel_tasks.py          # Dépendances & parallélisme
│   ├── 02_taskgroups.py              # Organiser son graphe avec TaskGroup
│   ├── 03_conditional_branching.py   # BranchPythonOperator & trigger rules
│   ├── 04_etl_structure.py           # Squelette d'un ETL (design first!)
│   ├── 05_covid_etl.py               # ETL réel : data.gouv.fr → pandas → CSV
│   └── 06_mlflow_predict.py          # Prédiction batch depuis un registry MLflow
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
- Identifiants par défaut : `airflow` / `airflow`

## 🧪 Utiliser les DAGs

Les DAGs sont **en pause à la création** (comportement volontaire, configuré dans le compose). Pour en exécuter un :

1. Activez-le avec le toggle à gauche de son nom
2. Déclenchez-le manuellement avec le bouton ▶️ (*Trigger DAG*)
3. Explorez les vues **Graph** et **Grid**, puis les **logs** de chaque tâche

Suivez l'ordre `01 → 06` : chaque DAG introduit un concept qui sert au suivant.

Pour le DAG `05_covid_etl`, les fichiers produits apparaissent dans le dossier `./data` de votre machine. Le DAG `06_mlflow_predict` nécessite la configuration des sections suivantes 👇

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
| `MLFLOW_TRACKING_URI` | URL de votre serveur MLflow (ex : `https://xxx.hf.space`) | DAG `06_mlflow_predict` |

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

## 🤖 DAG MLflow (`06_mlflow_predict`)

Ce DAG illustre un cas MLOps classique : **une prédiction batch orchestrée par Airflow**.

1. Il lit l'URL du serveur MLflow dans la variable `MLFLOW_TRACKING_URI`
2. Il récupère les credentials AWS depuis la connexion `aws_default` (nécessaires pour lire les artefacts du modèle sur S3)
3. Il charge le modèle depuis le **Model Registry** via son alias : `models:/ibm_attrition_detector@production`
4. Il télécharge un jeu de données et prédit sur un échantillon

Pour l'adapter à votre propre modèle, changez simplement `MODEL_URI` (format : `models:/<nom_du_modele>@<alias>`).

À noter dans le code : les imports lourds (`mlflow`, `pandas`, `boto3`) sont faits **dans la fonction** et non en haut du fichier — le scheduler parse tous les DAGs en continu, des imports lourds au niveau module ralentissent tout Airflow.

---

## 🔧 Commandes utiles

```bash
# Arrêter les conteneurs
docker compose down

# Tout arrêter ET supprimer la base (reset complet)
docker compose down --volumes --remove-orphans

# Rebuilder l'image après modification du requirements.txt
docker compose build

# Tester un DAG en CLI sans passer par l'UI
docker compose exec airflow-scheduler airflow dags test 05_covid_etl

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
