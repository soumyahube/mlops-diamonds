# Pipeline MLOps : prédiction du prix des diamants

Pipeline automatisé et reproductible qui prépare les données, entraîne et compare des modèles de régression, enregistre le meilleur, le sert par une API et surveille ses prédictions.

**Binôme :** Soumya (données) et Ilma (modélisation)

**Outils :** Python, scikit-learn, DVC + DagsHub, MLflow, Airflow, Docker Compose, Evidently

## Résultats

Split 80/20 (`random_state=42`) sur les 48 528 lignes de développement.

| Modèle | log(price) | RMSE ($) | MAE ($) | R² | MAPE (%) |
|---|---|---|---|---|---|
| Régression linéaire | non | 1 236 | 859 | 0,906 | 48,1 |
| Random Forest | non | 562 | 297 | 0,981 | 8,57 |
| Random Forest | oui | 582 | 307 | 0,979 | 8,38 |
| **Gradient Boosting** | **oui** | **561,6** | **286** | **0,9806** | **7,94** |

Le Gradient Boosting sur `log(price)` est retenu : `models:/diamonds-price-model@champion`.

## Architecture

```mermaid
flowchart LR
    DVC[(DVC + DagsHub)] -->|dvc pull| Data[Données]
    Data --> Train[DAG diamonds_pipeline]
    Train --> Registry[MLflow Registry]
    Registry -->|champion| API[API]
    API --> Log[(Journal SQLite)]
    Log --> Monitor[DAG diamonds_monitoring]
    Monitor -->|alerte| Train
    Monitor --> Tracking[MLflow Tracking]
```

## Données

- Dataset *Diamonds* : 53 940 lignes brutes (`data/raw/diamonds.csv`)
- Nettoyage : suppression des lignes avec `x`, `y` ou `z` = 0 et des dimensions supérieures à 20 mm
- Variables : `carat`, `cut`, `color`, `clarity`, `volume` (= x × y × z)
- Cible : `price`

| Fichier | Lignes | Usage |
|---|---|---|
| `data/processed/diamonds_features.csv` | 48 528 (90 %) | Développement |
| `data/new/diamonds_holdout.csv` | 5 392 (10 %) | Réservé à la phase finale |

> **Attention :** `python -m src.prepare`, la tâche `prepare_data` et `dvc repro --force` régénèrent `diamonds_features.csv` à partir de `diamonds.csv`. Si ce dernier est complet, la réserve de 10 % est réintégrée. Vérifier que le fichier de développement ne dépasse pas 48 528 lignes.

## Structure du dépôt

```
├── app/main.py              # API : /predict, /feedback, /health
├── dags/
│   ├── diamonds_dag.py      # entraînement
│   └── monitoring_dag.py    # surveillance et réentraînement
├── src/
│   ├── load_data.py         # lecture et vérification des colonnes
│   ├── clean.py             # nettoyage
│   ├── features.py          # création de volume
│   ├── prepare.py           # préparation complète
│   ├── split_holdout.py     # réserve de 10 % (déjà exécuté)
│   ├── train.py             # entraînement et run MLflow
│   ├── evaluate.py          # métriques et graphiques
│   ├── save_model.py        # sauvegarde du modèle et des métriques
│   ├── register_best.py     # promotion du champion
│   ├── prediction_log.py    # journal des prédictions
│   └── monitoring.py        # qualité, dérive, performance
├── data/                    # données (DVC)
├── params.yaml              # paramètres et expériences
├── dvc.yaml
├── docker-compose.yaml      # API, Airflow, Postgres, MLflow
├── Dockerfile
├── Dockerfile.mlflow
├── requirements.txt
└── requirements-docker.txt
```

## Installation

**Prérequis :** Git, Python 3.12, Docker Desktop (WSL2 sous Windows), un compte DagsHub avec accès au dépôt.

```bash
git clone https://github.com/soumyahube/mlops-diamonds.git
cd mlops-diamonds

python -m venv .venv
.venv\Scripts\activate          # Linux/Mac : source .venv/bin/activate
pip install uv
uv pip install -r requirements.txt
```

Créer un fichier `.env` à la racine :

```
MLFLOW_TRACKING_URI=http://localhost:5000
MLFLOW_TRACKING_USERNAME=<user-dagshub>
MLFLOW_TRACKING_PASSWORD=<token-dagshub>
```

Configurer DVC et récupérer les données :

```bash
dvc remote modify origin --local auth basic
dvc remote modify origin --local user "<user-dagshub>"
dvc remote modify origin --local password "<token-dagshub>"
dvc pull -j 1
```

> Ne jamais commiter `.env` ni `.dvc/config.local` : ils contiennent des identifiants.

## Lancement

```bash
docker compose build
docker compose up airflow-init     # une seule fois
docker compose up -d
docker compose ps
```

| Service | Adresse |
|---|---|
| Airflow | http://localhost:8080 (`admin` / `admin`, usage local) |
| MLflow | http://localhost:5000 |
| API | http://localhost:8000 |

MLflow est local à chaque machine : les runs ne sont pas partagés entre les membres du binôme.

## Entraînement

Activer puis déclencher le DAG `diamonds_pipeline` dans Airflow.

```
check_env → check_mlflow → check_raw_data → prepare_data → check_features
          → train_* → register_best → check_champion
```

- Chaque entrée de la section `experiments` de `params.yaml` donne une tâche et un run.
- Le meilleur run est choisi sur la MAE. Le champion n'est remplacé que s'il est battu.
- Les runs sont dans l'expérience MLflow `diamonds-price`.

## API

| Route | Rôle |
|---|---|
| `/health` | État du service |
| `/predict` | Renvoie un prix et un `id`, puis journalise la prédiction |
| `/feedback` | Reçoit le vrai prix associé à un `id` |

Exemple en PowerShell :

```powershell
$body = @{carat=0.7; cut="Ideal"; color="G"; clarity="VS1"; volume=115.0} | ConvertTo-Json
$r = Invoke-RestMethod http://localhost:8000/predict -Method Post -Body $body -ContentType "application/json"
$r
```

Redémarrer l'API après un changement de champion.

## Monitoring

Le DAG `diamonds_monitoring` s'exécute chaque jour, analyse les 2000 dernières prédictions du journal `data/monitoring/predictions.db` et envoie les résultats à MLflow.

```
monitor → should_retrain → trigger_pipeline
```

Il faut au moins 200 prédictions, et 50 vrais prix pour la performance et le target drift.

| Contrôle | Règle |
|---|---|
| Qualité | Colonnes, valeurs vides ou ≤ 0, catégories inconnues (la tâche échoue) |
| Data drift (Evidently) | Alerte si au moins 2 des 5 variables dérivent |
| Performance | Alerte si MAE > 329 $ |
| Target drift | Alerte si le score atteint 0,1 |
| Concept drift | Observé seulement indirectement, par la MAE |

### Simuler du trafic

Envoie 300 prédictions avec leur vrai prix. `$k = 1.0` : trafic normal ; `$k = 1.2` : dérive simulée.

```powershell
$k = 1.0
Import-Csv data\processed\diamonds_features.csv | Get-Random -Count 300 | ForEach-Object {
    $body = @{carat=[double]$_.carat * $k; cut=$_.cut; color=$_.color; clarity=$_.clarity; volume=[double]$_.volume * $k} | ConvertTo-Json
    $r = Invoke-RestMethod http://localhost:8000/predict -Method Post -Body $body -ContentType "application/json"
    $fb = @{id=$r.id; price=[double]$_.price} | ConvertTo-Json
    Invoke-RestMethod http://localhost:8000/feedback -Method Post -Body $fb -ContentType "application/json" | Out-Null
}
```

Déclencher ensuite `diamonds_monitoring` dans Airflow. Pour repartir d'un journal vide avant un autre test (efface toutes les prédictions) :

```powershell
Remove-Item data\monitoring\predictions.db
```

### Résultat du test sans dérive (4 décembre 2026)

302 prédictions, 0 variable en dérive, MAE 221,23 $, RMSE 460,78 $, MAPE 6,37 %, R² 0,983 : aucune alerte. Le trafic simulé contenant des lignes d'entraînement, ces valeurs sont optimistes.

## Choix techniques

- **Encodage ordinal** de `cut`, `color`, `clarity`, qui ont un ordre naturel.
- **`log(price)`** : le prix est très asymétrique ; le log aide surtout les petits prix.
- **Régression linéaire** comme point de comparaison.
- **Réserve de 10 %** pour tester en fin de projet sur des données jamais vues.

## Limites et travail restant

- [ ] Tester le cas avec dérive via l'API (`$k = 1.2`) et vérifier le déclenchement du pipeline
- [ ] Comprendre pourquoi la première exécution a déclenché `trigger_pipeline`
- [ ] Confirmer dans `metrics.json` que 286 $ est la MAE de test du champion
- [ ] Ajouter `data/monitoring/` au `.gitignore`
- [ ] Réaliser la phase finale avec la réserve
- La latence n'est pas journalisée.
- Le réentraînement n'ajoute pas les nouvelles données : il ne corrige pas à lui seul une dérive, et l'alerte quotidienne peut se répéter.
