"""DAG diamonds_pipeline : des données brutes jusqu'au modèle champion dans MLflow.

check_env -> check_mlflow -> champion_before -> check_raw_data -> prepare_data
          -> check_features -> [train_* en parallèle] -> register_best
          -> check_champion -> notify_new_champion
"""
import os
import subprocess
import sys
from datetime import datetime, timedelta

import pandas as pd
import yaml
from airflow import DAG
from airflow.operators.python import PythonOperator

PROJECT_DIR = "/opt/airflow"
PARAMS_PATH = f"{PROJECT_DIR}/params.yaml"
RAW_PATH = f"{PROJECT_DIR}/data/raw/diamonds.csv"
MODEL_NAME = "diamonds-price-model"

RAW_COLUMNS = {"carat", "cut", "color", "clarity", "depth", "table", "price", "x", "y", "z"}
FEATURE_COLUMNS = {"carat", "cut", "color", "clarity", "volume", "price"}


def load_params() -> dict:
    with open(PARAMS_PATH) as f:
        return yaml.safe_load(f)


def features_path() -> str:
    return os.path.join(PROJECT_DIR, load_params()["train"]["train_path"])


def run_module(module: str):
    """Lance `python -m <module>` depuis la racine du projet."""
    subprocess.run([sys.executable, "-m", module], cwd=PROJECT_DIR, check=True)


def check_columns(path: str, expected: set) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} introuvable")
    df = pd.read_csv(path)
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"{path} : colonnes manquantes {sorted(missing)}")
    if df.empty:
        raise ValueError(f"{path} est vide")
    print(f"OK - {path} : {len(df)} lignes")
    return df


def check_env():
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not uri or "mlflow:5000" not in uri:
        raise RuntimeError(f"MLFLOW_TRACKING_URI incorrecte : {uri}")
    print("OK -", uri)


def check_mlflow():
    from mlflow.tracking import MlflowClient

    exps = MlflowClient(os.environ["MLFLOW_TRACKING_URI"]).search_experiments()
    print("OK - expériences :", [e.name for e in exps])


def check_raw_data():
    check_columns(RAW_PATH, RAW_COLUMNS)


def prepare_data():
    """data/raw/diamonds.csv -> chargement, nettoyage, features (src.prepare)."""
    run_module("src.prepare")


def check_features():
    df = check_columns(features_path(), FEATURE_COLUMNS)
    nulls = int(df[sorted(FEATURE_COLUMNS)].isna().sum().sum())
    if nulls:
        raise ValueError(f"{nulls} valeurs manquantes")
    if (df["volume"] <= 0).any() or (df["price"] <= 0).any():
        raise ValueError("volume ou price <= 0")


def load_runs() -> dict:
    """Section `experiments` de params.yaml -> {nom: overrides}."""
    runs = load_params().get("experiments") or []
    if not runs:
        return {"default": {}}
    return {r["name"]: {k: v for k, v in r.items() if k != "name"} for r in runs}


def train_config(overrides: dict):
    os.chdir(PROJECT_DIR)
    from src.train import main

    main(overrides=overrides)


def register_best(**context):
    """Enregistre le meilleur run, seulement si au moins un entraînement a réussi."""
    dag_run = context["dag_run"]
    states = [
        dag_run.get_task_instance(task_id).state
        for task_id in context["task"].upstream_task_ids
    ]
    if "success" not in states:
        raise RuntimeError("Aucun entraînement réussi : rien à enregistrer")
    run_module("src.register_best")


def check_champion():
    from mlflow.tracking import MlflowClient

    client = MlflowClient(os.environ["MLFLOW_TRACKING_URI"])
    version = client.get_model_version_by_alias(MODEL_NAME, "champion")
    print(f"OK - champion : {MODEL_NAME} v{version.version} (run {version.run_id})")


# ---------------------------------------------------------------------------
# Notification : nouveau champion
# ---------------------------------------------------------------------------
def get_champion():
    """Infos du champion actuel, ou None s'il n'existe pas encore."""
    from mlflow.tracking import MlflowClient

    client = MlflowClient(os.environ["MLFLOW_TRACKING_URI"])
    try:
        mv = client.get_model_version_by_alias(MODEL_NAME, "champion")
    except Exception:
        return None
    mae = client.get_run(mv.run_id).data.metrics.get("mae")
    return {"version": mv.version, "run_id": mv.run_id, "mae": mae}


def champion_before():
    """Photographie du champion AVANT l'entraînement (stockée dans XCom)."""
    info = get_champion()
    print("Champion avant :", info)
    return info


def send_alert(subject: str, text: str):
    """Slack si SLACK_WEBHOOK_URL est défini, sinon email (SMTP Airflow)."""
    webhook = os.environ.get("SLACK_WEBHOOK_URL")
    if webhook:
        import requests

        r = requests.post(webhook, json={"text": f"*{subject}*\n{text}"}, timeout=10)
        r.raise_for_status()
        print("Alerte envoyée sur Slack")
        return

    from airflow.utils.email import send_email

    to = [a.strip() for a in os.environ["ALERT_EMAIL_TO"].split(",")]
    html = "<p>" + text.replace("\n", "<br>") + "</p>"
    send_email(to=to, subject=subject, html_content=html)
    print("Alerte envoyée par email à", to)


def fmt_mae(mae) -> str:
    return f"{mae:.1f} $" if mae is not None else "n/a"


def notify_if_new_champion(ti):
    before = ti.xcom_pull(task_ids="champion_before")
    after = get_champion()
    if after is None:
        raise RuntimeError("Aucun champion après le pipeline")

    if before and before["version"] == after["version"]:
        print(f"Champion inchangé (v{after['version']}), pas d'alerte")
        return

    old = f"v{before['version']} (MAE {fmt_mae(before['mae'])})" if before else "aucun"
    send_alert(
        subject=f"[diamonds] Nouveau champion : v{after['version']}",
        text=(
            "Un nouveau modèle champion a été enregistré.\n"
            f"Ancien : {old}\n"
            f"Nouveau : v{after['version']} (MAE {fmt_mae(after['mae'])})\n"
            f"Run : {after['run_id']}\n"
            "Pour le déployer : docker compose restart api"
        ),
    )


with DAG(
    dag_id="diamonds_pipeline",
    description="Données brutes -> préparation -> entraînement -> MLflow Registry",
    default_args={"owner": "mlops", "retries": 1, "retry_delay": timedelta(minutes=1)},
    start_date=datetime(2026, 11, 1),
    schedule=None,
    catchup=False,
    max_active_runs=1,       # évite deux écritures simultanées du CSV
    tags=["diamonds", "mlops"],
) as dag:

    t_env = PythonOperator(task_id="check_env", python_callable=check_env)
    t_mlflow = PythonOperator(task_id="check_mlflow", python_callable=check_mlflow)
    t_before = PythonOperator(task_id="champion_before", python_callable=champion_before)
    t_raw = PythonOperator(task_id="check_raw_data", python_callable=check_raw_data)
    t_prepare = PythonOperator(task_id="prepare_data", python_callable=prepare_data)
    t_features = PythonOperator(task_id="check_features", python_callable=check_features)

    train_tasks = [
        PythonOperator(
            task_id=f"train_{name}",
            python_callable=train_config,
            op_kwargs={"overrides": overrides},
        )
        for name, overrides in load_runs().items()
    ]

    t_register = PythonOperator(
        task_id="register_best",
        python_callable=register_best,
        trigger_rule="all_done",
    )
    t_champion = PythonOperator(task_id="check_champion", python_callable=check_champion)
    t_notify = PythonOperator(task_id="notify_new_champion", python_callable=notify_if_new_champion)

    t_env >> t_mlflow >> t_before >> t_raw >> t_prepare >> t_features >> train_tasks
    train_tasks >> t_register >> t_champion >> t_notify