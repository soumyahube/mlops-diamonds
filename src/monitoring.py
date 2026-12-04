"""Monitoring par lots : journal -> qualité -> dérive -> performance -> MLflow.

Lancer depuis la racine du projet :
    python -m src.monitoring run
Test avec un faux trafic, dans une base séparée :
    MONITORING_DB=data/monitoring/test.db python -m src.monitoring simulate --drift
    MONITORING_DB=data/monitoring/test.db python -m src.monitoring run
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src import prediction_log

FEATURES_PATH = "data/processed/diamonds_features.csv"
OUT_DIR = "data/monitoring/reports"
MODEL_URI = "models:/diamonds-price-model@champion"
FEATURES = ["carat", "cut", "color", "clarity", "volume"]
CATEGORIES = {
    "cut": ["Fair", "Good", "Very Good", "Premium", "Ideal"],
    "color": list("JIHGFED"),
    "clarity": ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"],
}
DEV_ROWS = 48528                                 # au-delà : la réserve est incluse
WINDOW = 2000                                    # dernières prédictions analysées
MIN_ROWS = 200                                   # en dessous : pas d'analyse
MIN_LABELED = 50                                 # vrais prix requis pour juger la MAE
MIN_DRIFTED = 2                                  # variables en dérive
MAX_MAE = 329.0                                  # 286 $ + 15 %


def split_dev():
    df = pd.read_csv(FEATURES_PATH)
    if len(df) > DEV_ROWS:
        raise ValueError(f"{len(df)} lignes : la réserve de 10 % semble incluse")
    return train_test_split(df, test_size=0.2, random_state=42)


def load_model():
    import mlflow

    client = mlflow.MlflowClient()
    name = MODEL_URI.split("/")[1].split("@")[0]
    version = client.get_model_version_by_alias(name, "champion").version
    return mlflow.sklearn.load_model(MODEL_URI), version


def simulate(drift: bool, n: int = 2000):
    """Faux trafic tiré du jeu de test (jamais du holdout)."""
    if os.path.basename(prediction_log.DB_PATH) == "predictions.db":
        raise SystemExit("Refus d'écrire dans le vrai journal : définir MONITORING_DB")
    if os.path.exists(prediction_log.DB_PATH):
        os.remove(prediction_log.DB_PATH)
    _, test = split_dev()
    batch = test.sample(min(n, len(test)), random_state=1).copy()
    if drift:
        batch["carat"] *= 1.2
        batch["volume"] *= 1.2
    model, version = load_model()
    predicted = model.predict(batch[FEATURES])
    for row, pred in zip(batch.to_dict("records"), predicted):
        row_id = prediction_log.log_prediction(row, float(pred), version)
        prediction_log.set_true_price(row_id, float(row["price"]))
    print(f"{len(batch)} lignes écrites dans {prediction_log.DB_PATH} (dérive : {drift})")


def read_log() -> pd.DataFrame:
    return prediction_log.read_last(WINDOW)


def check_quality(df: pd.DataFrame):
    needed = FEATURES + ["predicted_price", "price"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes : {missing}")
    if df[FEATURES + ["predicted_price"]].isna().any().any():
        raise ValueError("Valeurs manquantes")
    if (df[["carat", "volume"]] <= 0).any().any():
        raise ValueError("carat ou volume <= 0")
    for col, allowed in CATEGORIES.items():
        unknown = set(df[col]) - set(allowed)
        if unknown:
            raise ValueError(f"{col} : catégories inconnues {unknown}")


def detect_drift(reference: pd.DataFrame, current: pd.DataFrame, html_path: str):
    from evidently import Report
    from evidently.presets import DataDriftPreset

    snapshot = Report([DataDriftPreset()]).run(current[FEATURES], reference[FEATURES])
    snapshot.save_html(html_path)
    drifted = []
    for metric in snapshot.dict()["metrics"]:
        cfg = metric["config"]
        if not cfg["type"].endswith("ValueDrift"):
            continue
        value, limit = float(metric["value"]), cfg["threshold"]
        # p-value : dérive si petite ; distance : dérive si grande
        if (value < limit) if "p_value" in cfg["method"] else (value >= limit):
            drifted.append(cfg["column"])
    return drifted


def performance(df: pd.DataFrame) -> dict:
    """Métriques sur les lignes dont le vrai prix est connu."""
    known = df.dropna(subset=["price"])
    if len(known) < MIN_LABELED:
        return {}
    y, p = known["price"].to_numpy(float), known["predicted_price"].to_numpy(float)
    err = y - p
    result = {
        "mae": np.abs(err).mean(),
        "rmse": np.sqrt((err**2).mean()),
        "mape": (np.abs(err) / y).mean() * 100,
    }
    if y.std() > 0:
        result["r2"] = 1 - (err**2).sum() / ((y - y.mean()) ** 2).sum()
    return {k: float(v) for k, v in result.items()}

def target_drift(reference, current):
    """Écart entre les vrais prix actuels et ceux de l'entraînement."""
    from scipy.stats import wasserstein_distance

    prices = current["price"].dropna()
    if len(prices) < MIN_LABELED:
        return None
    return float(wasserstein_distance(reference["price"], prices) / reference["price"].std())
def run() -> bool:
    """Renvoie True s'il y a une alerte."""
    current = read_log()
    if len(current) < MIN_ROWS:
        print(f"{len(current)} prédictions (< {MIN_ROWS}) : pas d'analyse")
        return False

    import mlflow

    check_quality(current)
    reference, _ = split_dev()
    os.makedirs(OUT_DIR, exist_ok=True)
    html = os.path.join(OUT_DIR, "drift.html")
    drifted = detect_drift(reference, current, html)
    perf = performance(current)
    target = target_drift(reference, current)
    target_alert = target is not None and target >= 0.1
    alert = len(drifted) >= MIN_DRIFTED or perf.get("mae", 0) > MAX_MAE or target_alert

    mlflow.set_experiment("diamonds-monitoring")
    with mlflow.start_run():
        if target is not None:
            mlflow.log_metric("target_drift", target)
        mlflow.log_metrics({"n_rows": len(current), "n_drifted": len(drifted),
                            "n_labeled": int(current["price"].notna().sum()),
                            "alert": int(alert), **perf})
        mlflow.log_param("drifted_columns", ",".join(drifted) or "aucune")
        mlflow.log_artifact(html)
    print(json.dumps({"drifted": drifted, "performance": perf, "alert": alert}, indent=2))
    return alert


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["simulate", "run"])
    parser.add_argument("--drift", action="store_true")
    args = parser.parse_args()
    simulate(args.drift) if args.command == "simulate" else run()