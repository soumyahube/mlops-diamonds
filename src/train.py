"""Étape « train » : split -> pipeline sklearn -> entraînement -> run MLflow.

Chaque run est enregistré dans le Tracking MLflow (paramètres, métriques,
graphiques, modèle comme artefact). Le Model Registry n'est PAS alimenté ici :
on y enregistre seulement le meilleur modèle avec src/register_best.py.

Avec `search: true`, les hyperparamètres sont choisis par random search
(valeurs possibles dans la section `search_space` de params.yaml).

Usage : python -m src.train
"""
import logging
import os

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from dotenv import load_dotenv
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from src.evaluate import (
    evaluate_model,
    plot_feature_importance,
    plot_pred_vs_actual,
)
from src.explain import plot_shap_summary
from src.save_model import save_model

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s - %(message)s")

# Ordres du pire au meilleur
CUT_ORDER = ["Fair", "Good", "Very Good", "Premium", "Ideal"]
COLOR_ORDER = ["J", "I", "H", "G", "F", "E", "D"]
CLARITY_ORDER = ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]

CATEGORICAL = ["cut", "color", "clarity"]
NUMERICAL = ["carat", "volume"]
FEATURE_NAMES = CATEGORICAL + NUMERICAL   # ordre après ColumnTransformer
TARGET = "price"


# Hyperparamètres réellement utilisés par chaque modèle (voir build_pipeline)
MODEL_PARAMS = {
    "linear": [],
    "random_forest": ["n_estimators", "max_depth", "min_samples_leaf"],
    "gradient_boosting": ["n_estimators", "max_depth", "learning_rate", "subsample"],
}


def params_to_log(params: dict, use_search: bool) -> dict:
    """Garde seulement les paramètres qui ont un effet sur ce run."""
    keys = ["train_path", "model", "log_target", "test_size", "random_state"]
    if use_search:
        # les hyperparamètres retenus sont loggés après la recherche
        keys += ["n_iter", "cv"]
    else:
        keys += MODEL_PARAMS[params["model"]]
    logged = {k: params[k] for k in keys if k in params}
    logged["search"] = use_search
    return logged


def split_data(df: pd.DataFrame, test_size: float, random_state: int):
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def build_pipeline(params: dict):
    encoder = ColumnTransformer(
        [("ordinal",
          OrdinalEncoder(categories=[CUT_ORDER, COLOR_ORDER, CLARITY_ORDER]),
          CATEGORICAL)],
        remainder="passthrough",   # carat et volume passent tels quels
    )

    name = params["model"]
    if name == "linear":
        regressor = LinearRegression()
    elif name == "random_forest":
        regressor = RandomForestRegressor(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            min_samples_leaf=params.get("min_samples_leaf", 1),
            random_state=params["random_state"],
            n_jobs=-1,
        )
    elif name == "gradient_boosting":
        regressor = GradientBoostingRegressor(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            learning_rate=params["learning_rate"],
            subsample=params.get("subsample", 1.0),
            random_state=params["random_state"],
        )
    else:
        raise ValueError(f"Modèle inconnu : {name}")

    pipe = Pipeline([("prep", encoder), ("model", regressor)])

    if params["log_target"]:
        # entraîne sur log(price), prédit en prix réels grâce à expm1
        return TransformedTargetRegressor(
            regressor=pipe, func=np.log1p, inverse_func=np.expm1
        )
    return pipe


def train_model(X_train, y_train, params: dict):
    """Entraînement avec les hyperparamètres fixes de params."""
    model = build_pipeline(params)
    model.fit(X_train, y_train)
    return model


def tune_model(X_train, y_train, params: dict, space: dict):
    """Random search + validation croisée, sur le jeu d'entraînement seul.

    Retourne (meilleur modèle, meilleurs hyperparamètres, MAE de CV).
    """
    model = build_pipeline(params)

    # nom complet de chaque paramètre
    # (ex. max_depth -> regressor__model__max_depth avec log_target)
    prefix = "regressor__model__" if params["log_target"] else "model__"
    distributions = {prefix + name: values for name, values in space.items()}

    search = RandomizedSearchCV(
        model,
        distributions,
        n_iter=params.get("n_iter", 10),
        cv=params.get("cv", 3),
        scoring="neg_mean_absolute_error",   # en dollars
        random_state=params["random_state"],
        n_jobs=2,                            # mettre 1 si la mémoire manque
        verbose=1,
    )
    search.fit(X_train, y_train)

    best = {k.removeprefix(prefix): v for k, v in search.best_params_.items()}
    return search.best_estimator_, best, -search.best_score_


def main(params_path: str = "params.yaml", overrides: dict | None = None) -> None:
    load_dotenv()
    with open(params_path) as f:
        all_params = yaml.safe_load(f)
    params = all_params["train"]
    if overrides:                       # ex. {"model": "linear", "log_target": False}
        params.update(overrides)

    # pas de recherche pour un modèle sans search_space (ex. linear)
    space = all_params.get("search_space", {}).get(params["model"])
    use_search = bool(params.get("search") and space)

    df = pd.read_csv(params["train_path"])
    logger.info("Données chargées : %d lignes", len(df))
    X_train, X_test, y_train, y_test = split_data(
        df, params["test_size"], params["random_state"]
    )

    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    mlflow.set_experiment("diamonds-price")

    run_name = f"{params['model']}_log{params['log_target']}"
    if use_search:
        run_name += "_search"
    elif "max_depth" in MODEL_PARAMS.get(params["model"], []):
        run_name += f"_depth{params['max_depth']}"

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(params_to_log(params, use_search))
        mlflow.log_param("n_rows", len(df))

        if use_search:
            model, best, cv_mae = tune_model(X_train, y_train, params, space)
            mlflow.log_params(best)
            mlflow.log_metric("cv_mae", cv_mae)
            logger.info("Meilleurs hyperparamètres : %s", best)
        else:
            model = train_model(X_train, y_train, params)

        metrics = evaluate_model(model, X_test, y_test)
        mlflow.log_metrics(metrics)

        # graphiques
        mlflow.log_artifact(plot_pred_vs_actual(model, X_test, y_test))
        importance_path = plot_feature_importance(model, FEATURE_NAMES)
        shap_path = plot_shap_summary(model, X_test, FEATURE_NAMES)
        if shap_path:
            mlflow.log_artifact(shap_path)
        if importance_path:
            mlflow.log_artifact(importance_path)

        # Modèle loggé comme artefact du run (Tracking), pour TOUS les modèles.
        # Pas de registered_model_name : le Registry est alimenté plus tard,
        # seulement avec le meilleur modèle (src/register_best.py).
        mlflow.sklearn.log_model(
            model,
            name="model",
            skops_trusted_types=[
                "sklearn.tree._tree.Tree",
                "numpy.core._multiarray_umath.expm1",
                "numpy.core._multiarray_umath.log1p",
                "sklearn._loss._loss.CyHalfSquaredError",
            ],
        )

        save_model(model, metrics)

        logger.info("Run terminé : %s", metrics)


if __name__ == "__main__":
    main()