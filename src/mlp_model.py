"""MLP model builder and official G14 search space (Sections 5.3, 6.5, 6.6).

Group: G14 (MLP)
Task: Daily surface PM2.5 regression
Preprocessing (§5.3.1 & §5.3.2):
    - Training-fold median imputation + missingness indicators (for Sentinel-5P NO2, CO, O3)
    - RobustScaler fitted inside each training fold (robust to skewed AOD/NO2/CO outliers)
Search space (§6.5):
    - hidden_layer_sizes: {(64, 32), (128, 64), (256, 128)}
    - learning_rate_init: [1e-4, 5e-4, 1e-3, 5e-3]
    - activation: {relu, tanh}
"""

import ast
import hashlib
import json
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, MissingIndicator, SimpleImputer
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler

from src.config import (
    BATCH_SIZE,
    EARLY_STOPPING,
    MAX_ITER,
    MLP_ALPHA,
    MODEL_NAME,
    N_ITER_NO_CHANGE,
    RESULTS_DIR,
    SEED,
    SENTINEL_COLS,
)


# =========================================================
# 1. OFFICIAL PREDEFINED G14 SEARCH SPACE (Section 6.5)
# =========================================================

MLP_SEARCH_SPACE = {
    "hidden_layer_sizes": [
        (64, 32),
        (128, 64),
        (256, 128),
    ],
    "learning_rate_init": [
        1e-4,
        5e-4,
        1e-3,
        5e-3,
    ],
    "activation": [
        "relu",
        "tanh",
    ],
}


# =========================================================
# 2. STARTING CONFIGURATION (Section 6.6)
# =========================================================

MLP_DEFAULT_PARAMS = {
    "hidden_layer_sizes": (64, 32),
    "activation": "relu",
    "solver": "adam",
    "learning_rate_init": 0.001,
    "alpha": 1e-4,
    "scaler": "standard",
    "add_missing_indicator": False,
    "early_stopping": EARLY_STOPPING,
    "max_iter": MAX_ITER,
    "batch_size": BATCH_SIZE,
}


# =========================================================
# 3. PREPROCESSING & PIPELINE BUILDER
# =========================================================

def build_preprocessor(
    feature_names=None,
    scaler="robust",
    imputer="median",
    add_missing_indicator=True,
):
    """Build fold-safe preprocessing step (imputation + optional indicators + scaling)."""
    scaler_obj = RobustScaler() if str(scaler).lower() == "robust" else StandardScaler()
    imp_obj = (
        KNNImputer(n_neighbors=5)
        if str(imputer).lower() == "knn"
        else SimpleImputer(strategy="median")
    )

    if not add_missing_indicator or feature_names is None:
        return Pipeline(steps=[("imputer", imp_obj), ("scaler", scaler_obj)])

    sentinel_present = [c for c in SENTINEL_COLS if c in feature_names]
    other_present = [c for c in feature_names if c not in sentinel_present]

    transformers = []
    if sentinel_present:
        transformers.append(
            (
                "sentinel_num",
                Pipeline([("imputer", imp_obj), ("scaler", scaler_obj)]),
                sentinel_present,
            )
        )
        transformers.append(
            (
                "sentinel_ind",
                MissingIndicator(features="all", error_on_new=False),
                sentinel_present,
            )
        )
    if other_present:
        other_imp = (
            KNNImputer(n_neighbors=5)
            if str(imputer).lower() == "knn"
            else SimpleImputer(strategy="median")
        )
        other_scaler = (
            RobustScaler() if str(scaler).lower() == "robust" else StandardScaler()
        )
        transformers.append(
            (
                "other_num",
                Pipeline([("imputer", other_imp), ("scaler", other_scaler)]),
                other_present,
            )
        )

    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_mlp_model(
    hidden_layer_sizes=(64, 32),
    activation="relu",
    solver="adam",
    learning_rate_init=0.001,
    alpha=MLP_ALPHA,
    scaler="robust",
    imputer="median",
    add_missing_indicator=True,
    feature_names=None,
    early_stopping=EARLY_STOPPING,
    max_iter=MAX_ITER,
    batch_size=BATCH_SIZE,
    n_iter_no_change=N_ITER_NO_CHANGE,
    random_state=SEED,
):
    """Build a leakage-free MLP regression pipeline."""
    if isinstance(hidden_layer_sizes, str):
        hidden_layer_sizes = ast.literal_eval(hidden_layer_sizes)
    hidden_layer_sizes = tuple(int(x) for x in hidden_layer_sizes)

    preprocessor = build_preprocessor(
        feature_names=feature_names,
        scaler=scaler,
        imputer=imputer,
        add_missing_indicator=add_missing_indicator,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "mlp",
                MLPRegressor(
                    hidden_layer_sizes=hidden_layer_sizes,
                    activation=activation,
                    solver=solver,
                    alpha=float(alpha),
                    batch_size=int(batch_size),
                    learning_rate_init=float(learning_rate_init),
                    early_stopping=early_stopping,
                    validation_fraction=0.1,
                    n_iter_no_change=int(n_iter_no_change),
                    max_iter=int(max_iter),
                    random_state=int(random_state),
                    shuffle=True,
                ),
            ),
        ]
    )


def build_default_mlp(feature_names=None):
    """Return the untuned Section 6.6 starting MLP configuration."""
    return build_mlp_model(feature_names=feature_names, **MLP_DEFAULT_PARAMS)


def load_best_mlp_params(best_file=None):
    """Load Optuna-selected best G14 MLP hyperparameters."""
    path = (
        Path(best_file)
        if best_file is not None
        else RESULTS_DIR / "tuning" / MODEL_NAME / "mlp_best_parameters.json"
    )
    if not path.exists():
        raise FileNotFoundError(f"Best parameters file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        saved = json.load(f)

    params = saved.get("best_parameters", saved.get("best_params", saved))
    hidden = params.get("hidden_layer_sizes", (64, 32))
    if isinstance(hidden, str):
        hidden = ast.literal_eval(hidden)

    return {
        "hidden_layer_sizes": tuple(int(x) for x in hidden),
        "activation": str(params.get("activation", "relu")),
        "solver": str(params.get("solver", "adam")),
        "learning_rate_init": float(params.get("learning_rate_init", 0.001)),
        "alpha": float(params.get("alpha", MLP_ALPHA)),
        "scaler": str(params.get("scaler", "robust")),
        "imputer": str(params.get("imputer", "median")),
        "add_missing_indicator": bool(params.get("add_missing_indicator", True)),
        "early_stopping": bool(params.get("early_stopping", EARLY_STOPPING)),
        "max_iter": int(params.get("max_iter", MAX_ITER)),
        "batch_size": int(params.get("batch_size", BATCH_SIZE)),
    }


def get_pipeline_hash(pipeline):
    """Return a short deterministic SHA-256 hash of pipeline representation."""
    rep = repr(pipeline).encode("utf-8")
    return hashlib.sha256(rep).hexdigest()[:12]


def get_mlp_configuration(model):
    mlp = model.named_steps["mlp"]
    return {
        "model": "MLPRegressor",
        "hidden_layer_sizes": mlp.hidden_layer_sizes,
        "activation": mlp.activation,
        "solver": mlp.solver,
        "alpha": mlp.alpha,
        "batch_size": mlp.batch_size,
        "learning_rate_init": mlp.learning_rate_init,
        "early_stopping": mlp.early_stopping,
        "validation_fraction": mlp.validation_fraction,
        "n_iter_no_change": mlp.n_iter_no_change,
        "max_iter": mlp.max_iter,
        "random_state": mlp.random_state,
    }
