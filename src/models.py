"""Model registry for G14 MLP and reference comparison models (Section 4.1 & 6.3).

Every entry includes:
- model_id: standardized identifier matching CSV schema (e.g., "mlp_pm25")
- model_group: standardized group code ("G14", "G1", "G6", "G7", "G0")
- model_family: standardized family ("neural", "linear", "ensemble", "boosting", "baseline")
- builder: callable returning a fresh leakage-free sklearn Pipeline/estimator
"""

from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from src.config import MODEL_FAMILY, MODEL_GROUP, MODEL_ID, SEED
from src.mlp_model import build_default_mlp, build_mlp_model, load_best_mlp_params


def get_models(feature_names=None, mlp_params=None, include_tuned=True):
    """Return an ordered dict of model specs keyed by standardized model_id."""
    specs = {
        "baseline_mean": {
            "model_id": "baseline_mean",
            "model_group": "G0",
            "model_family": "baseline",
            "is_baseline": True,
            "builder": lambda: DummyRegressor(strategy="mean"),
        },
        "lasso_pm25": {
            "model_id": "lasso_pm25",
            "model_group": "G1",
            "model_family": "linear",
            "is_baseline": False,
            "builder": lambda: Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", RobustScaler()),
                    ("model", Lasso(alpha=0.1, max_iter=5000, random_state=SEED)),
                ]
            ),
        },
        "ridge_pm25": {
            "model_id": "ridge_pm25",
            "model_group": "G1",
            "model_family": "linear",
            "is_baseline": False,
            "builder": lambda: Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", RobustScaler()),
                    ("model", Ridge(alpha=10.0, random_state=SEED)),
                ]
            ),
        },
        "extratrees_pm25": {
            "model_id": "extratrees_pm25",
            "model_group": "G6",
            "model_family": "ensemble",
            "is_baseline": False,
            "builder": lambda: Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "model",
                        ExtraTreesRegressor(
                            n_estimators=100,
                            max_depth=12,
                            min_samples_leaf=5,
                            random_state=SEED,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
        },
        "hgb_pm25": {
            "model_id": "hgb_pm25",
            "model_group": "G7",
            "model_family": "boosting",
            "is_baseline": False,
            "builder": lambda: HistGradientBoostingRegressor(
                max_depth=5,
                learning_rate=0.05,
                max_iter=200,
                min_samples_leaf=30,
                l2_regularization=1.0,
                random_state=SEED,
            ),
        },
        "mlp_default": {
            "model_id": "mlp_default",
            "model_group": MODEL_GROUP,
            "model_family": MODEL_FAMILY,
            "is_baseline": False,
            "builder": lambda fn=feature_names: build_default_mlp(feature_names=fn),
        },
    }

    if include_tuned:
        if mlp_params is None:
            try:
                mlp_params = load_best_mlp_params()
            except FileNotFoundError:
                mlp_params = None

        if mlp_params is not None:
            p_copy = dict(mlp_params)
            specs[MODEL_ID] = {
                "model_id": MODEL_ID,
                "model_group": MODEL_GROUP,
                "model_family": MODEL_FAMILY,
                "is_baseline": False,
                "builder": lambda p=p_copy, fn=feature_names: build_mlp_model(
                    feature_names=fn, **p
                ),
            }

    return specs
