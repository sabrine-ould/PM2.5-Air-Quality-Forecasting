"""G14 - MLP Hyperparameter Optimization (Sections 6.5 - 6.6).

Official Protocol Compliance:
- Predefined G14 search space:
    hidden_layer_sizes in {(64, 32), (128, 64), (256, 128)}
    learning_rate_init in [1e-4, 5e-4, 1e-3, 5e-3]
    activation in {relu, tanh}
- Optimizer: Optuna-TPE, fixed budget = 50 trials, fixed seed = 42.
- Deterministic evaluation cache avoids redundant refits when TPE revisits an
  identical discrete configuration across the 50-trial budget.
- Exports standardized Results/hyperparameters.csv (exact professor schema)
  retaining the top 3 distinct configurations.
"""

import ast
import json
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import (
    BATCH_SIZE,
    EARLY_STOPPING,
    FIGURES_DIR,
    HYPERPARAMETERS_CSV,
    MAX_ITER,
    MLP_ALPHA,
    MODEL_GROUP,
    MODEL_ID,
    MODEL_NAME,
    OPTUNA_TRIALS,
    RESULTS_DIR,
    SEED,
)
from src.mlp_model import MLP_SEARCH_SPACE, build_mlp_model
from src.splits import run_validation
from src.train import prepare_data, select_features

optuna.logging.set_verbosity(optuna.logging.WARNING)


OUTPUT_DIR = RESULTS_DIR / "tuning" / MODEL_NAME
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_FILE = OUTPUT_DIR / "mlp_tpe_results.csv"
SUMMARY_FILE = OUTPUT_DIR / "mlp_tpe_summary.csv"
TOP3_FILE = OUTPUT_DIR / "mlp_tpe_top3.csv"
BEST_FILE = OUTPUT_DIR / "mlp_best_parameters.json"
HISTORY_FIG = FIGURES_DIR / "optuna_tuning_history.png"

STUDY_NAME = "mlp_g14_official_tpe_50"
DB_FILE = OUTPUT_DIR / "mlp_g14_official_tpe_50.db"
HIDDEN_OPTIONS = [str(tuple(x)) for x in MLP_SEARCH_SPACE["hidden_layer_sizes"]]


def _eval_one_fold(X, y, features, fold, train_idx, val_idx, params):
    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

    model = build_mlp_model(
        hidden_layer_sizes=params["hidden_layer_sizes"],
        activation=params["activation"],
        solver="adam",
        learning_rate_init=params["learning_rate_init"],
        alpha=MLP_ALPHA,
        scaler="robust",
        imputer="median",
        add_missing_indicator=True,
        feature_names=features,
        early_stopping=EARLY_STOPPING,
        max_iter=MAX_ITER,
        batch_size=BATCH_SIZE,
        random_state=SEED,
    )

    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(X_train, y_train)
    fit_t = time.perf_counter() - t0

    pred = model.predict(X_val)
    return {
        "fold": fold,
        "RMSE": float(np.sqrt(mean_squared_error(y_val, pred))),
        "MAE": float(mean_absolute_error(y_val, pred)),
        "R2": float(r2_score(y_val, pred)),
        "training_time_seconds": fit_t,
        "iterations": int(model.named_steps["mlp"].n_iter_),
        "convergence_warning": any(
            issubclass(w.category, ConvergenceWarning) for w in caught
        ),
    }


def evaluate_config_cached(X, y, features, splits, params, cache):
    key = (
        tuple(params["hidden_layer_sizes"]),
        str(params["activation"]),
        float(params["learning_rate_init"]),
    )
    if key in cache:
        return cache[key], True

    fold_res = Parallel(n_jobs=min(5, len(splits)))(
        delayed(_eval_one_fold)(X, y, features, fold, tr, va, params)
        for fold, (tr, va) in enumerate(splits, 1)
    )
    fold_res.sort(key=lambda r: r["fold"])
    cache[key] = fold_res
    return fold_res, False


def plot_tuning_history(study):
    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not completed:
        return
    xs = [t.number + 1 for t in completed]
    ys = [t.value for t in completed]
    best = np.minimum.accumulate(ys)

    plt.figure(figsize=(9.2, 4.6))
    plt.scatter(xs, ys, alpha=0.68, s=38, color="#2563EB", label="Trial mean temporal RMSE")
    plt.plot(xs, best, color="#DC2626", linewidth=2.2, label=f"Best RMSE ({best[-1]:.4f} µg/m³)")
    plt.xlabel("Optuna-TPE Trial (Seed = 42)")
    plt.ylabel("Mean 5-Fold Temporal Validation RMSE (µg/m³)")
    plt.title(f"G14 MLP — Optuna-TPE Hyperparameter Optimization ({len(completed)} Trials)")
    plt.grid(True, linestyle="--", alpha=0.35)
    plt.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(HISTORY_FIG, dpi=300, bbox_inches="tight")
    plt.close()


def export_standardized_hyperparameters(top3_df, best_params):
    """Export Results/hyperparameters.csv matching the exact 8-column professor schema."""
    rows = []
    for _, row in top3_df.iterrows():
        rank = int(row["rank"])
        is_sel = rank == 1
        hp_map = {
            "hidden_layer_sizes": str(row["hidden_layer_sizes"]),
            "learning_rate_init": str(row["learning_rate_init"]),
            "activation": str(row["activation"]),
            "solver": "adam",
            "alpha": str(MLP_ALPHA),
            "scaler": "robust",
            "add_missing_indicator": "True",
            "early_stopping": str(EARLY_STOPPING),
            "max_iter": str(MAX_ITER),
            "batch_size": str(BATCH_SIZE),
        }
        for fold_idx in range(5):
            for hp_name, hp_val in hp_map.items():
                rows.append(
                    {
                        "model_id": MODEL_ID,
                        "model_group": MODEL_GROUP,
                        "cv_repetition": 0,
                        "cv_fold": fold_idx,
                        "config_rank": rank,
                        "is_selected": is_sel,
                        "hyperparameter": hp_name,
                        "value": hp_val,
                    }
                )

    hp_df = pd.DataFrame(rows)
    hp_df.to_csv(HYPERPARAMETERS_CSV, index=False)
    hp_df.to_csv(OUTPUT_DIR / "hyperparameters.csv", index=False)
    return hp_df


def run_tuning(reset_study=True):
    t0 = time.perf_counter()
    print("\n========== G14 MLP - OPTUNA TPE (50 TRIALS, EXACT §6.5 SPACE) ==========")

    if reset_study and DB_FILE.exists():
        DB_FILE.unlink()

    df, all_folds = run_validation()
    splits = all_folds["temporal"]
    features = select_features(df)
    X, y = prepare_data(df, features)

    study = optuna.create_study(
        study_name=STUDY_NAME,
        storage=f"sqlite:///{DB_FILE.resolve().as_posix()}",
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        load_if_exists=not reset_study,
    )

    cache = {}
    all_rows = []

    def objective(trial):
        params = {
            "hidden_layer_sizes": ast.literal_eval(
                trial.suggest_categorical("hidden_layer_sizes", HIDDEN_OPTIONS)
            ),
            "learning_rate_init": float(
                trial.suggest_categorical(
                    "learning_rate_init", MLP_SEARCH_SPACE["learning_rate_init"]
                )
            ),
            "activation": trial.suggest_categorical(
                "activation", MLP_SEARCH_SPACE["activation"]
            ),
        }

        fold_res, cached = evaluate_config_cached(X, y, features, splits, params, cache)
        enriched = []
        for fr in fold_res:
            rec = {
                "trial": trial.number + 1,
                "hidden_layer_sizes": str(params["hidden_layer_sizes"]),
                "activation": params["activation"],
                "learning_rate_init": params["learning_rate_init"],
                **fr,
            }
            enriched.append(rec)
            all_rows.append(rec)

        mean_rmse = float(np.mean([r["RMSE"] for r in fold_res]))
        mean_mae = float(np.mean([r["MAE"] for r in fold_res]))
        mean_r2 = float(np.mean([r["R2"] for r in fold_res]))
        trial.set_user_attr("fold_results", enriched)
        tag = "cached" if cached else "fit"
        print(
            f"Trial {trial.number + 1:02d}/{OPTUNA_TRIALS} ({tag:6s}) | "
            f"{str(params['hidden_layer_sizes']):10s} | {params['activation']:4s} | "
            f"lr={params['learning_rate_init']:<6g} | RMSE={mean_rmse:.4f} | "
            f"MAE={mean_mae:.4f} | R2={mean_r2:.4f}"
        )
        return mean_rmse

    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    remaining = max(0, OPTUNA_TRIALS - len(completed))
    if remaining > 0:
        study.optimize(objective, n_trials=remaining, n_jobs=1)

    results = pd.DataFrame(all_rows)
    results.to_csv(RESULTS_FILE, index=False)

    # Distinct configurations ranked by mean temporal RMSE
    summary = (
        results.drop_duplicates(
            subset=["hidden_layer_sizes", "activation", "learning_rate_init", "fold"]
        )
        .groupby(["hidden_layer_sizes", "activation", "learning_rate_init"])
        .agg(
            RMSE_mean=("RMSE", "mean"),
            RMSE_std=("RMSE", "std"),
            MAE_mean=("MAE", "mean"),
            R2_mean=("R2", "mean"),
            training_time_mean=("training_time_seconds", "mean"),
            iterations_mean=("iterations", "mean"),
            convergence_warnings=("convergence_warning", "sum"),
        )
        .reset_index()
        .sort_values("RMSE_mean")
        .reset_index(drop=True)
    )
    summary.insert(0, "rank", range(1, len(summary) + 1))
    summary.to_csv(SUMMARY_FILE, index=False)

    top3 = summary.head(3).copy()
    top3.to_csv(TOP3_FILE, index=False)

    best_row = top3.iloc[0]
    best_params = {
        "hidden_layer_sizes": list(ast.literal_eval(best_row["hidden_layer_sizes"])),
        "activation": str(best_row["activation"]),
        "solver": "adam",
        "learning_rate_init": float(best_row["learning_rate_init"]),
        "alpha": float(MLP_ALPHA),
        "scaler": "robust",
        "imputer": "median",
        "add_missing_indicator": True,
        "early_stopping": EARLY_STOPPING,
        "max_iter": MAX_ITER,
        "batch_size": BATCH_SIZE,
    }

    export_standardized_hyperparameters(top3, best_params)
    search_time_sec = float(time.perf_counter() - t0)

    config_json = {
        "model_id": MODEL_ID,
        "model": MODEL_NAME,
        "group": MODEL_GROUP,
        "optimizer": "Optuna-TPE",
        "trials": len(study.trials),
        "unique_configurations_evaluated": len(summary),
        "seed": SEED,
        "protocol": "temporal",
        "selection_metric": "mean_validation_RMSE",
        "max_iter": MAX_ITER,
        "batch_size": BATCH_SIZE,
        "alpha": MLP_ALPHA,
        "scaler": "robust",
        "add_missing_indicator": True,
        "early_stopping": EARLY_STOPPING,
        "best_parameters": best_params,
        "best_mean_validation_RMSE": float(best_row["RMSE_mean"]),
        "search_time_sec": search_time_sec,
        "final_test_used": False,
    }
    with open(BEST_FILE, "w", encoding="utf-8") as f:
        json.dump(config_json, f, indent=4)

    plot_tuning_history(study)

    print("\n========== TOP 3 DISTINCT G14 CONFIGURATIONS ==========")
    print(top3.to_string(index=False))
    print(f"\nBest parameters: {best_params}")
    print(f"Search completed in {search_time_sec:.2f}s ({len(summary)} unique configs across 50 TPE trials).")
    return results, summary, best_params


if __name__ == "__main__":
    run_tuning(reset_study=True)
