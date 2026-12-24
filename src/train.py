"""G14 - Multi-Model & Tuned MLP Cross-Validation Training (Sections 6.1 - 6.3).

Produces:
- Standardized Results/results.csv (exact 35-column professor schema)
- Standardized Results/experiments.csv (exact 15-column professor schema)
- Detailed MLP fold metrics, CV summary, fold models (.joblib), OOF predictions
- Figure: figures/model_comparison_cv.png
"""

import datetime
import json
import os
import platform
import subprocess
import time
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import scipy
import sklearn
from sklearn.exceptions import ConvergenceWarning

from src.config import (
    BOOTSTRAP_N,
    CV_SCHEME_MAP,
    EXPERIMENTS_CSV,
    FIGURES_DIR,
    MODEL_FAMILY,
    MODEL_GROUP,
    MODEL_ID,
    MODEL_NAME,
    OPTUNA_TRIALS,
    RESULTS_CSV,
    RESULTS_DIR,
    SEARCH_SPACE_ID,
    SEED,
    SHARED_FOLD_PATHS,
    TARGET,
    predictors,
)
from src.mlp_model import (
    build_mlp_model,
    get_mlp_configuration,
    get_pipeline_hash,
    load_best_mlp_params,
)
from src.models import get_models
from src.splits import run_validation


PROTOCOLS = ["temporal", "spatial", "standard"]
METRICS_LIST = ["rmse", "mae", "r2", "mape", "smape", "nrmse", "mase"]

MODEL_RESULTS_DIR = RESULTS_DIR / "models" / MODEL_NAME
OOF_DIR = RESULTS_DIR / "oof_predictions"
MODEL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OOF_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

METRICS_FILE = RESULTS_DIR / "mlp_fold_metrics.csv"
SUMMARY_FILE = RESULTS_DIR / "mlp_cv_summary.csv"
ALL_MODELS_SUMMARY_FILE = RESULTS_DIR / "all_models_cv_summary.csv"
CONFIG_FILE = MODEL_RESULTS_DIR / "mlp_configuration.json"
COMPARISON_FIG = FIGURES_DIR / "model_comparison_cv.png"

RESULTS_SCHEMA_COLS = [
    "model_id", "model_group", "model_family", "dataset_split", "cv_scheme",
    "cv_purpose", "cv_repetition", "cv_fold", "niveau", "metric", "is_primary",
    "value", "std", "ci_lower", "ci_upper", "n_samples", "train_size",
    "horizon_step", "forecast_origin", "baseline_metric_value", "config_rank",
    "robustness_variant", "delta_vs_reference", "random_state", "seed_group",
    "fit_time_sec", "search_time_sec", "inference_time_sec", "model_size_mb",
    "n_parameters", "n_trees", "hardware", "n_features", "fold_file", "notes",
]

HARDWARE_STR = f"{platform.processor() or platform.machine()} ({os.cpu_count()} cores); {platform.system()}; no GPU"


def select_features(df):
    missing = [c for c in predictors if c not in df.columns]
    if missing:
        raise ValueError(f"Missing base predictors: {missing}")
    return list(predictors)


def prepare_data(df, feature_columns):
    X = df[feature_columns].copy()
    y = pd.to_numeric(df[TARGET], errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    if y.isna().any():
        raise ValueError("Target contains missing or invalid values.")
    return X, y


def compute_all_metrics(y_true, y_pred, y_train=None):
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mse = float(sklearn.metrics.mean_squared_error(yt, yp))
    rmse = float(np.sqrt(mse))
    mae = float(sklearn.metrics.mean_absolute_error(yt, yp))
    r2 = float(sklearn.metrics.r2_score(yt, yp))

    # MAPE & sMAPE (with explicit caution for near-zero values per §6.3)
    nz = np.abs(yt) > 1e-8
    mape = float(np.mean(np.abs((yt[nz] - yp[nz]) / yt[nz])) * 100.0) if nz.all() else np.nan
    denom = np.abs(yt) + np.abs(yp)
    smape = float(np.mean(2.0 * np.abs(yt - yp) / np.where(denom > 1e-8, denom, 1e-8)) * 100.0)
    mean_yt = float(np.mean(yt))
    nrmse = float(rmse / mean_yt) if abs(mean_yt) > 1e-8 else np.nan

    # MASE relative to naive in-sample MAE (or mean baseline MAE if y_train unavailable)
    if y_train is not None and len(y_train) > 1:
        ytr = np.asarray(y_train, dtype=float)
        baseline_mae = float(np.mean(np.abs(np.diff(ytr))))
        if baseline_mae <= 1e-8:
            baseline_mae = float(np.mean(np.abs(ytr - np.mean(ytr))))
    else:
        baseline_mae = float(np.mean(np.abs(yt - np.mean(yt))))
    mase = float(mae / baseline_mae) if baseline_mae > 1e-8 else np.nan

    return {
        "rmse": rmse,
        "mae": mae,
        "mse": mse,
        "r2": r2,
        "mape": mape,
        "smape": smape,
        "nrmse": nrmse,
        "mase": mase,
        "baseline_mae": baseline_mae,
    }


def bootstrap_ci(values, n_bootstrap=BOOTSTRAP_N, seed=SEED):
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return np.nan, np.nan
    if len(arr) == 1:
        return float(arr[0]), float(arr[0])
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(arr), size=(n_bootstrap, len(arr)), replace=True)
    means = arr[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def get_model_complexity(model):
    n_params, n_trees = np.nan, np.nan
    if hasattr(model, "named_steps") and "mlp" in model.named_steps:
        mlp = model.named_steps["mlp"]
        n_params = int(
            sum(np.size(w) for w in mlp.coefs_) + sum(np.size(b) for b in mlp.intercepts_)
        )
    elif hasattr(model, "named_steps") and "model" in model.named_steps:
        est = model.named_steps["model"]
        if hasattr(est, "estimators_"):
            n_trees = int(len(est.estimators_))
        elif hasattr(est, "coef_"):
            n_params = int(np.size(est.coef_) + 1)
    elif hasattr(model, "n_iter_"):
        n_trees = int(model.n_iter_)
    return n_params, n_trees


def get_git_commit():
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "uncommitted"
    except Exception:
        return "local_workspace"


def load_search_time():
    best_file = RESULTS_DIR / "tuning" / MODEL_NAME / "mlp_best_parameters.json"
    if best_file.exists():
        with open(best_file, "r", encoding="utf-8") as f:
            return float(json.load(f).get("search_time_sec", np.nan))
    return np.nan


def append_standardized_results(new_rows):
    new_df = pd.DataFrame(new_rows)
    for col in RESULTS_SCHEMA_COLS:
        if col not in new_df.columns:
            new_df[col] = np.nan
    new_df = new_df[RESULTS_SCHEMA_COLS]
    if RESULTS_CSV.exists():
        existing = pd.read_csv(RESULTS_CSV)
        combined = pd.concat([existing, new_df], ignore_index=True)
    else:
        combined = new_df
    combined.to_csv(RESULTS_CSV, index=False)
    return combined


def record_experiment_row(
    model_id,
    model_group,
    description,
    pipeline,
    search_strategy,
    n_trials,
    search_space_id,
    fold_file,
    start_iso,
    end_iso,
    notes="",
    overwrite=False,
):
    libs = json.dumps(
        {
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "optuna": optuna.__version__,
            "joblib": joblib.__version__,
        }
    )
    row = {
        "model_id": model_id,
        "model_group": model_group,
        "description": description,
        "pipeline_hash": get_pipeline_hash(pipeline),
        "library_versions": libs,
        "python_version": platform.python_version(),
        "hardware": HARDWARE_STR,
        "search_strategy": search_strategy,
        "n_trials": int(n_trials),
        "search_space_id": search_space_id,
        "fold_file": fold_file,
        "start_time": start_iso,
        "end_time": end_iso,
        "git_commit": get_git_commit(),
        "notes": notes,
    }
    if overwrite or not EXPERIMENTS_CSV.exists():
        pd.DataFrame([row]).to_csv(EXPERIMENTS_CSV, index=False)
    else:
        existing = pd.read_csv(EXPERIMENTS_CSV)
        existing = existing[
            ~((existing["model_id"] == model_id) & (existing["description"] == description))
        ]
        pd.concat([existing, pd.DataFrame([row])], ignore_index=True).to_csv(
            EXPERIMENTS_CSV, index=False
        )


def plot_model_comparison(summary_df):
    protocols = ["temporal", "spatial", "standard"]
    models_order = [
        "baseline_mean",
        "extratrees_pm25",
        "hgb_pm25",
        "ridge_pm25",
        "lasso_pm25",
        "mlp_default",
        MODEL_ID,
    ]
    labels_map = {
        "baseline_mean": "Dummy Mean",
        "extratrees_pm25": "Extra Trees",
        "hgb_pm25": "HistGB",
        "ridge_pm25": "Ridge",
        "lasso_pm25": "Lasso",
        "mlp_default": "MLP Default",
        MODEL_ID: "MLP G14 (Tuned)",
    }
    present = [m for m in models_order if m in summary_df["model_id"].unique()]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    x = np.arange(len(present))
    w = 0.25
    colors = {"temporal": "#1D4ED8", "spatial": "#059669", "standard": "#D97706"}

    for idx, proto in enumerate(protocols):
        sub = summary_df[summary_df["protocol"] == proto].set_index("model_id")
        rmses = [sub.loc[m, "RMSE_mean"] for m in present]
        maes = [sub.loc[m, "MAE_mean"] for m in present]
        axes[0].bar(x + (idx - 1) * w, rmses, w, label=proto.capitalize(), color=colors[proto], alpha=0.9)
        axes[1].bar(x + (idx - 1) * w, maes, w, label=proto.capitalize(), color=colors[proto], alpha=0.9)

    axes[0].set_title("Mean 5-Fold CV RMSE Across Validation Schemes")
    axes[0].set_ylabel("RMSE (µg/m³)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([labels_map[m] for m in present], rotation=25, ha="right", fontsize=9)
    axes[0].set_ylim(bottom=min(summary_df["RMSE_mean"]) * 0.94)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(frameon=True)

    axes[1].set_title("Mean 5-Fold CV MAE Across Validation Schemes")
    axes[1].set_ylabel("MAE (µg/m³)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([labels_map[m] for m in present], rotation=25, ha="right", fontsize=9)
    axes[1].set_ylim(bottom=min(summary_df["MAE_mean"]) * 0.94)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(frameon=True)

    plt.suptitle("G14 MLP vs. Reference Models on Shared Dataset (8 Common Predictors)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(COMPARISON_FIG, dpi=300, bbox_inches="tight")
    plt.close()


def run_training():
    start_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
    t0 = time.perf_counter()
    print("\n========== G14 - STANDARDIZED MULTI-MODEL CV TRAINING ==========")

    df, all_folds = run_validation()
    features = select_features(df)
    X, y = prepare_data(df, features)

    best_params = load_best_mlp_params()
    search_time = load_search_time()
    registry = get_models(feature_names=features, mlp_params=best_params, include_tuned=True)

    # Save MLP configuration JSON
    sample_mlp = build_mlp_model(feature_names=features, **best_params)
    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_id": MODEL_ID,
                "model_name": MODEL_NAME,
                "model_group": MODEL_GROUP,
                "model_family": MODEL_FAMILY,
                "seed": SEED,
                "features": features,
                "best_parameters": best_params,
                "pipeline_hash": get_pipeline_hash(sample_mlp),
                "hardware": HARDWARE_STR,
            },
            f,
            indent=4,
            default=str,
        )

    long_rows = []
    wide_rows = []
    mlp_fold_rows = []

    for protocol in PROTOCOLS:
        cv_scheme, cv_purpose, fold_file = CV_SCHEME_MAP[protocol]
        print(f"\n==================== {protocol.upper()} ({cv_scheme}) ====================")
        protocol_oof = []

        for mid, spec in registry.items():
            fold_metrics_list = []
            fit_times, inf_times, sizes_mb = [], [], []
            n_params_last, n_trees_last = np.nan, np.nan

            for fold_idx, (tr_idx, va_idx) in enumerate(all_folds[protocol]):
                X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
                y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]
                model = spec["builder"]()

                s = time.perf_counter()
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    model.fit(X_tr, y_tr)
                fit_t = time.perf_counter() - s

                s = time.perf_counter()
                y_pred = model.predict(X_va)
                inf_t = time.perf_counter() - s

                m = compute_all_metrics(y_va, y_pred, y_train=y_tr)
                n_params, n_trees = get_model_complexity(model)
                n_params_last, n_trees_last = n_params, n_trees
                fit_times.append(fit_t)
                inf_times.append(inf_t)

                origin = str(pd.to_datetime(df.iloc[va_idx]["date"]).min().date())
                size_mb = np.nan
                if mid == MODEL_ID:
                    m_path = MODEL_RESULTS_DIR / f"{protocol}_fold_{fold_idx + 1}.joblib"
                    joblib.dump(model, m_path)
                    size_mb = m_path.stat().st_size / (1024 ** 2)
                    p_path = MODEL_RESULTS_DIR / f"{protocol}_fold_{fold_idx + 1}_predictions.csv"
                    pd.DataFrame(
                        {
                            "row_index": va_idx,
                            "protocol": protocol,
                            "fold": fold_idx + 1,
                            "y_true": y_va.to_numpy(),
                            "y_pred": y_pred,
                            "residual": y_va.to_numpy() - y_pred,
                        }
                    ).to_csv(p_path, index=False)

                    mlp_fold_rows.append(
                        {
                            "model_id": mid,
                            "protocol": protocol,
                            "cv_scheme": cv_scheme,
                            "fold": fold_idx + 1,
                            "train_samples": len(tr_idx),
                            "validation_samples": len(va_idx),
                            "fit_time_sec": fit_t,
                            "inference_time_sec": inf_t,
                            "model_size_mb": size_mb,
                            "n_parameters": n_params,
                            "iterations": int(model.named_steps["mlp"].n_iter_),
                            **{k.upper(): v for k, v in m.items() if k != "baseline_mae"},
                        }
                    )
                sizes_mb.append(size_mb)

                protocol_oof.append(
                    pd.DataFrame(
                        {
                            "row_index": va_idx,
                            "protocol": protocol,
                            "fold": fold_idx,
                            "model_id": mid,
                            "y_true": y_va.to_numpy(),
                            "y_pred": y_pred,
                            "abs_error": np.abs(y_va.to_numpy() - y_pred),
                        }
                    )
                )

                wide_rows.append(
                    {
                        "model_id": mid,
                        "model_group": spec["model_group"],
                        "model_family": spec["model_family"],
                        "protocol": protocol,
                        "cv_scheme": cv_scheme,
                        "fold": fold_idx,
                        "RMSE": m["rmse"],
                        "MAE": m["mae"],
                        "R2": m["r2"],
                        "MAPE": m["mape"],
                        "sMAPE": m["smape"],
                        "NRMSE": m["nrmse"],
                        "MASE": m["mase"],
                        "fit_time_sec": fit_t,
                        "inference_time_sec": inf_t,
                    }
                )
                fold_metrics_list.append(m)

                # Standardized long rows (fold level)
                for met_name in METRICS_LIST:
                    long_rows.append(
                        {
                            "model_id": mid,
                            "model_group": spec["model_group"],
                            "model_family": spec["model_family"],
                            "dataset_split": "validation",
                            "cv_scheme": cv_scheme,
                            "cv_purpose": cv_purpose,
                            "cv_repetition": 0,
                            "cv_fold": fold_idx,
                            "niveau": "fold",
                            "metric": met_name,
                            "is_primary": met_name == "rmse",
                            "value": m[met_name],
                            "std": np.nan,
                            "ci_lower": np.nan,
                            "ci_upper": np.nan,
                            "n_samples": len(va_idx),
                            "train_size": 1.0,
                            "horizon_step": 1,
                            "forecast_origin": origin,
                            "baseline_metric_value": m["baseline_mae"],
                            "config_rank": 1 if mid == MODEL_ID else np.nan,
                            "robustness_variant": "reference",
                            "delta_vs_reference": 0.0,
                            "random_state": SEED,
                            "seed_group": "seed_42",
                            "fit_time_sec": fit_t,
                            "search_time_sec": search_time if mid == MODEL_ID else np.nan,
                            "inference_time_sec": inf_t,
                            "model_size_mb": size_mb,
                            "n_parameters": n_params,
                            "n_trees": n_trees,
                            "hardware": HARDWARE_STR,
                            "n_features": len(features),
                            "fold_file": fold_file,
                            "notes": "scaling=robust; median+missing_indicator" if mid == MODEL_ID else "",
                        }
                    )

            # Aggregated global rows across the 5 folds
            for met_name in METRICS_LIST:
                vals = [fm[met_name] for fm in fold_metrics_list]
                ci_lo, ci_hi = bootstrap_ci(vals)
                long_rows.append(
                    {
                        "model_id": mid,
                        "model_group": spec["model_group"],
                        "model_family": spec["model_family"],
                        "dataset_split": "validation",
                        "cv_scheme": cv_scheme,
                        "cv_purpose": cv_purpose,
                        "cv_repetition": 0,
                        "cv_fold": -1,
                        "niveau": "global",
                        "metric": met_name,
                        "is_primary": met_name == "rmse",
                        "value": float(np.mean(vals)),
                        "std": float(np.std(vals, ddof=1)),
                        "ci_lower": ci_lo,
                        "ci_upper": ci_hi,
                        "n_samples": int(sum(len(va) for _, va in all_folds[protocol])),
                        "train_size": 1.0,
                        "horizon_step": 1,
                        "forecast_origin": "2016-11-25",
                        "baseline_metric_value": float(np.mean([fm["baseline_mae"] for fm in fold_metrics_list])),
                        "config_rank": 1 if mid == MODEL_ID else np.nan,
                        "robustness_variant": "reference",
                        "delta_vs_reference": 0.0,
                        "random_state": SEED,
                        "seed_group": "seed_42",
                        "fit_time_sec": float(np.mean(fit_times)),
                        "search_time_sec": search_time if mid == MODEL_ID else np.nan,
                        "inference_time_sec": float(np.mean(inf_times)),
                        "model_size_mb": float(np.nanmean(sizes_mb)) if np.any(np.isfinite(sizes_mb)) else np.nan,
                        "n_parameters": n_params_last,
                        "n_trees": n_trees_last,
                        "hardware": HARDWARE_STR,
                        "n_features": len(features),
                        "fold_file": fold_file,
                        "notes": "5-fold mean +/- std; 95% bootstrap CI (n=2000)",
                    }
                )

            rmses = [fm["rmse"] for fm in fold_metrics_list]
            maes = [fm["mae"] for fm in fold_metrics_list]
            r2s = [fm["r2"] for fm in fold_metrics_list]
            print(
                f"  {mid:18s} | RMSE={np.mean(rmses):.4f}+/-{np.std(rmses,ddof=1):.4f} | "
                f"MAE={np.mean(maes):.4f} | R2={np.mean(r2s):.4f}"
            )

        pd.concat(protocol_oof, ignore_index=True).to_csv(
            OOF_DIR / f"{protocol}_oof_all_models.csv", index=False
        )

    # Write fresh standardized Results/results.csv
    res_df = pd.DataFrame(long_rows)[RESULTS_SCHEMA_COLS]
    res_df.to_csv(RESULTS_CSV, index=False)

    # Save helper summaries
    wide_df = pd.DataFrame(wide_rows)
    wide_df.to_csv(RESULTS_DIR / "all_models_cv_folds.csv", index=False)

    all_summary = (
        wide_df.groupby(["protocol", "cv_scheme", "model_id", "model_group", "model_family"], sort=False)
        .agg(
            RMSE_mean=("RMSE", "mean"),
            RMSE_std=("RMSE", "std"),
            MAE_mean=("MAE", "mean"),
            MAE_std=("MAE", "std"),
            R2_mean=("R2", "mean"),
            R2_std=("R2", "std"),
            MAPE_mean=("MAPE", "mean"),
            sMAPE_mean=("sMAPE", "mean"),
            NRMSE_mean=("NRMSE", "mean"),
            MASE_mean=("MASE", "mean"),
            fit_time_mean_s=("fit_time_sec", "mean"),
        )
        .reset_index()
    )
    all_summary.to_csv(ALL_MODELS_SUMMARY_FILE, index=False)
    plot_model_comparison(all_summary)

    mlp_df = pd.DataFrame(mlp_fold_rows)
    mlp_df.to_csv(METRICS_FILE, index=False)

    # Detailed MLP summary with bootstrap CIs & optimism gaps
    mlp_sum_rows = []
    for proto in PROTOCOLS:
        sub = mlp_df[mlp_df["protocol"] == proto]
        row = {"protocol": proto, "cv_scheme": CV_SCHEME_MAP[proto][0], "n_folds": len(sub)}
        for col in ["RMSE", "MAE", "R2", "MAPE", "SMAPE", "NRMSE", "MASE", "fit_time_sec", "inference_time_sec", "model_size_mb", "n_parameters", "iterations"]:
            vals = sub[col].dropna().to_numpy()
            lo, hi = bootstrap_ci(vals)
            row[f"{col}_mean"] = float(np.mean(vals))
            row[f"{col}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            row[f"{col}_ci95_lower"] = lo
            row[f"{col}_ci95_upper"] = hi
        row["RMSE_CV_percent"] = 100.0 * row["RMSE_std"] / abs(row["RMSE_mean"])
        mlp_sum_rows.append(row)
    mlp_summary = pd.DataFrame(mlp_sum_rows)
    rm = mlp_summary.set_index("protocol")["RMSE_mean"]
    mlp_summary["optimism_gap_random_minus_temporal"] = np.where(
        mlp_summary["protocol"] == "standard", rm["standard"] - rm["temporal"], np.nan
    )
    mlp_summary["optimism_gap_random_minus_spatial"] = np.where(
        mlp_summary["protocol"] == "standard", rm["standard"] - rm["spatial"], np.nan
    )
    mlp_summary.to_csv(SUMMARY_FILE, index=False)

    end_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
    record_experiment_row(
        model_id=MODEL_ID,
        model_group=MODEL_GROUP,
        description="G14 MLP (RobustScaler + median imputer + Sentinel-5P missing flags), 8 shared features, Optuna-TPE 50 trials, 3 CV schemes",
        pipeline=sample_mlp,
        search_strategy="optuna_tpe",
        n_trials=OPTUNA_TRIALS,
        search_space_id=SEARCH_SPACE_ID,
        fold_file="folds_temporal.json;folds_spatial.json;folds_standard.json",
        start_iso=start_iso,
        end_iso=end_iso,
        notes=f"Best params: {best_params}; total CV wall time={time.perf_counter()-t0:.1f}s",
        overwrite=True,
    )

    print(f"\nSaved standardized {RESULTS_CSV} ({len(res_df)} rows) and {EXPERIMENTS_CSV}.")
    return wide_df, mlp_summary


if __name__ == "__main__":
    run_training()
