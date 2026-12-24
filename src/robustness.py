"""G14 - MLP Robustness Analysis (Section 6.4 & Section 6.5 Step 5).

6.4.1 Partition robustness (Temporal, Spatial, Random diagnostic + optimism gaps)
6.4.2 Training-size sensitivity at exact protocol fractions: 10%, 25%, 50%, 75%, 100%
6.4.3 Spatial generalization (5-fold GroupKFold station-level errors & map)
6.5 Step 5 Hyperparameter neighborhood robustness (one step above/below for Top 3 configs)

Also appends training-size and hyperparameter robustness rows to standardized Results/results.csv.
Final test set is NEVER used.
"""

import ast
import json
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning

from src.config import (
    BATCH_SIZE,
    CV_SCHEME_MAP,
    EARLY_STOPPING,
    FIGURES_DIR,
    MAX_ITER,
    MLP_ALPHA,
    MODEL_FAMILY,
    MODEL_GROUP,
    MODEL_ID,
    MODEL_NAME,
    RESULTS_DIR,
    ROBUSTNESS_PLOT,
    SEED,
    TARGET,
)
from src.mlp_model import MLP_SEARCH_SPACE, build_mlp_model, load_best_mlp_params
from src.splits import run_validation
from src.train import (
    HARDWARE_STR,
    append_standardized_results,
    bootstrap_ci,
    compute_all_metrics,
    get_model_complexity,
    load_search_time,
    prepare_data,
    select_features,
)


TRAINING_SIZES = [0.10, 0.25, 0.50, 0.75, 1.00]
TUNING_DIR = RESULTS_DIR / "tuning" / MODEL_NAME
TUNING_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    "training_size": RESULTS_DIR / "training_size_sensitivity.csv",
    "training_summary": RESULTS_DIR / "training_size_sensitivity_summary.csv",
    "training_figure": FIGURES_DIR / "robustness_training_size.png",
    "robustness_plot": ROBUSTNESS_PLOT,
    "spatial_predictions": RESULTS_DIR / "spatial_generalization_predictions.csv",
    "station_errors": RESULTS_DIR / "spatial_station_errors.csv",
    "station_figure": FIGURES_DIR / "spatial_station_errors.png",
    "hyper_results": TUNING_DIR / "mlp_robustness_fold_results.csv",
    "hyper_summary": TUNING_DIR / "mlp_robustness_summary.csv",
    "top3_comparison": TUNING_DIR / "mlp_robustness_top3_comparison.csv",
    "top3": TUNING_DIR / "mlp_tpe_top3.csv",
    "metadata": TUNING_DIR / "robustness_metadata.json",
}


def _build_mlp(params, features):
    return build_mlp_model(
        hidden_layer_sizes=params["hidden_layer_sizes"],
        activation=params["activation"],
        solver="adam",
        learning_rate_init=params["learning_rate_init"],
        alpha=params.get("alpha", MLP_ALPHA),
        scaler=params.get("scaler", "robust"),
        imputer=params.get("imputer", "median"),
        add_missing_indicator=params.get("add_missing_indicator", True),
        feature_names=features,
        early_stopping=EARLY_STOPPING,
        max_iter=MAX_ITER,
        batch_size=BATCH_SIZE,
        random_state=SEED,
    )


def _fit_predict(X_tr, y_tr, X_va, params, features):
    model = _build_mlp(params, features)
    s = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(X_tr, y_tr)
    fit_t = time.perf_counter() - s
    s = time.perf_counter()
    pred = model.predict(X_va)
    inf_t = time.perf_counter() - s
    return pred, fit_t, inf_t, model


def run_training_size_sensitivity(df, X, y, temporal_splits, params, features):
    print("\n[6.4.2] Training-size sensitivity: 10%, 25%, 50%, 75%, 100%")
    dates = pd.to_datetime(df["date"])
    rows = []
    std_rows = []
    search_t = load_search_time()

    for frac in TRAINING_SIZES:
        def _run_ts_fold(fold_idx, tr_idx, va_idx):
            tr_arr = np.asarray(tr_idx, dtype=int)
            ordered = tr_arr[np.argsort(dates.iloc[tr_arr].to_numpy())]
            n_take = max(50, int(np.ceil(len(ordered) * frac)))
            selected = ordered[-n_take:]
            pred, fit_t, inf_t, model = _fit_predict(
                X.iloc[selected], y.iloc[selected], X.iloc[va_idx], params, features
            )
            m = compute_all_metrics(y.iloc[va_idx], pred, y_train=y.iloc[selected])
            n_params, _ = get_model_complexity(model)
            return fold_idx, len(selected), len(va_idx), str(dates.iloc[va_idx].min().date()), m, fit_t, inf_t, n_params

        fold_outs = Parallel(n_jobs=5)(
            delayed(_run_ts_fold)(fi, tr, va) for fi, (tr, va) in enumerate(temporal_splits)
        )
        fold_rmses, fold_maes, fold_r2s = [], [], []
        for fold_idx, n_sel, n_va, origin_str, m, fit_t, inf_t, n_params in fold_outs:
            fold_rmses.append(m["rmse"])
            fold_maes.append(m["mae"])
            fold_r2s.append(m["r2"])

            rows.append(
                {
                    "fold": fold_idx + 1,
                    "training_fraction": frac,
                    "training_percentage": frac * 100.0,
                    "n_train": n_sel,
                    "n_validation": n_va,
                    "fit_time_sec": fit_t,
                    "RMSE": m["rmse"],
                    "MAE": m["mae"],
                    "R2": m["r2"],
                }
            )
            if frac < 1.0:
                std_rows.append(
                    {
                        "model_id": MODEL_ID,
                        "model_group": MODEL_GROUP,
                        "model_family": MODEL_FAMILY,
                        "dataset_split": "validation",
                        "cv_scheme": "temporal",
                        "cv_purpose": "selection",
                        "cv_repetition": 0,
                        "cv_fold": fold_idx,
                        "niveau": "fold",
                        "metric": "rmse",
                        "is_primary": True,
                        "value": m["rmse"],
                        "n_samples": n_va,
                        "train_size": frac,
                        "horizon_step": 1,
                        "forecast_origin": origin_str,
                        "baseline_metric_value": m["baseline_mae"],
                        "config_rank": 1,
                        "robustness_variant": f"train_size_{int(frac*100)}pct",
                        "random_state": SEED,
                        "seed_group": "seed_42",
                        "fit_time_sec": fit_t,
                        "search_time_sec": search_t,
                        "inference_time_sec": inf_t,
                        "n_parameters": n_params,
                        "hardware": HARDWARE_STR,
                        "n_features": len(features),
                        "fold_file": "folds_temporal.json",
                        "notes": "Section 6.4.2 chronological training-size sensitivity",
                    }
                )
        print(
            f"  {frac*100:5.0f}% | RMSE={np.mean(fold_rmses):.4f}+/-{np.std(fold_rmses,ddof=1):.4f} | "
            f"MAE={np.mean(fold_maes):.4f} | R2={np.mean(fold_r2s):.4f}"
        )

    res_df = pd.DataFrame(rows)
    res_df.to_csv(FILES["training_size"], index=False)

    summary = (
        res_df.groupby(["training_fraction", "training_percentage"])
        .agg(
            RMSE_mean=("RMSE", "mean"),
            RMSE_std=("RMSE", "std"),
            MAE_mean=("MAE", "mean"),
            MAE_std=("MAE", "std"),
            R2_mean=("R2", "mean"),
            fit_time_mean=("fit_time_sec", "mean"),
            n_train_mean=("n_train", "mean"),
        )
        .reset_index()
        .sort_values("training_percentage")
        .reset_index(drop=True)
    )

    summary["improvement_pct_vs_prev"] = np.nan
    for i in range(1, len(summary)):
        prev = summary.loc[i - 1, "RMSE_mean"]
        curr = summary.loc[i, "RMSE_mean"]
        summary.loc[i, "improvement_pct_vs_prev"] = 100.0 * (prev - curr) / prev

    plateau = np.nan
    for i in range(len(summary) - 1):
        subseq = summary.loc[i + 1:, "improvement_pct_vs_prev"].dropna()
        if len(subseq) and (subseq < 5.0).all():
            plateau = float(summary.loc[i, "training_percentage"])
            break
    summary["plateau_at_percent"] = plateau
    summary.to_csv(FILES["training_summary"], index=False)

    # Append global training-size rows to results.csv
    ref_100 = float(summary.loc[summary["training_fraction"] == 1.0, "RMSE_mean"].iloc[0])
    for _, r in summary.iterrows():
        if r["training_fraction"] < 1.0:
            vals = res_df[res_df["training_fraction"] == r["training_fraction"]]["RMSE"].values
            lo, hi = bootstrap_ci(vals)
            std_rows.append(
                {
                    "model_id": MODEL_ID,
                    "model_group": MODEL_GROUP,
                    "model_family": MODEL_FAMILY,
                    "dataset_split": "validation",
                    "cv_scheme": "temporal",
                    "cv_purpose": "selection",
                    "cv_repetition": 0,
                    "cv_fold": -1,
                    "niveau": "global",
                    "metric": "rmse",
                    "is_primary": True,
                    "value": float(r["RMSE_mean"]),
                    "std": float(r["RMSE_std"]),
                    "ci_lower": lo,
                    "ci_upper": hi,
                    "n_samples": int(res_df[res_df["training_fraction"] == r["training_fraction"]]["n_validation"].sum()),
                    "train_size": float(r["training_fraction"]),
                    "horizon_step": 1,
                    "forecast_origin": "2016-11-25",
                    "config_rank": 1,
                    "robustness_variant": f"train_size_{int(r['training_percentage'])}pct",
                    "delta_vs_reference": float(r["RMSE_mean"] - ref_100),
                    "random_state": SEED,
                    "seed_group": "seed_42",
                    "fit_time_sec": float(r["fit_time_mean"]),
                    "hardware": HARDWARE_STR,
                    "n_features": len(features),
                    "fold_file": "folds_temporal.json",
                    "notes": f"plateau_at_percent={plateau}",
                }
            )
    append_standardized_results(std_rows)

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6))
    axes[0].errorbar(
        summary["training_percentage"], summary["RMSE_mean"], yerr=summary["RMSE_std"],
        marker="o", linewidth=2.0, capsize=5, color="#1D4ED8",
    )
    if pd.notna(plateau):
        axes[0].axvline(plateau, color="#DC2626", linestyle="--", linewidth=1.4, label=f"Plateau (<5% gain): {plateau:.0f}%")
        axes[0].legend(frameon=True)
    axes[0].set_xlabel("Chronological Training Set Size (%)")
    axes[0].set_ylabel("Temporal CV RMSE (µg/m³)")
    axes[0].set_title("RMSE vs. Training Set Size (Mean ± SD)")
    axes[0].set_xticks(summary["training_percentage"])
    axes[0].grid(True, linestyle="--", alpha=0.35)

    axes[1].errorbar(
        summary["training_percentage"], summary["MAE_mean"], yerr=summary["MAE_std"],
        marker="s", linewidth=2.0, capsize=5, color="#059669",
    )
    axes[1].set_xlabel("Chronological Training Set Size (%)")
    axes[1].set_ylabel("Temporal CV MAE (µg/m³)")
    axes[1].set_title("MAE vs. Training Set Size (Mean ± SD)")
    axes[1].set_xticks(summary["training_percentage"])
    axes[1].grid(True, linestyle="--", alpha=0.35)

    plt.suptitle("G14 MLP — Training-Size Sensitivity (§6.4.2, Temporal CV)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FILES["training_figure"], dpi=300, bbox_inches="tight")
    plt.savefig(FILES["robustness_plot"], dpi=300, bbox_inches="tight")
    plt.close()

    print(f"  Plateau threshold (<5% RMSE gain): {plateau:.0f}%" if pd.notna(plateau) else "  Plateau: Not reached")
    return res_df, summary


def run_spatial_generalization(df, X, y, spatial_splits, params, features):
    print("\n[6.4.3] Spatial generalization across unseen stations")
    def _run_spat_fold(fold_idx, tr_idx, va_idx):
        pred, _, _, _ = _fit_predict(X.iloc[tr_idx], y.iloc[tr_idx], X.iloc[va_idx], params, features)
        meta = df.iloc[va_idx]
        part = pd.DataFrame(
            {
                "row_index": va_idx,
                "fold": fold_idx,
                "station_id": meta["id"].to_numpy(),
                "sensor_name": meta["sensor_name"].to_numpy(),
                "date": meta["date"].to_numpy(),
                "latitude": meta["latitude"].to_numpy(),
                "longitude": meta["longitude"].to_numpy(),
                "y_true": y.iloc[va_idx].to_numpy(),
                "y_pred": pred,
            }
        )
        part["residual"] = part["y_true"] - part["y_pred"]
        part["absolute_error"] = part["residual"].abs()
        part["squared_error"] = part["residual"] ** 2
        return part

    pred_parts = Parallel(n_jobs=5)(
        delayed(_run_spat_fold)(fi, tr, va) for fi, (tr, va) in enumerate(spatial_splits, 1)
    )

    preds_df = pd.concat(pred_parts, ignore_index=True)
    preds_df.to_csv(FILES["spatial_predictions"], index=False)

    station_errors = (
        preds_df.groupby("station_id")
        .agg(
            sensor_name=("sensor_name", "first"),
            n_observations=("y_true", "size"),
            mean_pm25=("y_true", "mean"),
            MAE=("absolute_error", "mean"),
            MSE=("squared_error", "mean"),
            latitude=("latitude", "mean"),
            longitude=("longitude", "mean"),
        )
        .reset_index()
    )
    station_errors["RMSE"] = np.sqrt(station_errors["MSE"])
    station_errors = station_errors.drop(columns="MSE").sort_values("RMSE", ascending=False)
    station_errors.to_csv(FILES["station_errors"], index=False)

    plt.figure(figsize=(8.8, 5.8))
    sc = plt.scatter(
        station_errors["longitude"],
        station_errors["latitude"],
        c=station_errors["RMSE"],
        s=np.clip(station_errors["n_observations"] / 6.0, 35, 220),
        cmap="viridis_r",
        edgecolors="black",
        linewidths=0.6,
        alpha=0.88,
    )
    plt.colorbar(sc, label="Held-Out Station RMSE (µg/m³)")
    for _, row in station_errors.head(6).iterrows():
        plt.annotate(
            f"{str(row['sensor_name'])[:14]} ({row['RMSE']:.1f})",
            (row["longitude"], row["latitude"]),
            fontsize=7.2,
            xytext=(4, 4),
            textcoords="offset points",
        )
    plt.xlabel("Longitude (°E)")
    plt.ylabel("Latitude (°N)")
    plt.title("G14 MLP — Spatial Generalization Error by Unseen Station (§6.4.3)")
    plt.grid(True, linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(FILES["station_figure"], dpi=300, bbox_inches="tight")
    plt.close()

    print(
        f"  Evaluated {len(station_errors)} stations | "
        f"Median station RMSE={station_errors['RMSE'].median():.3f} | "
        f"Max={station_errors['RMSE'].max():.3f} ({station_errors.iloc[0]['sensor_name']})"
    )
    return preds_df, station_errors


def run_hyperparameter_robustness(X, y, temporal_splits, features):
    print("\n[6.5 Step 5] Hyperparameter neighborhood robustness (Top-3 configs)")
    top3 = pd.read_csv(FILES["top3"]).head(3)
    search = {
        "hidden_layer_sizes": [tuple(x) for x in MLP_SEARCH_SPACE["hidden_layer_sizes"]],
        "learning_rate_init": [float(x) for x in MLP_SEARCH_SPACE["learning_rate_init"]],
        "activation": list(MLP_SEARCH_SPACE["activation"]),
    }

    rows = []
    std_rows = []
    for _, cfg in top3.iterrows():
        rank = int(cfg["rank"])
        base = {
            "hidden_layer_sizes": tuple(ast.literal_eval(cfg["hidden_layer_sizes"])),
            "activation": str(cfg["activation"]),
            "learning_rate_init": float(cfg["learning_rate_init"]),
            "alpha": MLP_ALPHA,
            "scaler": "robust",
            "imputer": "median",
            "add_missing_indicator": True,
        }
        orig_rmse = float(cfg["RMSE_mean"])

        neighbors = []
        for param, opts in search.items():
            cur = base[param]
            idx = opts.index(cur)
            if param == "activation":
                for v in opts:
                    if v != cur:
                        neighbors.append((param, "hp_alt", v))
            else:
                if idx > 0:
                    neighbors.append((param, "hp_down", opts[idx - 1]))
                if idx < len(opts) - 1:
                    neighbors.append((param, "hp_up", opts[idx + 1]))

        for param, direction, val in neighbors:
            mod = {**base, param: val}

            def _run_hp_fold(fold_idx, tr_idx, va_idx):
                pred, fit_t, _, _ = _fit_predict(
                    X.iloc[tr_idx], y.iloc[tr_idx], X.iloc[va_idx], mod, features
                )
                m = compute_all_metrics(y.iloc[va_idx], pred, y_train=y.iloc[tr_idx])
                return fold_idx, fit_t, m

            hp_outs = Parallel(n_jobs=5)(
                delayed(_run_hp_fold)(fi, tr, va) for fi, (tr, va) in enumerate(temporal_splits)
            )
            fold_rmses = []
            for fold_idx, fit_t, m in hp_outs:
                fold_rmses.append(m["rmse"])
                rows.append(
                    {
                        "base_rank": rank,
                        "changed_parameter": param,
                        "direction": direction,
                        "tested_value": str(val),
                        "hidden_layer_sizes": str(mod["hidden_layer_sizes"]),
                        "activation": mod["activation"],
                        "learning_rate_init": mod["learning_rate_init"],
                        "fold": fold_idx + 1,
                        "RMSE": m["rmse"],
                        "MAE": m["mae"],
                        "R2": m["r2"],
                        "fit_time_sec": fit_t,
                    }
                )
            mean_r = float(np.mean(fold_rmses))
            delta_r = mean_r - orig_rmse
            lo, hi = bootstrap_ci(fold_rmses)
            std_rows.append(
                {
                    "model_id": MODEL_ID,
                    "model_group": MODEL_GROUP,
                    "model_family": MODEL_FAMILY,
                    "dataset_split": "validation",
                    "cv_scheme": "temporal",
                    "cv_purpose": "selection",
                    "cv_repetition": 0,
                    "cv_fold": -1,
                    "niveau": "global",
                    "metric": "rmse",
                    "is_primary": True,
                    "value": mean_r,
                    "std": float(np.std(fold_rmses, ddof=1)),
                    "ci_lower": lo,
                    "ci_upper": hi,
                    "n_samples": int(sum(len(va) for _, va in temporal_splits)),
                    "train_size": 1.0,
                    "horizon_step": 1,
                    "config_rank": rank,
                    "robustness_variant": f"{direction}_{param}",
                    "delta_vs_reference": delta_r,
                    "random_state": SEED,
                    "seed_group": "seed_42",
                    "hardware": HARDWARE_STR,
                    "n_features": len(features),
                    "fold_file": "folds_temporal.json",
                    "notes": f"Top-{rank} perturbed {param}={val}",
                }
            )
            print(f"  Top-{rank} | {param:18s} {direction:7s} -> {str(val):10s} | RMSE={mean_r:.4f} (Δ={delta_r:+.4f})")

    append_standardized_results(std_rows)

    res_df = pd.DataFrame(rows)
    res_df.to_csv(FILES["hyper_results"], index=False)

    summary = (
        res_df.groupby(
            ["base_rank", "changed_parameter", "direction", "tested_value", "hidden_layer_sizes", "activation", "learning_rate_init"]
        )
        .agg(RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", "std"), MAE_mean=("MAE", "mean"), R2_mean=("R2", "mean"))
        .reset_index()
    )
    summary.to_csv(FILES["hyper_summary"], index=False)

    orig_df = pd.DataFrame(
        [
            {
                "base_rank": int(r["rank"]),
                "changed_parameter": "none",
                "direction": "reference",
                "tested_value": f"{r['hidden_layer_sizes']},{r['activation']},{r['learning_rate_init']}",
                "RMSE_mean": float(r["RMSE_mean"]),
                "RMSE_std": float(r["RMSE_std"]),
            }
            for _, r in top3.iterrows()
        ]
    )
    comp = pd.concat(
        [orig_df, summary[["base_rank", "changed_parameter", "direction", "tested_value", "RMSE_mean", "RMSE_std"]]],
        ignore_index=True,
    ).sort_values(["base_rank", "RMSE_mean"])
    comp.to_csv(FILES["top3_comparison"], index=False)
    return res_df, summary, comp


def run_robustness_test():
    t0 = time.perf_counter()
    print("\n========== G14 MLP - ROBUSTNESS ANALYSIS (§6.4 & §6.5) ==========")
    df, all_folds = run_validation()
    features = select_features(df)
    X, y = prepare_data(df, features)
    best_params = load_best_mlp_params()

    _, ts_summary = run_training_size_sensitivity(df, X, y, all_folds["temporal"], best_params, features)
    _, station_errors = run_spatial_generalization(df, X, y, all_folds["spatial"], best_params, features)
    _, _, top3_comp = run_hyperparameter_robustness(X, y, all_folds["temporal"], features)

    with open(FILES["metadata"], "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_id": MODEL_ID,
                "best_parameters": best_params,
                "training_sizes": TRAINING_SIZES,
                "plateau_at_percent": float(ts_summary["plateau_at_percent"].iloc[0]) if pd.notna(ts_summary["plateau_at_percent"].iloc[0]) else None,
                "final_test_used": False,
                "execution_time_sec": float(time.perf_counter() - t0),
            },
            f,
            indent=4,
            default=str,
        )
    print(f"\nRobustness analysis completed in {time.perf_counter() - t0:.2f}s.")
    return ts_summary, station_errors, top3_comp


if __name__ == "__main__":
    run_robustness_test()
