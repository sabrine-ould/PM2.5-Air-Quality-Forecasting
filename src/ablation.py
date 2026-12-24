"""G14 MLP - Controlled 3-Axis Ablation Study (Section 8).

Official Protocol Compliance (§8.1 - §8.5):
1. feature_group axis (temporal & spatial CV):
   - remove_AOD
   - remove_NO2_CO_O3
   - remove_meteo
   - add_calendar_wind (supplementary leakage-free test)
   (plus individual leave-one-out diagnostics saved in ablation_detailed.csv)
2. preprocessing axis (temporal CV, evaluated on original PM2.5 µg/m³ scale):
   - without_missing_indicator
   - knn_imputer
   - log1p_target
   - standard_scaler
3. validation_scheme axis:
   - random_diagnostic (optimism gap vs temporal)
   - spatial (generalization gap vs temporal)

Exports standardized Results/ablation.csv (exact 13-column professor schema)
and figures/ablation_barplot.png.
"""

import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.compose import TransformedTargetRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import (
    ABLATION_BARPLOT,
    ABLATION_CSV,
    BATCH_SIZE,
    EARLY_STOPPING,
    MAX_ITER,
    MODEL_GROUP,
    MODEL_ID,
    RESULTS_DIR,
    SEED,
)
from src.mlp_model import build_mlp_model, load_best_mlp_params
from src.splits import run_validation
from src.train import bootstrap_ci, prepare_data, select_features


ABLATION_SCHEMA_COLS = [
    "model_id", "model_group", "ablation_axis", "variant", "cv_scheme",
    "cv_fold", "metric", "value", "delta_vs_full", "delta_ci_lower",
    "delta_ci_upper", "random_state", "notes",
]


def _eval_variant(X, y, folds, features, params, scaler=None, imputer=None, add_ind=None, log1p_target=False):
    def _one_fold(tr_idx, va_idx):
        base_pipe = build_mlp_model(
            hidden_layer_sizes=params["hidden_layer_sizes"],
            activation=params["activation"],
            solver="adam",
            learning_rate_init=params["learning_rate_init"],
            alpha=params["alpha"],
            scaler=scaler or params["scaler"],
            imputer=imputer or params["imputer"],
            add_missing_indicator=params["add_missing_indicator"] if add_ind is None else add_ind,
            feature_names=features,
            early_stopping=EARLY_STOPPING,
            max_iter=MAX_ITER,
            batch_size=BATCH_SIZE,
            random_state=SEED,
        )
        est = (
            TransformedTargetRegressor(regressor=base_pipe, func=np.log1p, inverse_func=np.expm1)
            if log1p_target
            else base_pipe
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            est.fit(X.iloc[tr_idx][features], y.iloc[tr_idx])
        pred = est.predict(X.iloc[va_idx][features])
        if log1p_target:
            pred = np.clip(pred, 0.0, None)
        return (
            float(np.sqrt(mean_squared_error(y.iloc[va_idx], pred))),
            float(mean_absolute_error(y.iloc[va_idx], pred)),
            float(r2_score(y.iloc[va_idx], pred)),
        )

    outs = Parallel(n_jobs=5)(delayed(_one_fold)(tr, va) for tr, va in folds)
    return (
        np.asarray([o[0] for o in outs]),
        np.asarray([o[1] for o in outs]),
        np.asarray([o[2] for o in outs]),
    )


def run_ablation():
    t0 = time.perf_counter()
    print("\n========== G14 MLP - 3-AXIS ABLATION STUDY (§8) ==========")

    df, all_folds = run_validation()
    base_features = select_features(df)
    X_base, y = prepare_data(df, base_features)
    params = load_best_mlp_params()

    # Add strictly leakage-free calendar & wind_speed columns for supplementary test
    X_aug = X_base.copy()
    dates = pd.to_datetime(df["date"])
    X_aug["month_sin"] = np.sin(2.0 * np.pi * dates.dt.month / 12.0)
    X_aug["month_cos"] = np.cos(2.0 * np.pi * dates.dt.month / 12.0)
    X_aug["doy_sin"] = np.sin(2.0 * np.pi * dates.dt.day_of_year / 365.25)
    X_aug["doy_cos"] = np.cos(2.0 * np.pi * dates.dt.day_of_year / 365.25)
    X_aug["wind_speed"] = np.hypot(X_aug["wind_u"], X_aug["wind_v"])

    temporal_folds = all_folds["temporal"]
    spatial_folds = all_folds["spatial"]
    standard_folds = all_folds["standard"]

    # Reference runs (full 8 shared features)
    ref_temp_rmse, ref_temp_mae, ref_temp_r2 = _eval_variant(X_base, y, temporal_folds, base_features, params)
    ref_spat_rmse, ref_spat_mae, ref_spat_r2 = _eval_variant(X_base, y, spatial_folds, base_features, params)
    print(f"  Reference temporal RMSE = {ref_temp_rmse.mean():.4f} +/- {ref_temp_rmse.std(ddof=1):.4f}")
    print(f"  Reference spatial  RMSE = {ref_spat_rmse.mean():.4f} +/- {ref_spat_rmse.std(ddof=1):.4f}")

    schema_rows = []
    summary_rows = []

    def add_records(axis, variant, cv_scheme, rmses, maes, r2s, ref_rmses, note):
        deltas = rmses - ref_rmses
        ci_lo, ci_hi = bootstrap_ci(deltas)
        for fold_idx in range(len(rmses)):
            schema_rows.append(
                {
                    "model_id": MODEL_ID,
                    "model_group": MODEL_GROUP,
                    "ablation_axis": axis,
                    "variant": variant,
                    "cv_scheme": cv_scheme,
                    "cv_fold": fold_idx,
                    "metric": "rmse",
                    "value": float(rmses[fold_idx]),
                    "delta_vs_full": float(deltas[fold_idx]),
                    "delta_ci_lower": ci_lo,
                    "delta_ci_upper": ci_hi,
                    "random_state": SEED,
                    "notes": note,
                }
            )
        # Global summary row (cv_fold = -1)
        schema_rows.append(
            {
                "model_id": MODEL_ID,
                "model_group": MODEL_GROUP,
                "ablation_axis": axis,
                "variant": variant,
                "cv_scheme": cv_scheme,
                "cv_fold": -1,
                "metric": "rmse",
                "value": float(rmses.mean()),
                "delta_vs_full": float(deltas.mean()),
                "delta_ci_lower": ci_lo,
                "delta_ci_upper": ci_hi,
                "random_state": SEED,
                "notes": note,
            }
        )
        summary_rows.append(
            {
                "ablation_axis": axis,
                "variant": variant,
                "cv_scheme": cv_scheme,
                "RMSE_mean": float(rmses.mean()),
                "RMSE_std": float(rmses.std(ddof=1)),
                "MAE_mean": float(maes.mean()),
                "R2_mean": float(r2s.mean()),
                "delta_vs_full": float(deltas.mean()),
                "delta_ci_lower": ci_lo,
                "delta_ci_upper": ci_hi,
                "notes": note,
            }
        )
        print(
            f"  [{axis:17s}] {variant:26s} ({cv_scheme:17s}) | "
            f"RMSE={rmses.mean():.4f} | ΔRMSE={deltas.mean():+.4f} [{ci_lo:+.4f}, {ci_hi:+.4f}]"
        )

    # 1) Feature-group ablation (Temporal + Spatial CV)
    fg_specs = [
        ("remove_AOD", [f for f in base_features if f != "AOD"], "Removed satellite AOD"),
        ("remove_NO2_CO_O3", [f for f in base_features if f not in {"NO2", "CO", "O3"}], "Removed Sentinel-5P gas block"),
        ("remove_meteo", [f for f in base_features if f not in {"temperature_celsius", "pressure_mb", "wind_u", "wind_v"}], "Removed meteorological block"),
        ("add_calendar_wind", base_features + ["month_sin", "month_cos", "doy_sin", "doy_cos", "wind_speed"], "Supplementary leakage-free cyclical calendar + wind speed"),
    ]
    for vname, feats, note in fg_specs:
        r, m, r2 = _eval_variant(X_aug, y, temporal_folds, feats, params)
        add_records("feature_group", vname, "temporal", r, m, r2, ref_temp_rmse, note)
        if vname.startswith("remove_"):
            rs, ms, r2s = _eval_variant(X_aug, y, spatial_folds, feats, params)
            add_records("feature_group", vname, "spatial", rs, ms, r2s, ref_spat_rmse, note)

    # Single-feature LOO diagnostics on temporal CV (kept in summary)
    for feat in base_features:
        if feat == "AOD":
            continue
        feats = [f for f in base_features if f != feat]
        r, m, r2 = _eval_variant(X_base, y, temporal_folds, feats, params)
        add_records("feature_group", f"remove_{feat}", "temporal", r, m, r2, ref_temp_rmse, f"Single-feature LOO: removed {feat}")

    # 2) Preprocessing ablation (§8.3)
    prep_specs = [
        ("without_missing_indicator", dict(add_ind=False), "Median imputation without Sentinel-5P missing flags"),
        ("standard_scaler", dict(scaler="standard"), "StandardScaler instead of RobustScaler"),
        ("knn_imputer", dict(imputer="knn"), "KNNImputer(k=5) instead of median imputer"),
        ("log1p_target", dict(log1p_target=True), "log1p target transform, evaluated on original PM2.5 scale"),
    ]
    for vname, kw, note in prep_specs:
        r, m, r2 = _eval_variant(X_base, y, temporal_folds, base_features, params, **kw)
        add_records("preprocessing", vname, "temporal", r, m, r2, ref_temp_rmse, note)

    # 3) Validation-scheme ablation (§8.4)
    rand_rmse, rand_mae, rand_r2 = _eval_variant(X_base, y, standard_folds, base_features, params)
    add_records("validation_scheme", "random_diagnostic", "random_diagnostic", rand_rmse, rand_mae, rand_r2, ref_temp_rmse, "Optimism gap: random K-Fold RMSE minus temporal RMSE")
    add_records("validation_scheme", "spatial_group_cv", "spatial", ref_spat_rmse, ref_spat_mae, ref_spat_r2, ref_temp_rmse, "Spatial GroupKFold RMSE minus temporal RMSE")

    ablation_df = pd.DataFrame(schema_rows)[ABLATION_SCHEMA_COLS]
    ablation_df.to_csv(ABLATION_CSV, index=False)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(RESULTS_DIR / "ablation_summary.csv", index=False)

    # Plot main temporal ablation impacts (ΔRMSE)
    plot_df = summary_df[
        (summary_df["cv_scheme"] == "temporal")
        | (summary_df["ablation_axis"] == "validation_scheme")
    ].copy()
    plot_df["label"] = plot_df["ablation_axis"].str.replace("_", " ").str.title() + ": " + plot_df["variant"]
    plot_df = plot_df.sort_values("delta_vs_full", ascending=True)

    colors = ["#DC2626" if v > 0 else "#059669" for v in plot_df["delta_vs_full"]]
    plt.figure(figsize=(11.2, 6.8))
    bars = plt.barh(plot_df["label"], plot_df["delta_vs_full"], color=colors, alpha=0.88, edgecolor="black", linewidth=0.5)
    plt.axvline(0.0, color="#111827", linewidth=1.2, linestyle="--")
    for bar, val in zip(bars, plot_df["delta_vs_full"]):
        off = 0.006 if val >= 0 else -0.006
        ha = "left" if val >= 0 else "right"
        plt.text(val + off, bar.get_y() + bar.get_height() / 2, f"{val:+.4f}", va="center", ha=ha, fontsize=8.0)
    plt.xlabel("Mean ΔRMSE vs. Full 8-Feature Reference on Temporal CV (µg/m³; Positive = Worse)")
    plt.ylabel("Ablation Axis & Variant")
    plt.title("G14 MLP — Controlled 3-Axis Ablation Study (§8)")
    plt.grid(axis="x", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(ABLATION_BARPLOT, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"\nSaved standardized {ABLATION_CSV} ({len(ablation_df)} rows) and {ABLATION_BARPLOT} ({time.perf_counter()-t0:.2f}s).")
    return ablation_df, summary_df


if __name__ == "__main__":
    run_ablation()
