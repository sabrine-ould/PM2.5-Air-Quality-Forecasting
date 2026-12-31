"""Part 3 — Comprehensive Explainability & Ranking Stability (Protocol Section 6.7).

Implements ALL requirements of Section 6.7:
- §6.7.1 Mandatory permutation importance on validation folds for ALL 7 models
  (baseline_mean, lasso_pm25, ridge_pm25, extratrees_pm25, hgb_pm25, mlp_default, mlp_pm25)
  across Temporal CV, Spatial CV, and Random Diagnostic CV (N_REPEATS = 10, SEED = 42).
  Reuses saved MLP_G14 fold joblib models to avoid unnecessary Part 2 retraining.
- §6.7.1 Standardized linear coefficients + 95% bootstrap CIs for Lasso & Ridge
  (stored as method='linear_coef' in feature_importance.csv + dedicated summary CSV).
- §6.7.2 Ranking stability using Spearman rho (threshold > 0.80), Top-3 Jaccard, and
  Top-5 Jaccard (threshold > 0.60) across_folds, across_schemes, and across_models
  (including within-group G14 mlp_pm25 vs mlp_default).
- §6.7.3 Local explanations on 5 representative Temporal CV OOF cases:
  Low (<10), Medium (10-25), High (25-50), Extreme (>50 µg/m³), and Worst Error,
  comparing the ACTUAL Top-3 models ranked by Temporal CV RMSE
  (mlp_pm25 #1, extratrees_pm25 #2, hgb_pm25 #3) plus lasso_pm25 (#4 linear ref).
  Reuses Results/oof_predictions/temporal_oof_all_models.csv (zero refit, zero leakage).
- SHAP note: shap is not installed in this environment; per §6.7.1/§6.7.4 SHAP is optional,
  so observed feature values, predictions, errors, and permutation importance are reported
  transparently without causal claims.

Exports exact standardized professor schemas:
- Results/feature_importance.csv (9 columns) + Results/consolidated/feature_importance.csv
- Results/ranking_stability.csv (9 columns) + Results/consolidated/ranking_stability.csv
- Results/explainability/linear_standardized_coefficients.csv
- Results/explainability/ranking_stability_detailed.csv
- Results/explainability/MLP_G14/mlp_local_explanations.csv & Results/local_explanations_top3.csv
- figures/feature_importance_stability.png
- figures/part3_explainability_all_models.png
- figures/part3_local_cases_comparison.png
"""

import json
import shutil
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Lasso, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    CONSOLIDATED_DIR,
    FEATURE_IMPORTANCE_CSV,
    FIGURES_DIR,
    MODEL_GROUP,
    MODEL_ID,
    MODEL_NAME,
    RANKING_STABILITY_CSV,
    RESULTS_DIR,
    SEED,
)
from src.mlp_model import load_best_mlp_params
from src.models import get_models
from src.splits import run_validation
from src.train import prepare_data, select_features


N_REPEATS = 10
OUTPUT = Path(RESULTS_DIR) / "explainability" / MODEL_NAME
EXPLAIN_ROOT = Path(RESULTS_DIR) / "explainability"
MODELS_DIR = Path(RESULTS_DIR) / "models" / MODEL_NAME

IMPORTANCE_FIG = FIGURES_DIR / "feature_importance_stability.png"
ALL_MODELS_FI_FIG = FIGURES_DIR / "part3_explainability_all_models.png"
LOCAL_CASES_FIG = FIGURES_DIR / "part3_local_cases_comparison.png"

FI_SCHEMA_COLS = [
    "model_id", "model_group", "cv_repetition", "cv_fold", "method",
    "is_mandatory", "feature", "importance", "rank",
]
RS_SCHEMA_COLS = [
    "model_group", "model_a", "model_b", "comparison_axis", "spearman_rho",
    "jaccard_top5", "rho_threshold_met", "jaccard_threshold_met", "notes",
]

SCHEME_METHODS = [
    ("temporal", "permutation", True),
    ("spatial", "permutation_spatial", True),
    ("standard", "permutation_random", True),
]


def _perm_for_model(X, y, folds, features, model_id, model_group, builder, proto, method, is_mandatory):
    """Compute 10-repeat permutation importance on each validation fold in parallel."""
    def _one_fold(fold_idx, tr_idx, va_idx):
        saved_path = MODELS_DIR / f"{proto}_fold_{fold_idx + 1}.joblib"
        if model_id == MODEL_ID and saved_path.exists():
            est = joblib.load(saved_path)
        else:
            est = builder()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                est.fit(X.iloc[tr_idx], y.iloc[tr_idx])

        perm = permutation_importance(
            est,
            X.iloc[va_idx],
            y.iloc[va_idx],
            scoring="neg_root_mean_squared_error",
            n_repeats=N_REPEATS,
            random_state=SEED,
            n_jobs=1,
        )
        means = perm.importances_mean
        order = np.argsort(-means, kind="stable")
        ranks = np.empty_like(order)
        ranks[order] = np.arange(1, len(features) + 1)

        out = []
        for i, feat in enumerate(features):
            out.append(
                {
                    "model_id": model_id,
                    "model_group": model_group,
                    "cv_repetition": 0,
                    "cv_fold": fold_idx,
                    "method": method,
                    "is_mandatory": bool(is_mandatory),
                    "feature": feat,
                    "importance": float(means[i]),
                    "rank": int(ranks[i]),
                    "importance_std": float(perm.importances_std[i]),
                    "cv_scheme": "random_diagnostic" if proto == "standard" else proto,
                }
            )
        return out

    nested = Parallel(n_jobs=5)(
        delayed(_one_fold)(fi, tr, va) for fi, (tr, va) in enumerate(folds)
    )
    return [row for sub in nested for row in sub]


def compute_linear_standardized_coefficients(X, y, temporal_folds, features):
    """Section 6.7.1: Standardized coefficients + 95% bootstrap CIs for Lasso & Ridge."""
    fi_rows = []
    summary_rows = []

    linear_specs = [
        ("lasso_pm25", "G1", lambda: Lasso(alpha=0.1, max_iter=5000, random_state=SEED)),
        ("ridge_pm25", "G1", lambda: Ridge(alpha=10.0, random_state=SEED)),
    ]

    for mid, grp, est_fn in linear_specs:
        fold_coefs = []
        for fold_idx, (tr_idx, _) in enumerate(temporal_folds):
            pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", est_fn()),
            ])
            pipe.fit(X.iloc[tr_idx], y.iloc[tr_idx])
            coef = np.asarray(pipe.named_steps["model"].coef_, dtype=float)
            fold_coefs.append(coef)

            abs_coef = np.abs(coef)
            order = np.argsort(-abs_coef, kind="stable")
            ranks = np.empty_like(order)
            ranks[order] = np.arange(1, len(features) + 1)
            for i, feat in enumerate(features):
                fi_rows.append(
                    {
                        "model_id": mid,
                        "model_group": grp,
                        "cv_repetition": 0,
                        "cv_fold": fold_idx,
                        "method": "linear_coef",
                        "is_mandatory": False,
                        "feature": feat,
                        "importance": float(abs_coef[i]),
                        "rank": int(ranks[i]),
                        "importance_std": 0.0,
                        "cv_scheme": "temporal",
                    }
                )

        # Bootstrap 95% CI on standardized development data (500 resamples, SEED=42)
        imp_full = SimpleImputer(strategy="median")
        scl_full = StandardScaler()
        X_std = scl_full.fit_transform(imp_full.fit_transform(X))
        y_arr = y.to_numpy(dtype=float)
        rng = np.random.default_rng(SEED)
        n_boot = 500
        boot_coefs = np.empty((n_boot, len(features)), dtype=float)
        n_obs = len(y_arr)
        for b in range(n_boot):
            idx = rng.integers(0, n_obs, size=n_obs)
            m = est_fn()
            m.fit(X_std[idx], y_arr[idx])
            boot_coefs[b] = m.coef_

        fold_mat = np.vstack(fold_coefs)
        for i, feat in enumerate(features):
            summary_rows.append(
                {
                    "model_id": mid,
                    "model_group": grp,
                    "feature": feat,
                    "mean_std_coef_5fold": float(fold_mat[:, i].mean()),
                    "sd_std_coef_5fold": float(fold_mat[:, i].std(ddof=1)),
                    "abs_mean_coef_5fold": float(np.abs(fold_mat[:, i].mean())),
                    "boot_mean_coef": float(boot_coefs[:, i].mean()),
                    "boot_ci95_low": float(np.percentile(boot_coefs[:, i], 2.5)),
                    "boot_ci95_high": float(np.percentile(boot_coefs[:, i], 97.5)),
                    "n_bootstrap": n_boot,
                }
            )

    summary_df = pd.DataFrame(summary_rows).sort_values(
        ["model_id", "abs_mean_coef_5fold"], ascending=[True, False]
    )
    return fi_rows, summary_df


def _pair_stability(rank_a, rank_b):
    common = list(dict.fromkeys(rank_a + rank_b))
    va = [rank_a.index(f) for f in common]
    vb = [rank_b.index(f) for f in common]
    rho = float(spearmanr(va, vb).statistic)
    t3a, t3b = set(rank_a[:3]), set(rank_b[:3])
    t5a, t5b = set(rank_a[:5]), set(rank_b[:5])
    j3 = len(t3a & t3b) / len(t3a | t3b)
    j5 = len(t5a & t5b) / len(t5a | t5b)
    return rho, j3, j5


def compute_ranking_stability(fi_df, model_groups):
    """Section 6.7.2: Spearman rho, Top-3 Jaccard, Top-5 Jaccard across folds/schemes/models."""
    records = []
    non_baseline = [
        "mlp_pm25", "mlp_default", "extratrees_pm25", "hgb_pm25", "lasso_pm25", "ridge_pm25"
    ]

    # 1. Across folds within each scheme for ALL 6 non-baseline models
    for mid in non_baseline:
        for proto, method_name, _ in SCHEME_METHODS:
            scheme_label = "random_diagnostic" if proto == "standard" else proto
            sub = fi_df[(fi_df["model_id"] == mid) & (fi_df["method"] == method_name)]
            if sub.empty:
                continue
            fold_ranks = {
                int(f): grp.sort_values("importance", ascending=False)["feature"].tolist()
                for f, grp in sub.groupby("cv_fold")
            }
            fids = sorted(fold_ranks.keys())
            rhos, j3s, j5s = [], [], []
            for i in range(len(fids)):
                for j in range(i + 1, len(fids)):
                    rho, j3, j5 = _pair_stability(fold_ranks[fids[i]], fold_ranks[fids[j]])
                    rhos.append(rho)
                    j3s.append(j3)
                    j5s.append(j5)
            mean_rho = float(np.mean(rhos))
            mean_j3 = float(np.mean(j3s))
            mean_j5 = float(np.mean(j5s))
            records.append(
                {
                    "model_group": model_groups.get(mid, MODEL_GROUP),
                    "model_a": f"{mid}_{scheme_label}",
                    "model_b": f"{mid}_{scheme_label}",
                    "comparison_axis": "across_folds",
                    "spearman_rho": mean_rho,
                    "jaccard_top3": mean_j3,
                    "jaccard_top5": mean_j5,
                    "rho_threshold_met": bool(mean_rho > 0.80),
                    "jaccard_threshold_met": bool(mean_j5 > 0.60),
                    "notes": f"Mean across 10 fold pairs ({scheme_label}); top3_jaccard={mean_j3:.3f}",
                }
            )

    # 2. Across validation schemes for top models (mlp_pm25, extratrees_pm25, hgb_pm25, mlp_default)
    for mid in ["mlp_pm25", "extratrees_pm25", "hgb_pm25", "mlp_default"]:
        scheme_agg = {}
        for proto, method_name, _ in SCHEME_METHODS:
            scheme_label = "random_diagnostic" if proto == "standard" else proto
            sub = fi_df[(fi_df["model_id"] == mid) & (fi_df["method"] == method_name)]
            if not sub.empty:
                scheme_agg[scheme_label] = (
                    sub.groupby("feature")["importance"].mean().sort_values(ascending=False).index.tolist()
                )
        s_names = list(scheme_agg.keys())
        for i in range(len(s_names)):
            for j in range(i + 1, len(s_names)):
                rho, j3, j5 = _pair_stability(scheme_agg[s_names[i]], scheme_agg[s_names[j]])
                records.append(
                    {
                        "model_group": model_groups.get(mid, MODEL_GROUP),
                        "model_a": f"{mid}_{s_names[i]}",
                        "model_b": f"{mid}_{s_names[j]}",
                        "comparison_axis": "across_schemes",
                        "spearman_rho": rho,
                        "jaccard_top3": j3,
                        "jaccard_top5": j5,
                        "rho_threshold_met": bool(rho > 0.80),
                        "jaccard_threshold_met": bool(j5 > 0.60),
                        "notes": f"{mid}: {s_names[i]} vs {s_names[j]}; top3_jaccard={j3:.3f}",
                    }
                )

    # 3. Across models on Temporal CV (within-group G14 mlp_pm25 vs mlp_default + cross-family)
    temp_df = fi_df[fi_df["method"] == "permutation"]
    model_agg = {
        mid: grp.groupby("feature")["importance"].mean().sort_values(ascending=False).index.tolist()
        for mid, grp in temp_df.groupby("model_id")
        if mid in non_baseline
    }
    model_pairs = [
        (MODEL_ID, "mlp_default", "Within-group G14 (tuned vs default MLP)"),
        (MODEL_ID, "extratrees_pm25", "Temporal CV #1 (MLP) vs #2 (Extra Trees)"),
        (MODEL_ID, "hgb_pm25", "Temporal CV #1 (MLP) vs #3 (HistGB)"),
        (MODEL_ID, "lasso_pm25", "Temporal CV #1 (MLP) vs #4 (Lasso)"),
        (MODEL_ID, "ridge_pm25", "Temporal CV #1 (MLP) vs #5 (Ridge)"),
        ("extratrees_pm25", "hgb_pm25", "Tree ensembles (Extra Trees vs HistGB)"),
        ("lasso_pm25", "ridge_pm25", "Within-group G1 linear (Lasso vs Ridge)"),
    ]
    for ma, mb, desc in model_pairs:
        if ma in model_agg and mb in model_agg:
            rho, j3, j5 = _pair_stability(model_agg[ma], model_agg[mb])
            records.append(
                {
                    "model_group": model_groups.get(ma, MODEL_GROUP),
                    "model_a": ma,
                    "model_b": mb,
                    "comparison_axis": "across_models",
                    "spearman_rho": rho,
                    "jaccard_top3": j3,
                    "jaccard_top5": j5,
                    "rho_threshold_met": bool(rho > 0.80),
                    "jaccard_threshold_met": bool(j5 > 0.60),
                    "notes": f"{desc}; top3_jaccard={j3:.3f}",
                }
            )

    detailed_df = pd.DataFrame(records)
    return detailed_df[RS_SCHEMA_COLS], detailed_df


def build_local_explanations_from_oof(df, X, y, features):
    """Section 6.7.3: Compare ACTUAL Top-3 Temporal CV models on 5 representative OOF cases.

    Reuses Results/oof_predictions/temporal_oof_all_models.csv directly (zero refit, zero leakage).
    """
    summary = pd.read_csv(RESULTS_DIR / "all_models_cv_summary.csv")
    temp_ranked = summary[summary["protocol"] == "temporal"].sort_values("RMSE_mean")
    top3_ids = temp_ranked["model_id"].iloc[:3].tolist()
    ref_ids = top3_ids + (["lasso_pm25"] if "lasso_pm25" not in top3_ids else [])
    print(f"  Actual Top-3 Temporal CV models for §6.7.3 local cases: {top3_ids}")

    oof_all = pd.read_csv(RESULTS_DIR / "oof_predictions" / "temporal_oof_all_models.csv")
    oof_sub = oof_all[oof_all["model_id"].isin(ref_ids)].copy()

    # Pivot so each (row_index, fold) has predictions from all Top-3 (+ linear ref) models
    piv = oof_sub.pivot_table(
        index=["row_index", "fold", "y_true"],
        columns="model_id",
        values="y_pred",
    ).reset_index()
    piv = piv.rename(columns={"y_true": "observed"})
    for mid in ref_ids:
        piv = piv.rename(columns={mid: f"pred_{mid}"})
        piv[f"signed_err_{mid}"] = piv["observed"] - piv[f"pred_{mid}"]
        piv[f"abs_err_{mid}"] = piv[f"signed_err_{mid}"].abs()

    ridx = piv["row_index"].to_numpy(dtype=int)
    piv["date"] = pd.to_datetime(df.iloc[ridx]["date"]).dt.strftime("%Y-%m-%d").values
    piv["station_id"] = df.iloc[ridx]["id"].values
    piv["sensor_name"] = df.iloc[ridx]["sensor_name"].values

    conds = [
        piv["observed"] < 10.0,
        (piv["observed"] >= 10.0) & (piv["observed"] < 25.0),
        (piv["observed"] >= 25.0) & (piv["observed"] <= 50.0),
        piv["observed"] > 50.0,
    ]
    cats = ["Low (<10)", "Medium (10-25)", "High (25-50)", "Extreme (>50)"]
    piv["regime"] = np.select(conds, cats, default="Other")

    chosen = []
    for cat in cats:
        grp = piv[piv["regime"] == cat]
        if not grp.empty:
            med = grp["observed"].median()
            rep = grp.iloc[(grp["observed"] - med).abs().argmin()].copy()
            rep["case_label"] = cat
            chosen.append(rep)

    worst = piv.loc[piv[f"abs_err_{MODEL_ID}"].idxmax()].copy()
    worst["case_label"] = "Worst Error"
    chosen.append(worst)

    local_df = pd.DataFrame(chosen).reset_index(drop=True)
    feat_vals = X.iloc[local_df["row_index"].to_numpy(dtype=int)][features].reset_index(drop=True)
    local_full = pd.concat([local_df, feat_vals], axis=1)
    return local_full, top3_ids


def plot_explainability_figures(fi_df, rs_detailed, linear_df, local_df, top3_ids):
    """Generate 300 DPI Part 3 explainability figures."""
    # Figure 1: MLP_G14 permutation importance across 3 schemes + stability vs thresholds
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.2))
    mlp_fi = fi_df[fi_df["model_id"] == MODEL_ID]
    scheme_map = [
        ("permutation", "Temporal", "#1D4ED8"),
        ("permutation_spatial", "Spatial", "#059669"),
        ("permutation_random", "Random (Diag.)", "#D97706"),
    ]
    temp_order = (
        mlp_fi[mlp_fi["method"] == "permutation"]
        .groupby("feature")["importance"]
        .mean()
        .sort_values(ascending=True)
        .index.tolist()
    )
    y_pos = np.arange(len(temp_order))
    h = 0.26
    for idx, (meth, label, col) in enumerate(scheme_map):
        sub = mlp_fi[mlp_fi["method"] == meth].groupby("feature")["importance"].agg(["mean", "std"])
        axes[0].barh(
            y_pos + (idx - 1) * h,
            [sub.loc[f, "mean"] for f in temp_order],
            height=h,
            xerr=[sub.loc[f, "std"] for f in temp_order],
            capsize=2.5,
            label=label,
            color=col,
            alpha=0.9,
        )
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(temp_order)
    axes[0].set_xlabel("Permutation Importance (ΔRMSE in µg/m³)")
    axes[0].set_title("G14 MLP Permutation Importance (10 Repeats)")
    axes[0].grid(axis="x", linestyle="--", alpha=0.35)
    axes[0].legend(frameon=True)

    # Right: MLP_G14 stability across folds, schemes, and models (Spearman, Top-5, Top-3)
    mlp_rs = rs_detailed[
        rs_detailed["model_a"].str.startswith(MODEL_ID)
    ]
    stab_agg = mlp_rs.groupby("comparison_axis")[["spearman_rho", "jaccard_top5", "jaccard_top3"]].mean().reindex(
        ["across_folds", "across_schemes", "across_models"]
    )
    x = np.arange(len(stab_agg))
    w = 0.26
    axes[1].bar(x - w, stab_agg["spearman_rho"], w, label="Spearman ρ (thresh 0.80)", color="#1D4ED8")
    axes[1].bar(x, stab_agg["jaccard_top5"], w, label="Top-5 Jaccard (thresh 0.60)", color="#059669")
    axes[1].bar(x + w, stab_agg["jaccard_top3"], w, label="Top-3 Jaccard", color="#D97706")
    axes[1].axhline(0.80, color="#1D4ED8", linestyle="--", linewidth=1.2, alpha=0.75)
    axes[1].axhline(0.60, color="#059669", linestyle=":", linewidth=1.3, alpha=0.85)
    for i, col_name in enumerate(["spearman_rho", "jaccard_top5", "jaccard_top3"]):
        for j, val in enumerate(stab_agg[col_name]):
            axes[1].text(j + (i - 1) * w, val + 0.02, f"{val:.2f}", ha="center", va="bottom", fontsize=8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["Across Folds\n(MLP G14)", "Across Schemes\n(MLP G14)", "Across Models\n(MLP vs Others)"], fontsize=9.2)
    axes[1].set_ylim(0, 1.12)
    axes[1].set_ylabel("Stability Metric")
    axes[1].set_title("Ranking Stability vs. Official §6.7.2 Thresholds")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(frameon=True, fontsize=8.2, loc="upper left")

    plt.suptitle("G14 MLP — Explainability & Explanation Stability (§6.7)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(IMPORTANCE_FIG, dpi=300, bbox_inches="tight")
    plt.close()

    # Figure 2: All 6 non-baseline models permutation importance heatmap + Linear standardized coefs
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2))
    non_base = ["mlp_pm25", "extratrees_pm25", "hgb_pm25", "mlp_default", "lasso_pm25", "ridge_pm25"]
    pretty_m = {
        "mlp_pm25": "MLP G14",
        "extratrees_pm25": "Extra Trees",
        "hgb_pm25": "HistGB",
        "mlp_default": "MLP Def.",
        "lasso_pm25": "Lasso",
        "ridge_pm25": "Ridge",
    }
    temp_perm = fi_df[(fi_df["method"] == "permutation") & (fi_df["model_id"].isin(non_base))]
    feat_order = list(reversed(temp_order))
    mat = (
        temp_perm.groupby(["feature", "model_id"])["importance"]
        .mean()
        .unstack("model_id")
        .reindex(index=feat_order, columns=non_base)
    )
    im = axes[0].imshow(mat.values, cmap="YlGnBu", aspect="auto")
    axes[0].set_xticks(np.arange(len(non_base)))
    axes[0].set_xticklabels([pretty_m[m] for m in non_base], rotation=20, ha="right", fontsize=9)
    axes[0].set_yticks(np.arange(len(feat_order)))
    axes[0].set_yticklabels(feat_order, fontsize=9)
    vmax = float(np.nanmax(mat.values))
    for i in range(len(feat_order)):
        for j in range(len(non_base)):
            val = mat.values[i, j]
            axes[0].text(
                j, i, f"{val:.3f}", ha="center", va="center", fontsize=8,
                color="white" if val > 0.55 * vmax else "#0F172A",
            )
    axes[0].set_title("Temporal CV Permutation Importance Across All 6 Models")
    plt.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04, label="Mean ΔRMSE (µg/m³)")

    # Right panel: Standardized linear coefficients + 95% bootstrap CIs (Lasso & Ridge)
    y_l = np.arange(len(feat_order))
    for idx, (mid, lbl, col) in enumerate([("lasso_pm25", "Lasso (L1)", "#1D4ED8"), ("ridge_pm25", "Ridge (L2)", "#059669")]):
        sub = linear_df[linear_df["model_id"] == mid].set_index("feature").reindex(feat_order)
        vals = sub["boot_mean_coef"].to_numpy()
        lo = np.maximum(0.0, vals - sub["boot_ci95_low"].to_numpy())
        hi = np.maximum(0.0, sub["boot_ci95_high"].to_numpy() - vals)
        axes[1].errorbar(
            vals,
            y_l + (idx - 0.5) * 0.28,
            xerr=[lo, hi],
            fmt="o",
            color=col,
            ecolor=col,
            elinewidth=1.6,
            capsize=3,
            markersize=5.5,
            label=lbl,
        )
    axes[1].axvline(0.0, color="#DC2626", linestyle="--", linewidth=1.2)
    axes[1].set_yticks(y_l)
    axes[1].set_yticklabels(feat_order, fontsize=9)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Standardized Linear Coefficient (µg/m³ per 1 SD, 95% Bootstrap CI)")
    axes[1].set_title("Linear Model Standardized Coefficients (§6.7.1)")
    axes[1].grid(axis="x", linestyle="--", alpha=0.35)
    axes[1].legend(frameon=True, fontsize=8.8)

    plt.suptitle("Part 3 — Cross-Model Global Importance & Standardized Linear Effects (§6.7.1)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(ALL_MODELS_FI_FIG, dpi=300, bbox_inches="tight")
    plt.close()

    # Figure 3: Local Cases Comparison of Actual Top-3 Models
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9))
    norm_cases = local_df[local_df["case_label"] != "Worst Error"].copy()
    x_c = np.arange(len(norm_cases))
    w = 0.20
    axes[0].bar(x_c - 1.5 * w, norm_cases["observed"], w, label="Observed PM2.5", color="#0F172A")
    cols_m = ["#1D4ED8", "#059669", "#D97706"]
    for idx, mid in enumerate(top3_ids):
        axes[0].bar(
            x_c + (idx - 0.5) * w,
            norm_cases[f"pred_{mid}"],
            w,
            label=pretty_m.get(mid, mid),
            color=cols_m[idx],
        )
    axes[0].set_xticks(x_c)
    axes[0].set_xticklabels(norm_cases["case_label"], fontsize=9)
    axes[0].set_ylabel("PM2.5 Concentration (µg/m³)")
    axes[0].set_title("Representative Regimes: Observed vs. Top-3 Predictions")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(frameon=True, fontsize=8.5)

    # Right panel: Absolute errors across all 5 cases (log scale to show Low..Worst clearly)
    x_all = np.arange(len(local_df))
    w2 = 0.25
    for idx, mid in enumerate(top3_ids):
        axes[1].bar(
            x_all + (idx - 1) * w2,
            local_df[f"abs_err_{mid}"],
            w2,
            label=pretty_m.get(mid, mid),
            color=cols_m[idx],
        )
    axes[1].set_yscale("log")
    axes[1].set_xticks(x_all)
    axes[1].set_xticklabels(local_df["case_label"], rotation=12, fontsize=8.8)
    axes[1].set_ylabel("Absolute Prediction Error (µg/m³, log scale)")
    axes[1].set_title("Absolute Errors of Top-3 Models (Including Worst Error)")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(frameon=True, fontsize=8.5)

    plt.suptitle("Part 3 — Local Prediction Case Study: Top-3 Temporal CV Models (§6.7.3)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(LOCAL_CASES_FIG, dpi=300, bbox_inches="tight")
    plt.close()


def run_explainability():
    t0 = time.perf_counter()
    print("\n========== PART 3: EXPLAINABILITY & STABILITY (§6.7) ==========")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    EXPLAIN_ROOT.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    CONSOLIDATED_DIR.mkdir(parents=True, exist_ok=True)

    df, all_folds = run_validation()
    features = select_features(df)
    X, y = prepare_data(df, features)
    best_params = load_best_mlp_params()
    registry = get_models(feature_names=features, mlp_params=best_params, include_tuned=True)
    model_groups = {mid: spec["model_group"] for mid, spec in registry.items()}

    all_fi = []
    # 1) Mandatory permutation importance for ALL 7 models across ALL 3 CV schemes
    for mid, spec in registry.items():
        for proto, meth, mand in SCHEME_METHODS:
            print(f"  Permutation importance: {mid:16s} ({proto})...")
            all_fi.extend(
                _perm_for_model(
                    X, y, all_folds[proto], features, mid, spec["model_group"],
                    spec["builder"], proto, meth, mand,
                )
            )

    # 2) Linear models standardized coefficients + 95% bootstrap CIs (§6.7.1)
    print("  Computing standardized coefficients + 95% bootstrap CIs for Lasso & Ridge...")
    lin_fi_rows, linear_df = compute_linear_standardized_coefficients(
        X, y, all_folds["temporal"], features
    )
    all_fi.extend(lin_fi_rows)
    linear_df.to_csv(EXPLAIN_ROOT / "linear_standardized_coefficients.csv", index=False)

    fi_full_df = pd.DataFrame(all_fi)
    fi_schema_df = fi_full_df[FI_SCHEMA_COLS]
    fi_schema_df.to_csv(FEATURE_IMPORTANCE_CSV, index=False)
    shutil.copy2(FEATURE_IMPORTANCE_CSV, CONSOLIDATED_DIR / "feature_importance.csv")
    fi_full_df.to_csv(OUTPUT / "mlp_permutation_importance_folds.csv", index=False)

    agg_df = (
        fi_full_df[fi_full_df["model_id"] == MODEL_ID]
        .groupby(["method", "feature"], as_index=False)
        .agg(mean_importance=("importance", "mean"), std_importance=("importance", "std"))
        .sort_values(["method", "mean_importance"], ascending=[True, False])
    )
    agg_df.to_csv(OUTPUT / "mlp_feature_importance.csv", index=False)

    # 3) Ranking stability across folds, schemes, and models (§6.7.2)
    rs_schema_df, rs_detailed_df = compute_ranking_stability(fi_full_df, model_groups)
    rs_schema_df.to_csv(RANKING_STABILITY_CSV, index=False)
    shutil.copy2(RANKING_STABILITY_CSV, CONSOLIDATED_DIR / "ranking_stability.csv")
    rs_schema_df.to_csv(OUTPUT / "mlp_ranking_stability.csv", index=False)
    rs_detailed_df.to_csv(EXPLAIN_ROOT / "ranking_stability_detailed.csv", index=False)

    # 4) Local explanations on ACTUAL Top-3 Temporal CV models (§6.7.3)
    local_df, top3_ids = build_local_explanations_from_oof(df, X, y, features)
    local_df.to_csv(OUTPUT / "mlp_local_explanations.csv", index=False)
    local_df.to_csv(RESULTS_DIR / "local_explanations_top3.csv", index=False)

    # 5) Figures
    plot_explainability_figures(fi_full_df, rs_detailed_df, linear_df, local_df, top3_ids)

    with open(OUTPUT / "mlp_explainability_config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_id": MODEL_ID,
                "model_group": MODEL_GROUP,
                "all_models_evaluated": list(registry.keys()),
                "top3_temporal_models": top3_ids,
                "permutation_repeats": N_REPEATS,
                "seed": SEED,
                "shap_used": False,
                "shap_reason": "Optional per §6.7.1/§6.7.4; shap package not installed in workspace environment.",
                "parameters": best_params,
                "features": features,
                "execution_time_sec": float(time.perf_counter() - t0),
            },
            f,
            indent=4,
            default=str,
        )

    print("\nRanking Stability Summary (MLP_G14 rows):")
    print(rs_schema_df[rs_schema_df["model_a"].str.startswith(MODEL_ID)].to_string(index=False))
    print(f"\nSaved {FEATURE_IMPORTANCE_CSV} ({len(fi_schema_df)} rows), {RANKING_STABILITY_CSV} ({len(rs_schema_df)} rows),")
    print(f"      {LOCAL_CASES_FIG.name}, {ALL_MODELS_FI_FIG.name}, {IMPORTANCE_FIG.name} ({time.perf_counter()-t0:.2f}s).")
    return fi_schema_df, rs_schema_df, local_df


if __name__ == "__main__":
    run_explainability()
