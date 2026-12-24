"""G14 - MLP Explainability & Ranking Stability (Section 6.7).

Official Protocol Compliance (§6.7.1 - §6.7.4):
- Mandatory permutation importance on validation folds across temporal, spatial,
  and random_diagnostic schemes (N_REPEATS = 10) for MLP_G14 AND top comparison
  models (ridge_pm25, hgb_pm25) to support across_models ranking stability.
- Ranking stability across_folds, across_schemes, and across_models using
  Spearman rho (threshold > 0.80) and Top-5 Jaccard (threshold > 0.60) + Top-3 Jaccard.
- Local explanations (§6.7.3) comparing the top 3 models on representative days
  with low (<10), medium (10-25), high (25-50), extreme (>50 µg/m³), plus the
  largest prediction error day.

Exports exact standardized professor schemas:
- Results/feature_importance.csv (9 columns)
- Results/ranking_stability.csv (9 columns)
- figures/feature_importance_stability.png
"""

import json
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.exceptions import ConvergenceWarning
from sklearn.inspection import permutation_importance

from src.config import (
    CV_SCHEME_MAP,
    FEATURE_IMPORTANCE_CSV,
    FIGURES_DIR,
    MODEL_GROUP,
    MODEL_ID,
    MODEL_NAME,
    RANKING_STABILITY_CSV,
    RESULTS,
    SEED,
)
from src.mlp_model import load_best_mlp_params
from src.models import get_models
from src.splits import run_validation
from src.train import prepare_data, select_features


N_REPEATS = 10
OUTPUT = Path(RESULTS) / "explainability" / MODEL_NAME
IMPORTANCE_FIG = FIGURES_DIR / "feature_importance_stability.png"

FI_SCHEMA_COLS = [
    "model_id", "model_group", "cv_repetition", "cv_fold", "method",
    "is_mandatory", "feature", "importance", "rank",
]
RS_SCHEMA_COLS = [
    "model_group", "model_a", "model_b", "comparison_axis", "spearman_rho",
    "jaccard_top5", "rho_threshold_met", "jaccard_threshold_met", "notes",
]


def _perm_for_model(X, y, folds, features, model_id, model_group, builder, method, is_mandatory):
    def _one_fold(fold_idx, tr_idx, va_idx):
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
        order = np.argsort(-means)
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
                }
            )
        return out

    nested = Parallel(n_jobs=5)(
        delayed(_one_fold)(fi, tr, va) for fi, (tr, va) in enumerate(folds)
    )
    return [row for sub in nested for row in sub]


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


def compute_ranking_stability(fi_df):
    records = []

    # 1. Across folds within each scheme for MLP_G14
    for method_name, scheme_label in [
        ("permutation", "temporal"),
        ("permutation_spatial", "spatial"),
        ("permutation_random", "random_diagnostic"),
    ]:
        sub = fi_df[(fi_df["model_id"] == MODEL_ID) & (fi_df["method"] == method_name)]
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
        mean_j5 = float(np.mean(j5s))
        records.append(
            {
                "model_group": MODEL_GROUP,
                "model_a": f"{MODEL_ID}_{scheme_label}",
                "model_b": f"{MODEL_ID}_{scheme_label}",
                "comparison_axis": "across_folds",
                "spearman_rho": mean_rho,
                "jaccard_top5": mean_j5,
                "rho_threshold_met": bool(mean_rho > 0.80),
                "jaccard_threshold_met": bool(mean_j5 > 0.60),
                "notes": f"Mean across 10 fold pairs ({scheme_label}); top3_jaccard={np.mean(j3s):.3f}",
            }
        )

    # 2. Across validation schemes for MLP_G14
    scheme_agg = {}
    for method_name, scheme_label in [
        ("permutation", "temporal"),
        ("permutation_spatial", "spatial"),
        ("permutation_random", "random_diagnostic"),
    ]:
        sub = fi_df[(fi_df["model_id"] == MODEL_ID) & (fi_df["method"] == method_name)]
        scheme_agg[scheme_label] = (
            sub.groupby("feature")["importance"].mean().sort_values(ascending=False).index.tolist()
        )
    s_names = list(scheme_agg.keys())
    for i in range(len(s_names)):
        for j in range(i + 1, len(s_names)):
            rho, j3, j5 = _pair_stability(scheme_agg[s_names[i]], scheme_agg[s_names[j]])
            records.append(
                {
                    "model_group": MODEL_GROUP,
                    "model_a": f"{MODEL_ID}_{s_names[i]}",
                    "model_b": f"{MODEL_ID}_{s_names[j]}",
                    "comparison_axis": "across_schemes",
                    "spearman_rho": rho,
                    "jaccard_top5": j5,
                    "rho_threshold_met": bool(rho > 0.80),
                    "jaccard_threshold_met": bool(j5 > 0.60),
                    "notes": f"{s_names[i]} vs {s_names[j]}; top3_jaccard={j3:.3f}",
                }
            )

    # 3. Across models on temporal CV (MLP_G14 vs Lasso, Ridge, HistGB)
    temp_df = fi_df[fi_df["method"] == "permutation"]
    model_agg = {
        mid: grp.groupby("feature")["importance"].mean().sort_values(ascending=False).index.tolist()
        for mid, grp in temp_df.groupby("model_id")
    }
    for other in [m for m in model_agg.keys() if m != MODEL_ID]:
        rho, j3, j5 = _pair_stability(model_agg[MODEL_ID], model_agg[other])
        records.append(
            {
                "model_group": MODEL_GROUP,
                "model_a": MODEL_ID,
                "model_b": other,
                "comparison_axis": "across_models",
                "spearman_rho": rho,
                "jaccard_top5": j5,
                "rho_threshold_met": bool(rho > 0.80),
                "jaccard_threshold_met": bool(j5 > 0.60),
                "notes": f"Temporal CV permutation rank comparison; top3_jaccard={j3:.3f}",
            }
        )

    return pd.DataFrame(records)[RS_SCHEMA_COLS]


def build_local_explanations_top3(df, X, y, temporal_folds, features, registry):
    """Compare the top 3 models on the same 5 representative cases (§6.7.3)."""
    top3_ids = [MODEL_ID, "lasso_pm25", "hgb_pm25"]
    oof_preds = {}

    for mid in top3_ids:
        parts = []
        for fold_idx, (tr_idx, va_idx) in enumerate(temporal_folds, 1):
            est = registry[mid]["builder"]()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                est.fit(X.iloc[tr_idx], y.iloc[tr_idx])
            pred = est.predict(X.iloc[va_idx])
            parts.append(pd.DataFrame({"row_index": va_idx, "fold": fold_idx, f"pred_{mid}": pred}))
        oof_preds[mid] = pd.concat(parts, ignore_index=True)

    merged = oof_preds[MODEL_ID].copy()
    for mid in top3_ids[1:]:
        merged = merged.merge(oof_preds[mid][["row_index", "fold", f"pred_{mid}"]], on=["row_index", "fold"])

    merged["date"] = pd.to_datetime(df.iloc[merged["row_index"]]["date"]).dt.strftime("%Y-%m-%d").values
    merged["station_id"] = df.iloc[merged["row_index"]]["id"].values
    merged["sensor_name"] = df.iloc[merged["row_index"]]["sensor_name"].values
    merged["observed"] = y.iloc[merged["row_index"]].to_numpy()
    for mid in top3_ids:
        merged[f"abs_err_{mid}"] = (merged["observed"] - merged[f"pred_{mid}"]).abs()

    conds = [
        merged["observed"] < 10.0,
        (merged["observed"] >= 10.0) & (merged["observed"] < 25.0),
        (merged["observed"] >= 25.0) & (merged["observed"] <= 50.0),
        merged["observed"] > 50.0,
    ]
    cats = ["Low (<10)", "Medium (10-25)", "High (25-50)", "Extreme (>50)"]
    merged["regime"] = np.select(conds, cats, default="Other")

    chosen = []
    for cat in cats:
        grp = merged[merged["regime"] == cat]
        if not grp.empty:
            med = grp["observed"].median()
            rep = grp.iloc[(grp["observed"] - med).abs().argmin()].copy()
            rep["case_label"] = cat
            chosen.append(rep)
    worst = merged.loc[merged[f"abs_err_{MODEL_ID}"].idxmax()].copy()
    worst["case_label"] = "Worst Error"
    chosen.append(worst)

    local_df = pd.DataFrame(chosen).reset_index(drop=True)
    feat_vals = X.iloc[local_df["row_index"].to_numpy()][features].reset_index(drop=True)
    local_full = pd.concat([local_df, feat_vals], axis=1)
    return local_full, merged


def plot_importance_and_stability(fi_df, rs_df):
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))

    # Left: MLP_G14 permutation importance across 3 schemes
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

    # Right: Ranking stability vs official thresholds (rho > 0.8, Jaccard > 0.6)
    stab_agg = rs_df.groupby("comparison_axis")[["spearman_rho", "jaccard_top5"]].mean().reindex(
        ["across_folds", "across_schemes", "across_models"]
    )
    x = np.arange(len(stab_agg))
    w = 0.34
    axes[1].bar(x - w / 2, stab_agg["spearman_rho"], w, label="Spearman ρ (thresh 0.80)", color="#2563EB")
    axes[1].bar(x + w / 2, stab_agg["jaccard_top5"], w, label="Top-5 Jaccard (thresh 0.60)", color="#10B981")
    axes[1].axhline(0.80, color="#1D4ED8", linestyle="--", linewidth=1.2, alpha=0.7)
    axes[1].axhline(0.60, color="#059669", linestyle=":", linewidth=1.3, alpha=0.8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["Across Folds", "Across Schemes", "Across Models"], fontsize=9.5)
    axes[1].set_ylim(0, 1.08)
    axes[1].set_ylabel("Stability Metric")
    axes[1].set_title("Feature Ranking Stability vs. §6.7.2 Thresholds")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(frameon=True, fontsize=8.5)

    plt.suptitle("G14 MLP — Explainability & Explanation Stability (§6.7)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(IMPORTANCE_FIG, dpi=300, bbox_inches="tight")
    plt.close()


def run_explainability():
    t0 = time.perf_counter()
    print("\n========== G14 MLP - EXPLAINABILITY & STABILITY (§6.7) ==========")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df, all_folds = run_validation()
    features = select_features(df)
    X, y = prepare_data(df, features)
    best_params = load_best_mlp_params()
    registry = get_models(feature_names=features, mlp_params=best_params, include_tuned=True)

    all_fi = []
    # 1) MLP_G14 across all 3 schemes
    for proto, meth, mand in [
        ("temporal", "permutation", True),
        ("spatial", "permutation_spatial", False),
        ("standard", "permutation_random", False),
    ]:
        print(f"  Computing permutation importance: {MODEL_ID} ({proto})...")
        all_fi.extend(
            _perm_for_model(
                X, y, all_folds[proto], features, MODEL_ID, MODEL_GROUP,
                registry[MODEL_ID]["builder"], meth, mand,
            )
        )

    # 2) Comparison models on temporal CV (for across_models stability)
    for other_id in ["lasso_pm25", "ridge_pm25", "hgb_pm25"]:
        print(f"  Computing permutation importance: {other_id} (temporal)...")
        all_fi.extend(
            _perm_for_model(
                X, y, all_folds["temporal"], features, other_id, registry[other_id]["model_group"],
                registry[other_id]["builder"], "permutation", True,
            )
        )

    fi_full_df = pd.DataFrame(all_fi)
    fi_schema_df = fi_full_df[FI_SCHEMA_COLS]
    fi_schema_df.to_csv(FEATURE_IMPORTANCE_CSV, index=False)
    fi_full_df.to_csv(OUTPUT / "mlp_permutation_importance_folds.csv", index=False)

    agg_df = (
        fi_full_df[fi_full_df["model_id"] == MODEL_ID]
        .groupby(["method", "feature"], as_index=False)
        .agg(mean_importance=("importance", "mean"), std_importance=("importance", "std"))
        .sort_values(["method", "mean_importance"], ascending=[True, False])
    )
    agg_df.to_csv(OUTPUT / "mlp_feature_importance.csv", index=False)

    rs_df = compute_ranking_stability(fi_full_df)
    rs_df.to_csv(RANKING_STABILITY_CSV, index=False)
    rs_df.to_csv(OUTPUT / "mlp_ranking_stability.csv", index=False)

    local_df, oof_df = build_local_explanations_top3(
        df, X, y, all_folds["temporal"], features, registry
    )
    local_df.to_csv(OUTPUT / "mlp_local_explanations.csv", index=False)
    oof_df.to_csv(OUTPUT / "mlp_oof_predictions.csv", index=False)

    plot_importance_and_stability(fi_full_df, rs_df)

    with open(OUTPUT / "mlp_explainability_config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_id": MODEL_ID,
                "model_group": MODEL_GROUP,
                "permutation_repeats": N_REPEATS,
                "parameters": best_params,
                "features": features,
                "execution_time_sec": float(time.perf_counter() - t0),
            },
            f,
            indent=4,
            default=str,
        )

    print("\nRanking Stability Summary (§6.7.2):")
    print(rs_df.to_string(index=False))
    print(f"\nSaved {FEATURE_IMPORTANCE_CSV}, {RANKING_STABILITY_CSV}, {IMPORTANCE_FIG} ({time.perf_counter()-t0:.2f}s).")
    return fi_schema_df, rs_df, local_df


if __name__ == "__main__":
    run_explainability()
