"""Part 3 — Rigorous Statistical Testing & Optimism Gap Analysis (Protocol Section 7).

Reuses validated fold-level CV metrics from Part 2 (`Results/all_models_cv_folds.csv`)
and the saved final MLP model (`Results/models/MLP_G14/mlp_final_model.pkl`) without
rerunning Part 1 or Part 2 hyperparameter search/CV training.

Implements Section 7 exactly:
- Paired Wilcoxon signed-rank tests on identical fold-level errors within each CV scheme
  (Temporal CV, Spatial CV, Random Diagnostic CV)
- Holm-Bonferroni multiple-testing correction (alpha = 0.05) per (comparison_type, scheme, metric)
- Bootstrap 95% confidence intervals for mean performance differences (n = 2,000, SEED = 42)
- Paired sign-flip permutation tests (10,000 permutations, SEED = 42)
- Effect sizes: Wilcoxon r (signed |z|/sqrt(N)) and Cohen's d
- Optimism gaps (Random CV RMSE - Temporal CV RMSE; Random CV RMSE - Spatial CV RMSE)
  for ALL 7 models evaluated in the project
- Independent 2025-2026 future test paired Wilcoxon & 10,000-permutation tests on both
  paired absolute errors (MAE) and paired squared errors (MSE/RMSE), strictly without leakage
- Explicit documentation of low statistical power with n = 5 CV folds (minimum two-sided
  Wilcoxon/exact sign-flip p-value = 2/32 = 0.0625)

Outputs:
- Results/comparisons.csv (exact 30-column official professor schema)
- Results/consolidated/comparisons.csv (synchronized mirror)
- Results/statistical_tests_summary.csv (clean summary of all tests & optimism gaps)
- figures/part3_statistical_comparisons.png
- figures/part3_future_test_wilcoxon.png
"""

from itertools import combinations
import shutil
import time
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm, wilcoxon
from sklearn.exceptions import ConvergenceWarning

from src.config import (
    BINOME_ID,
    BOOTSTRAP_N,
    COMPARISONS_CSV,
    CONSOLIDATED_DIR,
    FIGURES_DIR,
    MODEL_GROUP,
    MODEL_ID,
    MODEL_NAME,
    N_PERMUTATIONS,
    RESULTS_DIR,
    SEED,
    SHARED_DATASET_PATH,
    TARGET,
    TEST_START,
)
from src.mlp_model import load_best_mlp_params
from src.models import get_models
from src.train import prepare_data, select_features


COMPARISONS_SCHEMA_COLS = [
    "model_id", "model_group", "comparison_id", "binome_id", "model_a",
    "model_b", "metric", "is_primary_metric", "comparison_type", "horizon_step",
    "train_size", "mean_a", "mean_b", "delta", "delta_ci_lower", "delta_ci_upper",
    "effect_size_type", "effect_size", "p_value", "p_value_corrected",
    "correction_method", "test_used", "n_permutations", "bootstrap_n",
    "significant", "practically_relevant", "practically_relevant_threshold",
    "is_baseline_comparison", "plateau_reached", "notes",
]

STAT_FIG_CV = FIGURES_DIR / "part3_statistical_comparisons.png"
STAT_FIG_TEST = FIGURES_DIR / "part3_future_test_wilcoxon.png"
STAT_SUMMARY_CSV = RESULTS_DIR / "statistical_tests_summary.csv"
FINAL_MODEL_FILE = RESULTS_DIR / "models" / MODEL_NAME / "mlp_final_model.pkl"


def bootstrap_diff_ci(a, b, n_bootstrap=BOOTSTRAP_N, seed=SEED):
    """Percentile 95% bootstrap CI for mean(a - b) on paired observations."""
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(diff)
    rng = np.random.default_rng(seed)
    # Chunked for large n (e.g., n = 9,221 future test) to stay memory-efficient
    if n <= 100:
        idx = rng.integers(0, n, size=(n_bootstrap, n))
        means = diff[idx].mean(axis=1)
    else:
        means = np.empty(n_bootstrap, dtype=float)
        batch = 200
        for start in range(0, n_bootstrap, batch):
            k = min(batch, n_bootstrap - start)
            idx = rng.integers(0, n, size=(k, n))
            means[start : start + k] = diff[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def bootstrap_unpaired_diff_ci(a, b, n_bootstrap=BOOTSTRAP_N, seed=SEED):
    """Percentile 95% bootstrap CI for mean(a) - mean(b) across unmatched fold sets."""
    arr_a = np.asarray(a, dtype=float)
    arr_b = np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    ia = rng.integers(0, len(arr_a), size=(n_bootstrap, len(arr_a)))
    ib = rng.integers(0, len(arr_b), size=(n_bootstrap, len(arr_b)))
    diffs = arr_a[ia].mean(axis=1) - arr_b[ib].mean(axis=1)
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def paired_permutation_pvalue(a, b, n_permutations=N_PERMUTATIONS, seed=SEED):
    """Two-sided paired sign-flip permutation test (10,000 permutations, SEED=42)."""
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if np.allclose(diff, 0.0):
        return 1.0
    obs = abs(float(np.mean(diff)))
    n = len(diff)
    rng = np.random.default_rng(seed)
    if n <= 100:
        signs = rng.choice([-1.0, 1.0], size=(n_permutations, n))
        perm_means = np.abs((signs * diff).mean(axis=1))
        exceed = int(np.sum(perm_means >= obs - 1e-15))
    else:
        exceed = 0
        batch = 500
        for start in range(0, n_permutations, batch):
            k = min(batch, n_permutations - start)
            signs = rng.choice([-1.0, 1.0], size=(k, n))
            perm_means = np.abs((signs @ diff) / n)
            exceed += int(np.sum(perm_means >= obs - 1e-15))
    return float((exceed + 1) / (n_permutations + 1))


def wilcoxon_and_r(a, b):
    """Two-sided paired Wilcoxon signed-rank test + signed effect size r = sign * |z|/sqrt(N)."""
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if np.allclose(diff, 0.0):
        return 1.0, 0.0
    _, p_val = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    p_clip = float(np.clip(p_val, 1e-300, 1.0))
    z_abs = float(norm.isf(p_clip / 2.0))
    r_val = float(min(1.0, z_abs / np.sqrt(len(diff))))
    sign = -1.0 if float(np.mean(diff)) < 0 else 1.0
    return float(p_val), float(sign * r_val)


def cohens_d_paired(a, b):
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    sd = float(np.std(diff, ddof=1))
    return float(np.mean(diff) / sd) if sd > 0 else 0.0


def holm_bonferroni(p_values):
    """Step-down Holm-Bonferroni correction preserving input order."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(p[idx]) * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def load_dev_and_future_test():
    df = pd.read_csv(SHARED_DATASET_PATH)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df.dropna(subset=["date", "set", TARGET]).copy()
    df["set"] = df["set"].astype(str).str.strip().str.lower()
    df = df.sort_values("date", kind="stable").reset_index(drop=True)
    dev = df[df["set"].isin(["training", "validation"])].copy()
    test = df[df["set"] == "test"].copy()
    if dev["date"].max() >= pd.Timestamp(TEST_START) or test["date"].min() < pd.Timestamp(TEST_START):
        raise ValueError("Temporal boundary violation between development and future test.")
    return dev, test


def get_future_test_predictions():
    """Load saved MLP future test predictions & compute predictions for the 6 fast baselines."""
    dev, test = load_dev_and_future_test()
    features = select_features(dev)
    X_train, y_train = prepare_data(dev, features)
    X_test, y_test = prepare_data(test, features)

    best_params = load_best_mlp_params()
    registry = get_models(feature_names=features, mlp_params=best_params, include_tuned=True)
    test_preds = {}

    for mid, spec in registry.items():
        if mid == MODEL_ID and FINAL_MODEL_FILE.exists():
            est = joblib.load(FINAL_MODEL_FILE)
            test_preds[mid] = est.predict(X_test)
        else:
            est = spec["builder"]()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                est.fit(X_train, y_train)
            test_preds[mid] = est.predict(X_test)

    return float(y_train.mean()), y_test.to_numpy(dtype=float), test_preds


def run_statistical_tests():
    """Execute full Section 7 statistical testing suite and save standardized outputs."""
    t0 = time.perf_counter()
    print("\n========== PART 3: STATISTICAL TESTING & OPTIMISM GAPS (§7) ==========")
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    CONSOLIDATED_DIR.mkdir(parents=True, exist_ok=True)

    folds_df = pd.read_csv(RESULTS_DIR / "all_models_cv_folds.csv")
    ts_sum_path = RESULTS_DIR / "training_size_sensitivity_summary.csv"
    plateau_reached = False
    if ts_sum_path.exists():
        ts_df = pd.read_csv(ts_sum_path)
        plateau_reached = bool(pd.notna(ts_df["plateau_at_percent"].iloc[0]))

    dev_y_mean, y_test, test_preds = get_future_test_predictions()
    rel_thresh = 0.05
    abs_thresh = rel_thresh * dev_y_mean  # 5% of development mean PM2.5

    rows = []
    cid = 1

    model_order = [
        "mlp_pm25",
        "extratrees_pm25",
        "hgb_pm25",
        "lasso_pm25",
        "ridge_pm25",
        "mlp_default",
        "baseline_mean",
    ]
    model_groups = (
        folds_df.drop_duplicates("model_id").set_index("model_id")["model_group"].to_dict()
    )

    # ------------------------------------------------------------------
    # 1) Fold-level paired comparisons across Temporal, Spatial, Random CV
    #    - All 21 model pairs on primary metric (RMSE)
    #    - Assigned model (mlp_pm25) vs all 6 models on MAE, R2, MASE
    #    Both paired_wilcoxon AND explicit 10,000-permutation rows!
    # ------------------------------------------------------------------
    scheme_specs = [
        ("temporal", "temporal"),
        ("spatial", "spatial"),
        ("standard", "random_diagnostic"),
    ]
    for proto, scheme_name in scheme_specs:
        sub = folds_df[folds_df["protocol"] == proto]

        # All 21 pairs for RMSE (primary), plus mlp_pm25 vs all 6 for MAE, R2, MASE
        pair_metric_jobs = []
        for ma, mb in combinations(model_order, 2):
            pair_metric_jobs.append((ma, mb, "RMSE", "rmse"))
        for mb in model_order[1:]:
            for mc, ml in [("MAE", "mae"), ("R2", "r2"), ("MASE", "mase")]:
                pair_metric_jobs.append((MODEL_ID, mb, mc, ml))

        for ma, mb, met_col, met_low in pair_metric_jobs:
            a = sub[sub["model_id"] == ma].sort_values("fold")[met_col].to_numpy(dtype=float)
            b = sub[sub["model_id"] == mb].sort_values("fold")[met_col].to_numpy(dtype=float)
            if len(a) != 5 or len(b) != 5:
                raise ValueError(f"Expected 5 folds for {ma} vs {mb} on {scheme_name}")

            delta = float(np.mean(a) - np.mean(b))
            ci_lo, ci_hi = bootstrap_diff_ci(a, b, n_bootstrap=BOOTSTRAP_N, seed=SEED)
            p_w, r_w = wilcoxon_and_r(a, b)
            p_perm = paired_permutation_pvalue(a, b, n_permutations=N_PERMUTATIONS, seed=SEED)
            d_val = cohens_d_paired(a, b)
            prac = (
                bool(abs(delta) >= abs_thresh)
                if met_low in {"rmse", "mae"}
                else bool(abs(delta) >= 0.05)
            )
            is_base = (ma == "baseline_mean") or (mb == "baseline_mean")
            is_mlp_pair = (ma == MODEL_ID) or (mb == MODEL_ID)
            family_tag = f"{scheme_name}_{met_low}_{'allpairs' if met_low == 'rmse' else 'mlp_vs_all'}"

            # Row A: Primary Paired Wilcoxon
            rows.append(
                {
                    "model_id": MODEL_ID if is_mlp_pair else ma,
                    "model_group": MODEL_GROUP if is_mlp_pair else model_groups.get(ma, "G14"),
                    "comparison_id": f"W.{scheme_name[:4]}.{cid:03d}",
                    "binome_id": BINOME_ID,
                    "model_a": ma,
                    "model_b": mb,
                    "metric": met_low,
                    "is_primary_metric": met_low == "rmse",
                    "comparison_type": "paired_wilcoxon",
                    "horizon_step": 1,
                    "train_size": 1.0,
                    "mean_a": float(np.mean(a)),
                    "mean_b": float(np.mean(b)),
                    "delta": delta,
                    "delta_ci_lower": ci_lo,
                    "delta_ci_upper": ci_hi,
                    "effect_size_type": "wilcoxon_r",
                    "effect_size": r_w,
                    "p_value": p_w,
                    "p_value_corrected": np.nan,
                    "correction_method": "holm",
                    "test_used": "wilcoxon",
                    "n_permutations": N_PERMUTATIONS,
                    "bootstrap_n": BOOTSTRAP_N,
                    "significant": False,
                    "practically_relevant": prac,
                    "practically_relevant_threshold": rel_thresh,
                    "is_baseline_comparison": is_base,
                    "plateau_reached": plateau_reached,
                    "notes": (
                        f"scheme={scheme_name}; n=5 folds (min 2-sided p=0.0625 -> low power); "
                        f"cohens_d={d_val:.3f}; perm_p={p_perm:.4f}"
                    ),
                    "_corr_family": f"wilcoxon_{family_tag}",
                }
            )
            cid += 1

            # Row B: Complementary Paired Permutation Test (10,000 permutations) for MLP comparisons
            if is_mlp_pair:
                rows.append(
                    {
                        "model_id": MODEL_ID,
                        "model_group": MODEL_GROUP,
                        "comparison_id": f"P.{scheme_name[:4]}.{cid:03d}",
                        "binome_id": BINOME_ID,
                        "model_a": ma,
                        "model_b": mb,
                        "metric": met_low,
                        "is_primary_metric": met_low == "rmse",
                        "comparison_type": "permutation",
                        "horizon_step": 1,
                        "train_size": 1.0,
                        "mean_a": float(np.mean(a)),
                        "mean_b": float(np.mean(b)),
                        "delta": delta,
                        "delta_ci_lower": ci_lo,
                        "delta_ci_upper": ci_hi,
                        "effect_size_type": "cohens_d",
                        "effect_size": d_val,
                        "p_value": p_perm,
                        "p_value_corrected": np.nan,
                        "correction_method": "holm",
                        "test_used": "permutation",
                        "n_permutations": N_PERMUTATIONS,
                        "bootstrap_n": BOOTSTRAP_N,
                        "significant": False,
                        "practically_relevant": prac,
                        "practically_relevant_threshold": rel_thresh,
                        "is_baseline_comparison": is_base,
                        "plateau_reached": plateau_reached,
                        "notes": (
                            f"scheme={scheme_name}; 10000 sign-flip permutations on n=5 folds "
                            f"(2^5=32 exact states; min p=0.0625)"
                        ),
                        "_corr_family": f"perm_{scheme_name}_{met_low}",
                    }
                )
                cid += 1

    # ------------------------------------------------------------------
    # 2) Independent Future Test (2025-2026, n = 9,221) paired Wilcoxon +
    #    10,000-permutation tests on both MAE (abs error) & RMSE (sq error)
    # ------------------------------------------------------------------
    ref_ae = np.abs(y_test - test_preds[MODEL_ID])
    ref_se = (y_test - test_preds[MODEL_ID]) ** 2
    for other in model_order[1:]:
        oth_ae = np.abs(y_test - test_preds[other])
        oth_se = (y_test - test_preds[other]) ** 2
        is_base = other == "baseline_mean"

        for met_low, ref_err, oth_err, err_label in [
            ("rmse", ref_se, oth_se, "paired squared error (MSE -> RMSE order)"),
            ("mae", ref_ae, oth_ae, "paired absolute error (MAE)"),
        ]:
            if met_low == "rmse":
                mean_a = float(np.sqrt(np.mean(ref_err)))
                mean_b = float(np.sqrt(np.mean(oth_err)))
                delta = mean_a - mean_b
                # Bootstrap CI on RMSE difference directly
                rng = np.random.default_rng(SEED)
                n_t = len(ref_err)
                b_diffs = np.empty(BOOTSTRAP_N, dtype=float)
                for b_start in range(0, BOOTSTRAP_N, 200):
                    k = min(200, BOOTSTRAP_N - b_start)
                    idx = rng.integers(0, n_t, size=(k, n_t))
                    b_diffs[b_start : b_start + k] = (
                        np.sqrt(ref_err[idx].mean(axis=1)) - np.sqrt(oth_err[idx].mean(axis=1))
                    )
                ci_lo, ci_hi = float(np.percentile(b_diffs, 2.5)), float(np.percentile(b_diffs, 97.5))
            else:
                mean_a = float(np.mean(ref_err))
                mean_b = float(np.mean(oth_err))
                delta = mean_a - mean_b
                ci_lo, ci_hi = bootstrap_diff_ci(ref_err, oth_err, n_bootstrap=BOOTSTRAP_N, seed=SEED)

            p_w, r_w = wilcoxon_and_r(ref_err, oth_err)
            p_perm = paired_permutation_pvalue(ref_err, oth_err, n_permutations=N_PERMUTATIONS, seed=SEED)
            prac = bool(abs(delta) >= abs_thresh)

            rows.append(
                {
                    "model_id": MODEL_ID,
                    "model_group": MODEL_GROUP,
                    "comparison_id": f"W.test.{cid:03d}",
                    "binome_id": BINOME_ID,
                    "model_a": MODEL_ID,
                    "model_b": other,
                    "metric": met_low,
                    "is_primary_metric": met_low == "rmse",
                    "comparison_type": "paired_wilcoxon",
                    "horizon_step": 1,
                    "train_size": 1.0,
                    "mean_a": mean_a,
                    "mean_b": mean_b,
                    "delta": delta,
                    "delta_ci_lower": ci_lo,
                    "delta_ci_upper": ci_hi,
                    "effect_size_type": "wilcoxon_r",
                    "effect_size": r_w,
                    "p_value": p_w,
                    "p_value_corrected": np.nan,
                    "correction_method": "holm",
                    "test_used": "wilcoxon",
                    "n_permutations": N_PERMUTATIONS,
                    "bootstrap_n": BOOTSTRAP_N,
                    "significant": False,
                    "practically_relevant": prac,
                    "practically_relevant_threshold": rel_thresh,
                    "is_baseline_comparison": is_base,
                    "plateau_reached": plateau_reached,
                    "notes": f"future_test_2025_2026 (n={len(y_test)}); {err_label}; perm_p={p_perm:.5f}",
                    "_corr_family": f"wilcoxon_future_test_{met_low}",
                }
            )
            cid += 1

            rows.append(
                {
                    "model_id": MODEL_ID,
                    "model_group": MODEL_GROUP,
                    "comparison_id": f"P.test.{cid:03d}",
                    "binome_id": BINOME_ID,
                    "model_a": MODEL_ID,
                    "model_b": other,
                    "metric": met_low,
                    "is_primary_metric": met_low == "rmse",
                    "comparison_type": "permutation",
                    "horizon_step": 1,
                    "train_size": 1.0,
                    "mean_a": mean_a,
                    "mean_b": mean_b,
                    "delta": delta,
                    "delta_ci_lower": ci_lo,
                    "delta_ci_upper": ci_hi,
                    "effect_size_type": "cohens_d",
                    "effect_size": cohens_d_paired(ref_err, oth_err),
                    "p_value": p_perm,
                    "p_value_corrected": np.nan,
                    "correction_method": "holm",
                    "test_used": "permutation",
                    "n_permutations": N_PERMUTATIONS,
                    "bootstrap_n": BOOTSTRAP_N,
                    "significant": False,
                    "practically_relevant": prac,
                    "practically_relevant_threshold": rel_thresh,
                    "is_baseline_comparison": is_base,
                    "plateau_reached": plateau_reached,
                    "notes": f"future_test_2025_2026 (n={len(y_test)}); 10000 sign-flip permutations on {err_label}",
                    "_corr_family": f"perm_future_test_{met_low}",
                }
            )
            cid += 1

    # ------------------------------------------------------------------
    # 3) Optimism gaps (§6.4.1 & §7.2) for ALL 7 models
    #    Random CV RMSE - Temporal CV RMSE & Random CV RMSE - Spatial CV RMSE
    # ------------------------------------------------------------------
    for mid in model_order:
        m_temp = folds_df[(folds_df["model_id"] == mid) & (folds_df["protocol"] == "temporal")]["RMSE"].to_numpy(dtype=float)
        m_spat = folds_df[(folds_df["model_id"] == mid) & (folds_df["protocol"] == "spatial")]["RMSE"].to_numpy(dtype=float)
        m_rand = folds_df[(folds_df["model_id"] == mid) & (folds_df["protocol"] == "standard")]["RMSE"].to_numpy(dtype=float)

        for gap_type, other_arr, label in [
            ("optimism_gap_temporal", m_temp, "random_diagnostic minus temporal RMSE"),
            ("optimism_gap_spatial", m_spat, "random_diagnostic minus spatial RMSE"),
        ]:
            delta = float(np.mean(m_rand) - np.mean(other_arr))
            ci_lo, ci_hi = bootstrap_unpaired_diff_ci(m_rand, other_arr, n_bootstrap=BOOTSTRAP_N, seed=SEED)
            pooled_sd = float(np.sqrt(0.5 * (np.var(m_rand, ddof=1) + np.var(other_arr, ddof=1))))
            d_val = float(delta / pooled_sd) if pooled_sd > 0 else 0.0
            rows.append(
                {
                    "model_id": mid,
                    "model_group": model_groups.get(mid, MODEL_GROUP),
                    "comparison_id": f"G.{mid[:4]}.{cid:03d}",
                    "binome_id": BINOME_ID,
                    "model_a": f"{mid}_random",
                    "model_b": f"{mid}_{gap_type.split('_')[-1]}",
                    "metric": "rmse",
                    "is_primary_metric": True,
                    "comparison_type": gap_type,
                    "horizon_step": 1,
                    "train_size": 1.0,
                    "mean_a": float(np.mean(m_rand)),
                    "mean_b": float(np.mean(other_arr)),
                    "delta": delta,
                    "delta_ci_lower": ci_lo,
                    "delta_ci_upper": ci_hi,
                    "effect_size_type": "cohens_d",
                    "effect_size": d_val,
                    "p_value": np.nan,
                    "p_value_corrected": np.nan,
                    "correction_method": "none",
                    "test_used": "descriptive_gap",
                    "n_permutations": 0,
                    "bootstrap_n": BOOTSTRAP_N,
                    "significant": False,
                    "practically_relevant": bool(abs(delta) >= abs_thresh),
                    "practically_relevant_threshold": rel_thresh,
                    "is_baseline_comparison": mid == "baseline_mean",
                    "plateau_reached": plateau_reached,
                    "notes": f"Optimism gap ({label}); unpaired fold sets across CV schemes",
                    "_corr_family": "none",
                }
            )
            cid += 1

    comp_df = pd.DataFrame(rows)

    # Apply Holm-Bonferroni within each hypothesis family
    for fam, grp in comp_df[comp_df["p_value"].notna()].groupby("_corr_family"):
        adj = holm_bonferroni(grp["p_value"].values)
        comp_df.loc[grp.index, "p_value_corrected"] = adj
        comp_df.loc[grp.index, "significant"] = adj < 0.05

    comp_df = comp_df[COMPARISONS_SCHEMA_COLS]
    comp_df.to_csv(COMPARISONS_CSV, index=False)
    shutil.copy2(COMPARISONS_CSV, CONSOLIDATED_DIR / "comparisons.csv")

    # Save clean summary table of MLP vs others & optimism gaps
    summary_df = comp_df[
        (comp_df["model_a"] == MODEL_ID)
        | (comp_df["comparison_type"].str.startswith("optimism_gap"))
    ].copy()
    summary_df.to_csv(STAT_SUMMARY_CSV, index=False)

    # Plot Part 3 statistical figures
    plot_statistical_figures(comp_df, folds_df)

    print(f"Saved {COMPARISONS_CSV} ({len(comp_df)} rows, {len(comp_df.columns)} cols) & mirrored to consolidated/.")
    print(f"Saved figures: {STAT_FIG_CV.name}, {STAT_FIG_TEST.name} ({time.perf_counter()-t0:.2f}s).")
    return comp_df


def plot_statistical_figures(comp_df, folds_df):
    """Generate 300 DPI Part 3 statistical comparison and future-test figures."""
    # Figure A: Forest plot of MLP - Baseline RMSE diffs with 95% bootstrap CIs + Optimism Gaps
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4))

    baselines = ["extratrees_pm25", "hgb_pm25", "lasso_pm25", "ridge_pm25", "mlp_default", "baseline_mean"]
    pretty = {
        "mlp_pm25": "MLP G14 (Tuned)",
        "extratrees_pm25": "Extra Trees (G6)",
        "hgb_pm25": "HistGB (G7)",
        "lasso_pm25": "Lasso (G1)",
        "ridge_pm25": "Ridge (G1)",
        "mlp_default": "MLP Default",
        "baseline_mean": "Dummy Mean (G0)",
    }

    y_pos = np.arange(len(baselines))
    scheme_cfg = [
        ("temporal", "Temporal CV", "#1D4ED8", -0.22),
        ("spatial", "Spatial CV", "#059669", 0.0),
        ("random_diagnostic", "Random CV (Diag.)", "#D97706", 0.22),
    ]
    w_cv = comp_df[
        (comp_df["comparison_type"] == "paired_wilcoxon")
        & (comp_df["model_a"] == MODEL_ID)
        & (comp_df["metric"] == "rmse")
        & (~comp_df["notes"].str.contains("future_test"))
    ]
    for s_key, s_lbl, col, offset in scheme_cfg:
        sub = w_cv[w_cv["notes"].str.contains(f"scheme={s_key}")]
        deltas, err_lo, err_hi = [], [], []
        for b in baselines:
            row = sub[sub["model_b"] == b].iloc[0]
            d = float(row["delta"])
            deltas.append(d)
            err_lo.append(max(0.0, d - float(row["delta_ci_lower"])))
            err_hi.append(max(0.0, float(row["delta_ci_upper"]) - d))
        axes[0].errorbar(
            deltas,
            y_pos + offset,
            xerr=[err_lo, err_hi],
            fmt="o",
            color=col,
            ecolor=col,
            elinewidth=1.6,
            capsize=3,
            markersize=5.5,
            label=s_lbl,
        )
    axes[0].axvline(0.0, color="#DC2626", linestyle="--", linewidth=1.3, label="Zero difference")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([f"MLP vs {pretty[b]}" for b in baselines], fontsize=9.2)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Mean ΔRMSE = RMSE(MLP) − RMSE(Baseline) [µg/m³; <0 favors MLP]")
    axes[0].set_title("Paired 5-Fold CV ΔRMSE & 95% Bootstrap CIs")
    axes[0].grid(axis="x", linestyle="--", alpha=0.35)
    axes[0].legend(frameon=True, fontsize=8.3, loc="lower left")

    # Right panel: Optimism Gaps across all 7 models
    all_models = ["mlp_pm25", "extratrees_pm25", "hgb_pm25", "lasso_pm25", "ridge_pm25", "mlp_default", "baseline_mean"]
    gaps = comp_df[comp_df["comparison_type"].str.startswith("optimism_gap")]
    g_temp = [float(gaps[(gaps["model_id"] == m) & (gaps["comparison_type"] == "optimism_gap_temporal")]["delta"].iloc[0]) for m in all_models]
    g_spat = [float(gaps[(gaps["model_id"] == m) & (gaps["comparison_type"] == "optimism_gap_spatial")]["delta"].iloc[0]) for m in all_models]
    x = np.arange(len(all_models))
    w = 0.36
    axes[1].bar(x - w / 2, g_temp, w, color="#1D4ED8", alpha=0.9, label="Random − Temporal RMSE")
    axes[1].bar(x + w / 2, g_spat, w, color="#059669", alpha=0.9, label="Random − Spatial RMSE")
    axes[1].axhline(0.0, color="#334155", linewidth=1.0)
    for i, (gt, gs) in enumerate(zip(g_temp, g_spat)):
        axes[1].text(i - w / 2, gt - 0.015, f"{gt:.2f}", ha="center", va="top", fontsize=7.6, color="#1E3A8A")
        axes[1].text(i + w / 2, gs - 0.015, f"{gs:.2f}", ha="center", va="top", fontsize=7.6, color="#065F46")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([pretty[m] for m in all_models], rotation=22, ha="right", fontsize=8.8)
    axes[1].set_ylabel("Optimism Gap (Random − Strict CV RMSE, µg/m³)")
    axes[1].set_title("Random-Split Optimism Gaps Across All 7 Models (§6.4.1)")
    axes[1].set_ylim(min(min(g_temp), min(g_spat)) - 0.08, 0.05)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(frameon=True, fontsize=8.5, loc="lower left")

    plt.suptitle("Part 3 — Fold-Level Statistical Comparisons & Optimism Gaps (§7)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(STAT_FIG_CV, dpi=300, bbox_inches="tight")
    plt.close()

    # Figure B: Independent Future Test (2025-2026) Paired Wilcoxon & Bootstrap Diffs
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9))
    ft_w = comp_df[
        (comp_df["comparison_type"] == "paired_wilcoxon")
        & (comp_df["notes"].str.contains("future_test"))
    ]
    for ax, met_low, title in [
        (axes[0], "rmse", "Future Test ΔRMSE (MLP − Baseline, 95% CI)"),
        (axes[1], "mae", "Future Test ΔMAE (MLP − Baseline, 95% CI)"),
    ]:
        sub = ft_w[ft_w["metric"] == met_low]
        deltas, lo, hi, sigs, pvals = [], [], [], [], []
        for b in baselines:
            row = sub[sub["model_b"] == b].iloc[0]
            d = float(row["delta"])
            deltas.append(d)
            lo.append(max(0.0, d - float(row["delta_ci_lower"])))
            hi.append(max(0.0, float(row["delta_ci_upper"]) - d))
            sigs.append(bool(row["significant"]))
            pvals.append(float(row["p_value_corrected"]))
        colors = ["#059669" if s else "#64748B" for s in sigs]
        ax.barh(y_pos, deltas, color=colors, alpha=0.88, height=0.55)
        ax.errorbar(deltas, y_pos, xerr=[lo, hi], fmt="none", ecolor="#0F172A", elinewidth=1.4, capsize=3)
        ax.axvline(0.0, color="#DC2626", linestyle="--", linewidth=1.2)
        min_x = min(d - l for d, l in zip(deltas, lo))
        ax.set_xlim(min_x - 0.06, 0.36)
        for i, (d, s, pv) in enumerate(zip(deltas, sigs, pvals)):
            tag = f"{d:+.3f} | p={pv:.1e} *" if s else f"{d:+.3f} | p={pv:.2f} (n.s.)"
            ax.text(0.012, i, tag, va="center", ha="left", fontsize=8.0,
                    color="#065F46" if s else "#475569", fontweight="bold" if s else "normal")
        ax.set_yticks(y_pos)
        ax.set_yticklabels([f"MLP vs {pretty[b]}" for b in baselines], fontsize=9.2)
        ax.invert_yaxis()
        ax.set_xlabel(f"Δ{met_low.upper()} (µg/m³; negative favors MLP G14)")
        ax.set_title(title)
        ax.grid(axis="x", linestyle="--", alpha=0.35)

    plt.suptitle("Part 3 — Independent Future Test (2025–2026, n = 9,221) Paired Wilcoxon Tests (Holm-Corrected)", fontsize=11.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(STAT_FIG_TEST, dpi=300, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    run_statistical_tests()
