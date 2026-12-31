"""Regenerate missing Part 2 PNG figures directly from existing verified CSV results."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import FIGURES_DIR, RESULTS_DIR


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1) ablation_barplot.png from Results/ablation_summary.csv
    abl = pd.read_csv(RESULTS_DIR / "ablation_summary.csv")
    sub = abl[abl["cv_scheme"] == "temporal"].copy()
    sub = pd.concat([sub, abl[abl["ablation_axis"] == "validation_scheme"]], ignore_index=True)
    sub = sub.drop_duplicates(subset=["ablation_axis", "variant", "cv_scheme"])
    sub["label"] = sub["ablation_axis"].str.replace("_", " ").str.title() + ": " + sub["variant"]
    sub = sub.sort_values("delta_vs_full", ascending=True)

    fig, ax = plt.subplots(figsize=(10.2, 6.4))
    colors = ["#059669" if v < 0 else "#DC2626" for v in sub["delta_vs_full"]]
    y = np.arange(len(sub))
    ax.barh(y, sub["delta_vs_full"], color=colors, alpha=0.88, height=0.72)
    ax.axvline(0.0, color="#111827", linestyle="--", linewidth=1.1)
    for i, v in enumerate(sub["delta_vs_full"]):
        ax.text(v + (0.005 if v >= 0 else -0.005), i, f"{v:+.4f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=7.8)
    ax.set_yticks(y)
    ax.set_yticklabels(sub["label"], fontsize=8.5)
    ax.set_xlabel("Mean ΔRMSE vs. Full 8-Feature Reference on Temporal CV (µg/m³; Positive = Worse)")
    ax.set_title("G14 MLP — Controlled 3-Axis Ablation Study (§8)")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "ablation_barplot.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 2) spatial_station_errors.png from Results/spatial_station_errors.csv
    st = pd.read_csv(RESULTS_DIR / "spatial_station_errors.csv")
    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    sc = ax.scatter(
        st["longitude"], st["latitude"], c=st["RMSE"], s=45 + st["RMSE"] * 2.2,
        cmap="viridis_r", edgecolors="#111827", linewidth=0.5, alpha=0.9,
    )
    top3 = st.nlargest(3, "RMSE")
    for _, row in top3.iterrows():
        ax.annotate(
            f"{row['sensor_name'][:14]} ({row['RMSE']:.1f})",
            (row["longitude"], row["latitude"]),
            xytext=(6, 4), textcoords="offset points", fontsize=7.5, fontweight="bold",
        )
    plt.colorbar(sc, ax=ax, label="Held-Out Station RMSE (µg/m³)")
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.set_title("G14 MLP — Spatial Generalization Error by Unseen Station (§6.4.3)")
    ax.grid(True, linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "spatial_station_errors.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 3) monthly_test_performance.png from Results/mlp_final_monthly_metrics.csv
    mdf = pd.read_csv(RESULTS_DIR / "mlp_final_monthly_metrics.csv")
    fig, ax1 = plt.subplots(figsize=(11.2, 4.6))
    x = np.arange(len(mdf))
    ax1.plot(x, mdf["RMSE"], marker="o", linewidth=2.0, color="#1D4ED8", label="Monthly RMSE (µg/m³)")
    ax1.plot(x, mdf["MAE"], marker="s", linewidth=2.0, color="#059669", label="Monthly MAE (µg/m³)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(mdf["month"], rotation=35, ha="right", fontsize=8.5)
    ax1.set_ylabel("Error (µg/m³)")
    ax1.set_title("G14 MLP — Monthly Generalization on Independent Future Year (Jan 2025 – Apr 2026)")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", frameon=True)
    ax2 = ax1.twinx()
    ax2.bar(x, mdf["n_samples"], alpha=0.16, color="#6B7280")
    ax2.set_ylabel("Observations / Month", color="#4B5563")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "monthly_test_performance.png", dpi=300, bbox_inches="tight")
    plt.close()

    print("Regenerated ablation_barplot.png, spatial_station_errors.png, monthly_test_performance.png.")


if __name__ == "__main__":
    main()
