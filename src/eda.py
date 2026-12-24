# src/eda.py

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import skew, kurtosis, spearmanr
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

warnings.filterwarnings("ignore")

# Optional statistical tests
try:
    from statsmodels.tsa.stattools import acf, pacf, adfuller
    from statsmodels.stats.diagnostic import acorr_ljungbox
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False


# =========================================================
# 1. CONFIGURATION
# =========================================================

SEED = 42
TARGET = "pm25"

NUMERIC_FEATURES = [
    "temperature_celsius",
    "pressure_mb",
    "wind_u",
    "wind_v",
    "NO2",
    "CO",
    "O3",
    "AOD",
]

IDENTIFIER_COLUMNS = [
    "id",
    "sensor_name",
    "latitude",
    "longitude",
]

sns.set_theme(style="whitegrid")


# =========================================================
# 2. LOAD DATA
# =========================================================

def load_data(data_path=None):

    if data_path is None:
        try:
            from src.config import COMBINED_FILE
            data_path = COMBINED_FILE
        except ImportError:
            data_path = "data/combined_gee_pm25.csv"

    df = pd.read_csv(data_path)

    required_columns = ["date", TARGET]

    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    df = df.dropna(subset=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    return df


# =========================================================
# 3. PREPARE DATA FOR EDA
# =========================================================

def add_derived_columns(df):

    df = df.copy()

    # Wind speed from its two components
    if "wind_u" in df.columns and "wind_v" in df.columns:
        df["wind_speed"] = np.sqrt(
            df["wind_u"] ** 2 + df["wind_v"] ** 2
        )

    # Time-related variables
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day

    df["season"] = df["month"].map({
        12: "Winter",
        1: "Winter",
        2: "Winter",
        3: "Spring",
        4: "Spring",
        5: "Spring",
        6: "Summer",
        7: "Summer",
        8: "Summer",
        9: "Autumn",
        10: "Autumn",
        11: "Autumn",
    })

    return df


# =========================================================
# 4. DATASET OVERVIEW
# =========================================================

def dataset_overview(df):

    print("\n========== DATASET OVERVIEW ==========")

    print("Number of rows:", len(df))
    print("Number of columns:", len(df.columns))

    if "sensor_name" in df.columns:
        print("Number of stations:", df["sensor_name"].nunique())

    if "id" in df.columns:
        print("Number of GEE points:", df["id"].nunique())

    print("Start date:", df["date"].min())
    print("End date:", df["date"].max())

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate rows:", df.duplicated().sum())

    print("\nTarget statistics:")
    print(df[TARGET].describe())


# =========================================================
# 5. NUMERICAL SUMMARY
# =========================================================

def numerical_summary(df, output_dir):

    columns = [
        col for col in NUMERIC_FEATURES + [TARGET]
        if col in df.columns
    ]

    summary = df[columns].describe().T

    summary["missing_percentage"] = (
        df[columns].isnull().mean() * 100
    )

    summary["skewness"] = df[columns].skew()
    summary["kurtosis"] = df[columns].kurtosis()

    summary.to_csv(output_dir / "numerical_summary.csv")

    print("\n========== NUMERICAL SUMMARY ==========")
    print(summary)

    return summary


# =========================================================
# 6. DISTRIBUTION PLOTS
# =========================================================

def distribution_plots(df, output_dir):

    columns = [
        col for col in NUMERIC_FEATURES + [TARGET]
        if col in df.columns
    ]

    # Histograms
    n_cols = 3
    n_rows = int(np.ceil(len(columns) / n_cols))

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(15, 4 * n_rows)
    )

    axes = np.array(axes).flatten()

    for i, col in enumerate(columns):
        sns.histplot(
            data=df,
            x=col,
            kde=True,
            ax=axes[i]
        )
        axes[i].set_title(f"Distribution of {col}")

    for i in range(len(columns), len(axes)):
        axes[i].set_visible(False)

    plt.tight_layout()
    plt.savefig(
        output_dir / "feature_distributions.png",
        dpi=300
    )
    plt.close()

    # Boxplots
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(15, 4 * n_rows)
    )

    axes = np.array(axes).flatten()

    for i, col in enumerate(columns):
        sns.boxplot(
            data=df,
            y=col,
            ax=axes[i]
        )
        axes[i].set_title(f"Boxplot of {col}")

    for i in range(len(columns), len(axes)):
        axes[i].set_visible(False)

    plt.tight_layout()
    plt.savefig(
        output_dir / "feature_boxplots.png",
        dpi=300
    )
    plt.close()

    # Number of observations per year
    yearly_counts = df.groupby("year").size()

    plt.figure(figsize=(10, 5))
    yearly_counts.plot(kind="bar")
    plt.title("Number of observations per year")
    plt.xlabel("Year")
    plt.ylabel("Number of observations")
    plt.tight_layout()
    plt.savefig(output_dir / "observations_per_year.png", dpi=300)
    plt.close()


# =========================================================
# 7. TARGET ANALYSIS
# =========================================================

def target_analysis(df, output_dir):

    print("\n========== PM2.5 ANALYSIS ==========")

    print(df[TARGET].describe())

    print(
        "Percentage of PM2.5 values above 25:",
        (df[TARGET] > 25).mean() * 100
    )

    print(
        "Percentage of PM2.5 values above 50:",
        (df[TARGET] > 50).mean() * 100
    )

    # Target distribution
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    sns.histplot(
        df[TARGET].dropna(),
        kde=True,
        ax=axes[0]
    )
    axes[0].set_title("PM2.5 Distribution")

    sns.histplot(
        np.log1p(df[TARGET].dropna()),
        kde=True,
        ax=axes[1]
    )
    axes[1].set_title("Log-transformed PM2.5 Distribution")

    plt.tight_layout()
    plt.savefig(output_dir / "pm25_distribution.png", dpi=300)
    plt.close()

    # Monthly average
    monthly = df.groupby("month")[TARGET].mean()

    plt.figure(figsize=(10, 5))
    monthly.plot(marker="o")
    plt.title("Average PM2.5 by Month")
    plt.xlabel("Month")
    plt.ylabel("Average PM2.5")
    plt.xticks(range(1, 13))
    plt.tight_layout()
    plt.savefig(output_dir / "monthly_pm25.png", dpi=300)
    plt.close()

    # Seasonal average
    if "season" in df.columns:

        seasonal = (
            df.groupby("season", observed=True)[TARGET]
            .mean()
        )

        plt.figure(figsize=(8, 5))
        seasonal.plot(kind="bar")
        plt.title("Average PM2.5 by Season")
        plt.ylabel("Average PM2.5")
        plt.tight_layout()
        plt.savefig(output_dir / "seasonal_pm25.png", dpi=300)
        plt.close()


# =========================================================
# 8. CORRELATION ANALYSIS
# =========================================================

def correlation_analysis(df, output_dir):

    columns = [
        col for col in NUMERIC_FEATURES + [TARGET]
        if col in df.columns
    ]

    numeric_df = df[columns]

    pearson_corr = numeric_df.corr(method="pearson")
    spearman_corr = numeric_df.corr(method="spearman")

    pearson_corr.to_csv(output_dir / "pearson_correlation.csv")
    spearman_corr.to_csv(output_dir / "spearman_correlation.csv")

    # Pearson heatmap
    plt.figure(figsize=(12, 9))

    sns.heatmap(
        pearson_corr,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        center=0
    )

    plt.title("Pearson Correlation Matrix")
    plt.tight_layout()
    plt.savefig(output_dir / "pearson_heatmap.png", dpi=300)
    plt.close()

    # Spearman heatmap
    plt.figure(figsize=(12, 9))

    sns.heatmap(
        spearman_corr,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        center=0
    )

    plt.title("Spearman Correlation Matrix")
    plt.tight_layout()
    plt.savefig(output_dir / "spearman_heatmap.png", dpi=300)
    plt.close()

    # Correlation with target
    target_corr = (
        spearman_corr[TARGET]
        .drop(TARGET)
        .sort_values(ascending=False)
    )

    target_corr.to_csv(output_dir / "target_correlations.csv")

    print("\n========== CORRELATION WITH PM2.5 ==========")
    print(target_corr)

    return pearson_corr, spearman_corr


# =========================================================
# 9. MULTICOLLINEARITY: VIF AND PCA
# =========================================================

def multicollinearity_analysis(df, output_dir):

    columns = [
        col for col in NUMERIC_FEATURES
        if col in df.columns
    ]

    X = df[columns].replace([np.inf, -np.inf], np.nan)

    X = X.fillna(X.median())
    X = X.loc[:, X.nunique() > 1]

    if X.shape[1] < 2:
        return

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # VIF
    if STATSMODELS_AVAILABLE:

        vif_data = pd.DataFrame({
            "feature": X.columns,
            "VIF": [
                variance_inflation_factor(X_scaled, i)
                for i in range(X_scaled.shape[1])
            ]
        })

        vif_data.to_csv(
            output_dir / "vif_results.csv",
            index=False
        )

    # PCA: descriptive analysis only
    pca = PCA()
    pca.fit(X_scaled)

    pca_results = pd.DataFrame({
        "component": [
            f"PC{i + 1}" for i in range(len(pca.explained_variance_ratio_))
        ],
        "explained_variance_ratio": pca.explained_variance_ratio_,
        "cumulative_variance": np.cumsum(
            pca.explained_variance_ratio_
        )
    })

    pca_results.to_csv(
        output_dir / "pca_results.csv",
        index=False
    )

    plt.figure(figsize=(9, 5))

    plt.plot(
        range(1, len(pca.explained_variance_ratio_) + 1),
        np.cumsum(pca.explained_variance_ratio_),
        marker="o"
    )

    plt.xlabel("Number of Components")
    plt.ylabel("Cumulative Explained Variance")
    plt.title("PCA Explained Variance")
    plt.tight_layout()

    plt.savefig(output_dir / "pca_variance.png", dpi=300)
    plt.close()


# =========================================================
# 10. OUTLIER ANALYSIS
# =========================================================

def outlier_analysis(df, output_dir):

    columns = [
        col for col in NUMERIC_FEATURES + [TARGET]
        if col in df.columns
    ]

    X = df[columns].replace([np.inf, -np.inf], np.nan)

    # IQR method
    iqr_results = []

    for col in columns:

        values = X[col].dropna()

        if values.empty:
            continue

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        count = ((values < lower) | (values > upper)).sum()

        iqr_results.append({
            "feature": col,
            "lower_bound": lower,
            "upper_bound": upper,
            "outlier_count": count,
            "outlier_percentage": count / len(values) * 100
        })

    pd.DataFrame(iqr_results).to_csv(
        output_dir / "iqr_outliers.csv",
        index=False
    )

    # Isolation Forest: descriptive outlier inspection
    X_clean = X.fillna(X.median())

    if X_clean.shape[1] > 0 and len(X_clean) > 10:

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_clean)

        model = IsolationForest(
            contamination=0.01,
            random_state=SEED,
            n_jobs=-1
        )

        predictions = model.fit_predict(X_scaled)

        result = df.copy()
        result["isolation_forest_outlier"] = predictions == -1

        result.to_csv(
            output_dir / "isolation_forest_results.csv",
            index=False
        )

        print(
            "\nIsolation Forest outliers:",
            (predictions == -1).sum()
        )

    print("\nOutlier analysis completed.")


# =========================================================
# 11. TIME SERIES ANALYSIS
# =========================================================

def time_series_analysis(df, output_dir):

    print("\n========== TIME SERIES ANALYSIS ==========")

    # Aggregate PM2.5 by day
    daily = (
        df.groupby("date")[TARGET]
        .mean()
        .sort_index()
    )

    daily.to_csv(output_dir / "daily_pm25.csv")

    # Plot daily PM2.5
    plt.figure(figsize=(14, 5))

    daily.plot()

    plt.title("Daily Average PM2.5")
    plt.xlabel("Date")
    plt.ylabel("PM2.5")
    plt.tight_layout()

    plt.savefig(output_dir / "daily_pm25_timeseries.png", dpi=300)
    plt.close()

    # Missing calendar dates
    full_dates = pd.date_range(
        start=daily.index.min(),
        end=daily.index.max(),
        freq="D"
    )

    daily_complete = daily.reindex(full_dates)

    missing_days = daily_complete.isna().sum()

    print("Number of calendar days:", len(full_dates))
    print("Missing daily observations:", missing_days)

    # ACF and PACF
    temporal_results = {
        "number_of_calendar_days": len(full_dates),
        "missing_days": missing_days,
        "acf_lag_1": np.nan,
        "acf_lag_7": np.nan,
        "acf_lag_24": np.nan,
        "pacf_lag_1": np.nan,
        "pacf_lag_7": np.nan,
        "adf_pvalue": np.nan,
        "ljung_box_pvalue": np.nan,
    }

    # Use the observed daily values for statistical tests
    series = daily_complete.dropna()

    if len(series) > 30:

        if STATSMODELS_AVAILABLE:

            max_lag = min(24, len(series) // 2 - 1)

            acf_values = acf(
                series,
                nlags=max_lag,
                fft=True
            )

            pacf_values = pacf(
                series,
                nlags=min(max_lag, 10),
                method="ywm"
            )

            for lag in [1, 7, 24]:

                if lag < len(acf_values):
                    temporal_results[f"acf_lag_{lag}"] = acf_values[lag]

            for lag in [1, 7]:

                if lag < len(pacf_values):
                    temporal_results[f"pacf_lag_{lag}"] = pacf_values[lag]

            # Augmented Dickey-Fuller test
            try:
                adf_result = adfuller(series)

                temporal_results["adf_pvalue"] = adf_result[1]

            except Exception:
                pass

            # Ljung-Box test
            try:
                lb_lag = min(7, len(series) // 5)

                if lb_lag >= 1:
                    lb_result = acorr_ljungbox(
                        series,
                        lags=[lb_lag],
                        return_df=True
                    )

                    temporal_results["ljung_box_pvalue"] = (
                        lb_result["lb_pvalue"].iloc[0]
                    )

            except Exception:
                pass

    pd.DataFrame([temporal_results]).to_csv(
        output_dir / "temporal_analysis.csv",
        index=False
    )

    print(pd.DataFrame([temporal_results]))


# =========================================================
# 12. STATION ANALYSIS
# =========================================================

def station_analysis(df, output_dir):

    if "sensor_name" not in df.columns:
        print("sensor_name not found. Station analysis skipped.")
        return

    station_summary = (
        df.groupby("sensor_name")
        .agg(
            observations=(TARGET, "count"),
            mean_pm25=(TARGET, "mean"),
            median_pm25=(TARGET, "median"),
            std_pm25=(TARGET, "std"),
            min_pm25=(TARGET, "min"),
            max_pm25=(TARGET, "max"),
            first_date=("date", "min"),
            last_date=("date", "max")
        )
        .reset_index()
    )

    station_summary.to_csv(
        output_dir / "station_summary.csv",
        index=False
    )

    # Top 15 stations by average PM2.5
    top_stations = (
        station_summary
        .sort_values("mean_pm25", ascending=False)
        .head(15)
    )

    plt.figure(figsize=(12, 6))

    sns.barplot(
        data=top_stations,
        x="mean_pm25",
        y="sensor_name"
    )

    plt.title("Top 15 Stations by Average PM2.5")
    plt.xlabel("Average PM2.5")
    plt.ylabel("Station")
    plt.tight_layout()

    plt.savefig(output_dir / "top_stations_pm25.png", dpi=300)
    plt.close()


# =========================================================
# 13. MISSING DATA ANALYSIS
# =========================================================

def missing_data_analysis(df, output_dir):

    # Calculate missingness on the original dataset,
    # before removing rows with missing PM2.5.
    missing = pd.DataFrame({
        "missing_count": df.isnull().sum(),
        "missing_percentage": df.isnull().mean() * 100
    })

    missing.to_csv(
        output_dir / "missing_values.csv"
    )

    plt.figure(figsize=(12, 6))

    missing["missing_percentage"].sort_values(
        ascending=False
    ).plot(kind="bar")

    plt.title("Missing Values Percentage")
    plt.ylabel("Missing Percentage")
    plt.xlabel("Feature")
    plt.tight_layout()

    plt.savefig(output_dir / "missing_values.png", dpi=300)
    plt.close()


# =========================================================
# 14. MAIN EDA FUNCTION
# =========================================================

def run_eda(data_path=None):

    output_dir = Path("results/eda")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading dataset...")

    df = load_data(data_path)

    print("Preparing dataset...")

    df = add_derived_columns(df)

    # 1. General overview
    dataset_overview(df)

    # 2. Numerical statistics
    numerical_summary(df, output_dir)

    # 3. Missing data
    missing_data_analysis(df, output_dir)

    # 4. Distributions
    distribution_plots(df, output_dir)

    # 5. Target analysis
    target_analysis(df, output_dir)

    # 6. Correlations
    correlation_analysis(df, output_dir)

    # 7. Multicollinearity
    multicollinearity_analysis(df, output_dir)

    # 8. Outliers
    outlier_analysis(df, output_dir)

    # 9. Time series
    time_series_analysis(df, output_dir)

    # 10. Station analysis
    station_analysis(df, output_dir)

    print("\n====================================")
    print("EDA COMPLETED SUCCESSFULLY")
    print("Results saved in:", output_dir)
    print("====================================")


if __name__ == "__main__":
    run_eda()