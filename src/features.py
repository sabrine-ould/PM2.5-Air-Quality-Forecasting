
import numpy as np
import pandas as pd

from src.config import (
    CLEAN_DATA_FILE,
    TEMPORAL_FEATURES_5_3_4_FILE,
)
#part1

# ============================================================
# CONFIGURATION
# ============================================================

MIN_CONSECUTIVE_DAYS = 30

TRAIN_END = "2024-04-19"
TEST_START = "2025-01-01"

# Output files
FORECAST_FEATURES_FILE = TEMPORAL_FEATURES_5_3_4_FILE.with_name(
    "next_day_forecast.csv"
)

NOWCAST_FEATURES_FILE = TEMPORAL_FEATURES_5_3_4_FILE.with_name(
    "same_day_nowcasting.csv"
)


# ============================================================
# 1. LOAD AND VALIDATE CLEANED DATA
# ============================================================

def load_temporal_data():

    df = pd.read_csv(CLEAN_DATA_FILE)

    # Clean column names
    df.columns = df.columns.str.strip()

    required_columns = [
        "date",
        "id",
        "sensor_name",
        "latitude",
        "longitude",
        "pm25",
        "AOD",
        "NO2",
        "CO",
        "O3",
        "temperature_celsius",
        "pressure_mb",
        "wind_u",
        "wind_v",
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Convert date
    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    # Convert numerical columns
    numeric_columns = [
        "latitude",
        "longitude",
        "pm25",
        "AOD",
        "NO2",
        "CO",
        "O3",
        "temperature_celsius",
        "pressure_mb",
        "wind_u",
        "wind_v",
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    # Replace infinite values
    df[numeric_columns] = df[numeric_columns].replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Remove invalid dates and missing targets
    df = df.dropna(
        subset=["date", "id", "pm25"]
    ).copy()

    # Keep non-negative PM2.5 values
    df = df[df["pm25"] >= 0].copy()

    # Clean station IDs
    df["id"] = df["id"].astype(str).str.strip()

    df = df[df["id"] != ""].copy()

    # Sort chronologically
    df = df.sort_values(
        ["id", "date"]
    ).reset_index(drop=True)

    # Check duplicate station-date records
    duplicate_count = df.duplicated(
        subset=["id", "date"]
    ).sum()

    if duplicate_count > 0:
        raise ValueError(
            f"Duplicate station-date records exist: {duplicate_count}"
        )

    # Check coordinate consistency
    coordinate_counts = df.groupby("id")[
        ["latitude", "longitude"]
    ].apply(
        lambda x: x.drop_duplicates().shape[0]
    )

    if (coordinate_counts > 1).any():

        invalid_stations = coordinate_counts[
            coordinate_counts > 1
        ].index.tolist()

        raise ValueError(
            "Some station IDs have multiple coordinate pairs: "
            f"{invalid_stations}"
        )

    print("\n========== TEMPORAL DATA LOADING ==========")
    print("Dataset shape:", df.shape)
    print("Number of stations:", df["id"].nunique())
    print("Date range:", df["date"].min(), "to", df["date"].max())
    print("PM2.5 range:", df["pm25"].min(), "to", df["pm25"].max())
    print("===========================================\n")

    return df


# ============================================================
# 2. STATION SELECTION
# ============================================================

def longest_consecutive_run(series):

    valid_dates = pd.DatetimeIndex(
        series.index[series.notna()]
    ).sort_values()

    if len(valid_dates) == 0:
        return 0

    differences = valid_dates.to_series().diff().dt.days

    groups = differences.ne(1).cumsum()

    run_lengths = (
        valid_dates.to_series()
        .groupby(groups)
        .size()
    )

    return int(run_lengths.max())


def select_stations(
    df,
    min_consecutive_days=MIN_CONSECUTIVE_DAYS,
    selection_end=TRAIN_END
):

    # Use training-period data only for station selection
    selection_data = df[
        df["date"] <= pd.Timestamp(selection_end)
    ].copy()

    if selection_data.empty:
        raise ValueError(
            "No observations available for station selection."
        )

    station_information = []

    for station_id, group in selection_data.groupby("id"):

        group = group.sort_values("date").set_index("date")

        full_dates = pd.date_range(
            start=group.index.min(),
            end=group.index.max(),
            freq="D"
        )

        daily_pm25 = group["pm25"].reindex(full_dates)

        longest_run = longest_consecutive_run(daily_pm25)

        station_information.append({
            "id": station_id,
            "total_observations": int(group["pm25"].count()),
            "longest_consecutive_days": longest_run,
        })

    station_selection = pd.DataFrame(station_information)

    retained_ids = station_selection.loc[
        station_selection["longest_consecutive_days"]
        >= min_consecutive_days,
        "id"
    ].tolist()

    if len(retained_ids) == 0:
        raise ValueError(
            "No stations meet the consecutive-day requirement."
        )

    # Apply selected IDs to the complete dataset
    selected_df = df[
        df["id"].isin(retained_ids)
    ].copy()

    print("\nSTATION SELECTION")
    print("-----------------")
    print("Stations before selection:", df["id"].nunique())
    print("Stations retained:", len(retained_ids))
    print("Stations excluded:", df["id"].nunique() - len(retained_ids))

    print(
        station_selection.sort_values(
            "longest_consecutive_days",
            ascending=False
        ).head(10).to_string(index=False)
    )

    return selected_df, station_selection


# ============================================================
# 3. CREATE REGULAR DAILY TIMELINE
# ============================================================

def create_daily_timeline(df):

    daily_station_data = []

    for station_id, group in df.groupby("id"):

        group = group.sort_values("date").copy()

        sensor_name = group["sensor_name"].iloc[0]
        latitude = group["latitude"].iloc[0]
        longitude = group["longitude"].iloc[0]

        full_dates = pd.date_range(
            start=group["date"].min(),
            end=group["date"].max(),
            freq="D"
        )

        group = group.set_index("date")

        daily_group = group.reindex(full_dates)

        daily_group.index.name = "date"
        daily_group = daily_group.reset_index()

        daily_group["id"] = station_id
        daily_group["sensor_name"] = sensor_name
        daily_group["latitude"] = latitude
        daily_group["longitude"] = longitude

        daily_group["observed_record"] = (
            daily_group["pm25"].notna()
        )

        daily_station_data.append(daily_group)

    if not daily_station_data:
        raise ValueError("No station data available for daily timeline.")

    daily_df = pd.concat(
        daily_station_data,
        ignore_index=True
    )

    daily_df = daily_df.sort_values(
        ["id", "date"]
    ).reset_index(drop=True)

    print("\nDAILY TIMELINE")
    print("--------------")
    print("Timeline shape:", daily_df.shape)
    print("Number of stations:", daily_df["id"].nunique())
    print("Observed station-days:", int(daily_df["observed_record"].sum()))
    print("Inserted missing days:", int((~daily_df["observed_record"]).sum()))

    return daily_df


# ============================================================
# 4. CHRONOLOGICAL SPLITS
# ============================================================

def assign_temporal_splits(
    daily_df,
    train_end=TRAIN_END,
    test_start=TEST_START
):

    daily_df = daily_df.copy()

    train_end = pd.Timestamp(train_end)
    test_start = pd.Timestamp(test_start)

    if train_end >= test_start:
        raise ValueError(
            "TRAIN_END must be earlier than TEST_START."
        )

    validation_end = test_start - pd.Timedelta(days=1)

    daily_df["dataset_split"] = np.select(
        [
            daily_df["date"] <= train_end,
            daily_df["date"] < test_start,
        ],
        [
            "train",
            "validation",
        ],
        default="test",
    )

    print("\nCHRONOLOGICAL SPLITS")
    print("--------------------")

    split_summary = (
        daily_df.groupby("dataset_split")["date"]
        .agg(["min", "max", "count"])
    )

    print(split_summary)

    return daily_df


# ============================================================
# 5. HIGH-AOD THRESHOLD
# ============================================================

def calculate_high_aod_threshold(daily_df):

    training_aod = daily_df.loc[
        (daily_df["dataset_split"] == "train")
        & daily_df["AOD"].notna(),
        "AOD"
    ]

    if len(training_aod) == 0:
        raise ValueError(
            "No training-period AOD values are available."
        )

    threshold = training_aod.quantile(0.90)

    print(
        "\nTraining-period AOD 90th percentile:",
        round(threshold, 5)
    )

    return threshold


# ============================================================
# 6. TEMPORAL FEATURE ENGINEERING
# ============================================================

def engineer_temporal_features(
    daily_df,
    high_aod_threshold
):

    engineered_station_data = []

    for station_id, group in daily_df.groupby("id"):

        group = group.sort_values("date").copy()
        group = group.set_index("date")

        # A. Derived wind speed
        group["wind_speed"] = np.sqrt(
            group["wind_u"] ** 2
            + group["wind_v"] ** 2
        )

        # B. PM2.5 lags and past-only rolling statistics
        group["pm25_lag_1"] = group["pm25"].shift(1)

        past_pm25 = group["pm25"].shift(1)

        group["pm25_roll3_mean"] = (
            past_pm25.rolling(
                window=3,
                min_periods=3
            ).mean()
        )

        group["pm25_roll3_std"] = (
            past_pm25.rolling(
                window=3,
                min_periods=3
            ).std()
        )

        # C. AOD lags
        for lag in [1, 2, 3]:
            group[f"AOD_lag_{lag}"] = (
                group["AOD"].shift(lag)
            )

        # D. NO2 lag
        group["NO2_lag_1"] = (
            group["NO2"].shift(1)
        )

        # E. Temperature and wind lags
        group["temperature_lag_1"] = (
            group["temperature_celsius"].shift(1)
        )

        group["wind_speed_lag_1"] = (
            group["wind_speed"].shift(1)
        )

        # F. Day-to-day differences
        group["AOD_diff_1"] = (
            group["AOD"].shift(1)
            - group["AOD"].shift(2)
        )

        aod_four_day_count = (
            group["AOD"]
            .shift(1)
            .rolling(window=4, min_periods=4)
            .count()
        )

        group["AOD_diff_3"] = (
            group["AOD"].shift(1)
            - group["AOD"].shift(4)
        ).where(aod_four_day_count == 4)

        group["temperature_diff_1"] = (
            group["temperature_celsius"].shift(1)
            - group["temperature_celsius"].shift(2)
        )

        group["NO2_diff_1"] = (
            group["NO2"].shift(1)
            - group["NO2"].shift(2)
        )

        # G. AOD rates of change
        previous_aod_1 = group["AOD"].shift(2)
        previous_aod_3 = group["AOD"].shift(4)

        group["AOD_rate_1"] = (
            group["AOD_diff_1"] / previous_aod_1
        )

        group["AOD_rate_3"] = (
            group["AOD_diff_3"] / previous_aod_3
        )

        group[
            ["AOD_rate_1", "AOD_rate_3"]
        ] = group[
            ["AOD_rate_1", "AOD_rate_3"]
        ].replace(
            [np.inf, -np.inf],
            np.nan
        )

        # H. Past-only AOD rolling statistics
        past_aod = group["AOD"].shift(1)

        group["AOD_roll3_mean"] = (
            past_aod.rolling(
                window=3,
                min_periods=3
            ).mean()
        )

        group["AOD_roll3_std"] = (
            past_aod.rolling(
                window=3,
                min_periods=3
            ).std()
        )

        group["AOD_roll7_mean"] = (
            past_aod.rolling(
                window=7,
                min_periods=7
            ).mean()
        )

        group["AOD_roll7_std"] = (
            past_aod.rolling(
                window=7,
                min_periods=7
            ).std()
        )

        group["AOD_roll7_max"] = (
            past_aod.rolling(
                window=7,
                min_periods=7
            ).max()
        )

        # I. Days since last high-AOD event
        previous_day_dates = pd.Series(
            group.index - pd.Timedelta(days=1),
            index=group.index
        )

        event_dates = previous_day_dates.where(
            past_aod >= high_aod_threshold
        )

        last_event_date = event_dates.ffill()

        group["days_since_high_AOD"] = (
            pd.Series(group.index, index=group.index)
            - last_event_date
        ).dt.days

        # J. Cyclical calendar features
        day_of_year = group.index.dayofyear
        month = group.index.month

        group["day_of_year_sin"] = np.sin(
            2 * np.pi * day_of_year / 365.25
        )

        group["day_of_year_cos"] = np.cos(
            2 * np.pi * day_of_year / 365.25
        )

        group["month_sin"] = np.sin(
            2 * np.pi * month / 12
        )

        group["month_cos"] = np.cos(
            2 * np.pi * month / 12
        )

        group = group.reset_index()

        engineered_station_data.append(group)

    if not engineered_station_data:
        raise ValueError("No stations available for feature engineering.")

    engineered_df = pd.concat(
        engineered_station_data,
        ignore_index=True
    )

    engineered_df = engineered_df.sort_values(
        ["id", "date"]
    ).reset_index(drop=True)

    print("\nENGINEERED DATASET")
    print("------------------")
    print("Shape:", engineered_df.shape)

    return engineered_df


# ============================================================
# 7. CREATE FORECASTING AND NOWCASTING DATASETS
# ============================================================

def create_forecasting_datasets(engineered_df):

    # A. Next-day forecasting
    # Predictors use information from previous days only.

    forecast_features = [
        "pm25_lag_1",
        "pm25_roll3_mean",
        "pm25_roll3_std",
        "AOD_lag_1",
        "AOD_lag_2",
        "AOD_lag_3",
        "AOD_diff_1",
        "AOD_diff_3",
        "AOD_rate_1",
        "AOD_rate_3",
        "AOD_roll3_mean",
        "AOD_roll3_std",
        "AOD_roll7_mean",
        "AOD_roll7_std",
        "AOD_roll7_max",
        "NO2_lag_1",
        "NO2_diff_1",
        "temperature_lag_1",
        "temperature_diff_1",
        "wind_speed_lag_1",
        "days_since_high_AOD",
        "day_of_year_sin",
        "day_of_year_cos",
        "month_sin",
        "month_cos",
    ]

    next_day_forecast = engineered_df[
        [
            "date",
            "id",
            "sensor_name",
            "dataset_split",
            "pm25",
        ] + forecast_features
    ].copy()

    # Keep rows with an available target and previous-day PM2.5.
    # Other missing predictors can be handled by the training pipeline.
    next_day_forecast = next_day_forecast.dropna(
        subset=["pm25", "pm25_lag_1"]
    ).copy()

    # B. Same-day nowcasting
    nowcast_features = [
        "AOD",
        "NO2",
        "CO",
        "O3",
        "temperature_celsius",
        "pressure_mb",
        "wind_u",
        "wind_v",
        "wind_speed",
        "day_of_year_sin",
        "day_of_year_cos",
        "month_sin",
        "month_cos",
    ]

    same_day_nowcasting = engineered_df[
        [
            "date",
            "id",
            "sensor_name",
            "dataset_split",
            "pm25",
        ] + nowcast_features
    ].copy()

    same_day_nowcasting = same_day_nowcasting.dropna(
        subset=["pm25"]
    ).copy()

    print("\nNEXT-DAY FORECASTING")
    print("--------------------")
    print("Shape:", next_day_forecast.shape)
    print("Stations:", next_day_forecast["id"].nunique())
    print(next_day_forecast["dataset_split"].value_counts())

    print("\nSAME-DAY NOWCASTING")
    print("-------------------")
    print("Shape:", same_day_nowcasting.shape)
    print("Stations:", same_day_nowcasting["id"].nunique())
    print(same_day_nowcasting["dataset_split"].value_counts())

    return next_day_forecast, same_day_nowcasting


# ============================================================
# 8. RUN COMPLETE FEATURE ENGINEERING PIPELINE
# ============================================================

def run_feature_engineering():

    print("=" * 65)
    print("5.3.4 — TEMPORAL PREPROCESSING AND FEATURE ENGINEERING")
    print("=" * 65)

    # 1. Load data
    df = load_temporal_data()

    # 2. Select stations using training period only
    selected_df, station_selection = select_stations(
        df,
        min_consecutive_days=MIN_CONSECUTIVE_DAYS,
        selection_end=TRAIN_END
    )

    # 3. Create regular daily timeline
    daily_df = create_daily_timeline(selected_df)

    # 4. Assign chronological splits
    daily_df = assign_temporal_splits(
        daily_df,
        train_end=TRAIN_END,
        test_start=TEST_START
    )

    # 5. Calculate high-AOD threshold from training data only
    high_aod_threshold = calculate_high_aod_threshold(
        daily_df
    )

    # 6. Engineer temporal features
    engineered_df = engineer_temporal_features(
        daily_df,
        high_aod_threshold
    )

    # 7. Create forecasting and nowcasting datasets
    next_day_forecast, same_day_nowcasting = (
        create_forecasting_datasets(engineered_df)
    )

    # ========================================================
    # FINAL VALIDATION CHECKS
    # ========================================================

    # No duplicate station-date records
    assert engineered_df.duplicated(
        ["id", "date"]
    ).sum() == 0

    # Chronological order within each station
    assert all(
        group["date"].is_monotonic_increasing
        for _, group in engineered_df.groupby("id")
    )

    # No missing target or previous-day PM2.5 in forecast data
    assert next_day_forecast[
        ["pm25", "pm25_lag_1"]
    ].notna().all().all()

    # Check split boundaries
    assert (
        daily_df.loc[
            daily_df["dataset_split"] == "train",
            "date"
        ].max()
        <= pd.Timestamp(TRAIN_END)
    )

    assert (
        daily_df.loc[
            daily_df["dataset_split"] == "test",
            "date"
        ].min()
        >= pd.Timestamp(TEST_START)
    )

    # ========================================================
    # SAVE OUTPUT FILES
    # ========================================================

    TEMPORAL_FEATURES_5_3_4_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    engineered_df.to_csv(
        TEMPORAL_FEATURES_5_3_4_FILE,
        index=False
    )

    next_day_forecast.to_csv(
        FORECAST_FEATURES_FILE,
        index=False
    )

    same_day_nowcasting.to_csv(
        NOWCAST_FEATURES_FILE,
        index=False
    )

    print("\n" + "=" * 65)
    print("SECTION 5.3.4 COMPLETED")
    print("=" * 65)

    print("Engineered dataset:", engineered_df.shape)
    print("Forecasting dataset:", next_day_forecast.shape)
    print("Nowcasting dataset:", same_day_nowcasting.shape)

    print("\nSaved files:")
    print("Engineered:", TEMPORAL_FEATURES_5_3_4_FILE)
    print("Forecasting:", FORECAST_FEATURES_FILE)
    print("Nowcasting:", NOWCAST_FEATURES_FILE)

    return (
        engineered_df,
        next_day_forecast,
        same_day_nowcasting,
        station_selection
    )


# ============================================================
# 9. MAIN
# ============================================================

if __name__ == "__main__":
    run_feature_engineering()
