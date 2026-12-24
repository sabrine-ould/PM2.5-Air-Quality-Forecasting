"""Central configuration: paths, constants, features, and official protocol settings."""

from pathlib import Path


# =========================================================
# 1. PROJECT ROOT
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ROOT = PROJECT_ROOT


# =========================================================
# 2. REPRODUCIBILITY & TRAINING BUDGET
# =========================================================

SEED = 42
MAX_ITER = 150
EARLY_STOPPING = True
N_ITER_NO_CHANGE = 10
BATCH_SIZE = 256
MLP_ALPHA = 1.0
OPTUNA_TRIALS = 50
BOOTSTRAP_N = 2000
N_PERMUTATIONS = 10000


# =========================================================
# 3. PROJECT METADATA (Protocol Section 4.1 & CSV Schema)
# =========================================================

MODEL_ID = "mlp_pm25"
MODEL_GROUP = "G14"
MODEL_FAMILY = "neural"
MODEL_NAME = "MLP_G14"
BINOME_ID = "G14-MLP"
SEARCH_SPACE_ID = "G14_v1"


# =========================================================
# 4. MAIN DIRECTORIES
# =========================================================

DATA_DIR = PROJECT_ROOT / "Data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SHARED_DATA_DIR = DATA_DIR / "shared"

SRC_DIR = PROJECT_ROOT / "src"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

RESULTS_DIR = PROJECT_ROOT / "Results"
RESULTS = RESULTS_DIR
CONSOLIDATED_DIR = RESULTS_DIR / "consolidated"
FIGURES_DIR = PROJECT_ROOT / "figures"
FOLDS_DIR = PROJECT_ROOT / "folds"

REPORTS_DIR = PROJECT_ROOT / "reports"
REPORT_DIR = PROJECT_ROOT / "Report"
PRESENTATION_DIR = PROJECT_ROOT / "Presentation"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

for directory in [
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    SHARED_DATA_DIR,
    SRC_DIR,
    SCRIPTS_DIR,
    NOTEBOOKS_DIR,
    RESULTS_DIR,
    CONSOLIDATED_DIR,
    FIGURES_DIR,
    FOLDS_DIR,
    REPORTS_DIR,
    REPORT_DIR,
    PRESENTATION_DIR,
    OUTPUTS_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)


# =========================================================
# 5. DATA FILES
# =========================================================

PM25_FILE = RAW_DATA_DIR / "pm25.csv"
GEE_FILE = RAW_DATA_DIR / "gee_features_daily.csv"
COMBINED_FILE = RAW_DATA_DIR / "combined_gee_pm25.csv"
PM_FILE = PM25_FILE
RAW_DATA_PATH = COMBINED_FILE
PM25_RAW_PATH = PM25_FILE

CLEAN_DATA_FILE = PROCESSED_DATA_DIR / "combined_clean.csv"
CLEANED_DATA_PATH = PROCESSED_DATA_DIR / "data_cleaned.csv"
SHARED_DATASET_PATH = PROCESSED_DATA_DIR / "shared_cleaned_dataset.csv"
STATION_QUALITY_FILE = PROCESSED_DATA_DIR / "station_quality.csv"
REGULAR_DAILY_TIMELINE_FILE = PROCESSED_DATA_DIR / "regular_daily_timeline.csv"
TEMPORAL_FEATURES_FILE = PROCESSED_DATA_DIR / "temporal_features.csv"
TEMPORAL_FEATURES_5_3_4_FILE = PROCESSED_DATA_DIR / "temporal_features_5_3_4.csv"


# =========================================================
# 6. STANDARDIZED OUTPUT CSV & FIGURE PATHS (Section 9.3)
# =========================================================

EXPLORATORY_DATA_FILE = RESULTS_DIR / "Exploratory_Data.csv"
EXPLORATORY_TEMPORAL_FILE = RESULTS_DIR / "Exploratory_temporal.csv"
EXPLORATORY_DATA_CSV = EXPLORATORY_DATA_FILE
EXPLORATORY_TEMPORAL_CSV = EXPLORATORY_TEMPORAL_FILE

RESULTS_CSV = RESULTS_DIR / "results.csv"
HYPERPARAMETERS_CSV = RESULTS_DIR / "hyperparameters.csv"
FEATURE_IMPORTANCE_CSV = RESULTS_DIR / "feature_importance.csv"
COMPARISONS_CSV = RESULTS_DIR / "comparisons.csv"
EXPERIMENTS_CSV = RESULTS_DIR / "experiments.csv"
ABLATION_CSV = RESULTS_DIR / "ablation.csv"
RANKING_STABILITY_CSV = RESULTS_DIR / "ranking_stability.csv"

ROBUSTNESS_PLOT = FIGURES_DIR / "robustness_plot.png"
ABLATION_BARPLOT = FIGURES_DIR / "ablation_barplot.png"


# =========================================================
# 7. VALIDATION AND FOLD FILES (Section 5.4)
# =========================================================

VALIDATION_FOLDS_FILE = FOLDS_DIR / "validation_fold_indices_5_4.npz"

SHARED_FOLD_PATHS = {
    "standard": FOLDS_DIR / "folds_standard.json",
    "temporal": FOLDS_DIR / "folds_temporal.json",
    "spatial": FOLDS_DIR / "folds_spatial.json",
}

CV_SCHEME_MAP = {
    "temporal": ("temporal", "selection", "folds_temporal.json"),
    "spatial": ("spatial", "generalization", "folds_spatial.json"),
    "standard": ("random_diagnostic", "diagnostic", "folds_standard.json"),
}

N_FOLDS = 5
TEST_START = "2025-01-01"


# =========================================================
# 8. TARGET & FEATURES
# =========================================================

RAW_TARGET = "pm25"
SHARED_TARGET_COL = "target"
TARGET = SHARED_TARGET_COL
target = TARGET

PM25_MIN = 0
PM25_MAX = 500
STATION_TOL = 0.01
MAX_DIST = 0.25
MIN_OBS = 200
MIN_COVERAGE = 0.3
MIN_OBS_PER_STATION = 100
HIGH_AOD = 0.25

id_cols = ["id", "sensor_name", "date", "datetime_utc"]
spatial_cols = ["latitude", "longitude"]
IDENTIFIER_COLUMNS = id_cols
SPATIAL_COLUMNS = spatial_cols

predictors = [
    "temperature_celsius",
    "pressure_mb",
    "wind_u",
    "wind_v",
    "NO2",
    "CO",
    "O3",
    "AOD",
]
PREDICTORS = predictors
engineered_predictors = []
ENGINEERED_PREDICTORS = engineered_predictors

GAS = ["NO2", "CO", "O3"]
MET = ["temperature_celsius", "pressure_mb", "wind_u", "wind_v"]
SENTINEL_COLS = ["NO2", "CO", "O3"]
sentinel_col = SENTINEL_COLS
variables = predictors + ["pm25"]
KEY_VARS = [TARGET] + predictors
numerical_cols = ["latitude", "longitude"] + predictors + ["pm25"]
NUMERICAL_COLS = numerical_cols
