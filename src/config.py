"""
Configuration module for Weather Forecasting RNN project.
Contains central paths, feature definitions, preprocessing hyperparameters,
model settings, and training configurations.
"""

from pathlib import Path

# Base Paths (relative to project root)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data Paths
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

RAW_DATA_FILE = RAW_DATA_DIR / "jena_climate_2009_2016.csv"
CLEANED_DATA_FILE = PROCESSED_DATA_DIR / "jena_climate_cleaned.csv"
HOURLY_DATA_FILE = PROCESSED_DATA_DIR / "jena_climate_hourly.csv"
TRAIN_DATA_FILE = PROCESSED_DATA_DIR / "train.csv"
VAL_DATA_FILE = PROCESSED_DATA_DIR / "validation.csv"
TEST_DATA_FILE = PROCESSED_DATA_DIR / "test.csv"
SEQUENCES_FILE = PROCESSED_DATA_DIR / "sequences.npz"

# Model & Scaler Paths
MODELS_DIR = PROJECT_ROOT / "models"
SCALERS_DIR = MODELS_DIR / "scalers"
CHECKPOINTS_DIR = MODELS_DIR / "checkpoints"
FEATURE_SCALER_FILE = SCALERS_DIR / "feature_scaler.joblib"
TARGET_SCALER_FILE = SCALERS_DIR / "target_scaler.joblib"

# Results & Figures Paths
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
DATASET_REPORT_FILE = RESULTS_DIR / "dataset_report.txt"
PREPROCESSING_REPORT_FILE = RESULTS_DIR / "preprocessing_report.md"
MODEL_COMPARISON_CSV = RESULTS_DIR / "model_architecture_comparison.csv"
MODEL_SUMMARY_TXT = RESULTS_DIR / "model_architecture_summary.txt"
EVALUATION_METRICS_CSV = RESULTS_DIR / "model_comparison_metrics.csv"
HYPERPARAMS_EXPLAINED_MD = RESULTS_DIR / "hyperparameters_explained.md"

# Dataset Column Definitions
DATETIME_COL = "Date Time"
DATETIME_FORMAT = "%d.%m.%Y %H:%M:%S"
TARGET_COL = "T (degC)"

FEATURE_COLS = [
    "p (mbar)",         # Atmospheric pressure (mbar)
    "T (degC)",         # Temperature in Celsius (Target feature)
    "Tpot (K)",         # Potential temperature (Kelvin)
    "Tdew (degC)",      # Dew point temperature (Celsius)
    "rh (%)",           # Relative humidity (%)
    "VPmax (mbar)",     # Saturation vapor pressure (mbar)
    "VPact (mbar)",     # Actual vapor pressure (mbar)
    "VPdef (mbar)",     # Vapor pressure deficit (mbar)
    "sh (g/kg)",        # Specific humidity (g/kg)
    "H2OC (mmol/mol)",  # Water vapor concentration (mmol/mol)
    "rho (g/m**3)",     # Air density (g/m^3)
    "wv (m/s)",         # Wind velocity (m/s)
    "max. wv (m/s)",    # Maximum wind velocity (m/s)
    "wd (deg)",         # Wind direction in degrees
]

# Preprocessing & Resampling
RESAMPLE_FREQ = "1h"
WIND_SPEED_COLS = ["wv (m/s)", "max. wv (m/s)"]
INVALID_WIND_VALUE = -9999.0

# Split Proportions (Chronological)
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Sequence Generation Hyperparameters
SEQUENCE_LENGTH = 24  # 24 hours lookback window
FORECAST_HORIZON = 1  # 1 hour ahead prediction target

# Phase 3 - Model Architecture Hyperparameters
DEFAULT_MODEL_CONFIG = {
    "input_size": len(FEATURE_COLS),    # 14 meteorological input features
    "sequence_length": SEQUENCE_LENGTH, # 24 hours lookback
    "hidden_size": 64,                  # Recurrent hidden dimensions
    "num_layers": 2,                    # Number of stacked recurrent layers
    "output_size": 1,                   # Predict single continuous temperature value
    "dropout": 0.2,                     # Dropout probability
    "batch_first": True,                # Input shape: (batch_size, sequence_length, num_features)
}

# Phase 4 - Training Pipeline Hyperparameters
DEFAULT_TRAIN_CONFIG = {
    "seed": 42,                         # Fixed random seed for complete reproducibility across random, numpy, torch
    "batch_size": 64,                   # Mini-batch size balancing gradient stability, generalization, and CPU cache throughput
    "learning_rate": 1e-3,              # Initial learning rate for Adam optimizer on recurrent architectures
    "weight_decay": 1e-5,               # L2 weight regularization to mitigate overfitting without overly constraining recurrent weights
    "max_epochs": 50,                   # Upper training horizon allowing convergence under early stopping
    "optimizer": "Adam",                # Adaptive moment estimation optimizer well-suited for non-stationary RNN dynamics
    "loss": "MSELoss",                  # Mean Squared Error loss standard for continuous temperature regression
    "scheduler": "ReduceLROnPlateau",   # Dynamically reduces LR when validation loss stops improving
    "scheduler_mode": "min",            # Monitor minimum validation loss
    "scheduler_factor": 0.5,            # Halves the learning rate when plateau is detected
    "scheduler_patience": 3,            # Number of non-improving validation epochs before reducing learning rate
    "early_stopping_patience": 8,       # Early stopping threshold to restore best model weights and prevent overfitting
    "gradient_clip_norm": 1.0,          # Gradient norm threshold to prevent exploding gradients in recurrent networks
    "shuffle_train": True,              # Shuffling training sequences prevents sample-order bias during mini-batch SGD
    "shuffle_val": False,               # Sequential validation preserving chronological consistency for evaluation
    "shuffle_test": False,              # Sequential testing preserving chronological consistency for evaluation
    "device": "auto",                   # Auto-selects CUDA GPU if available, falls back to CPU
}
