"""
Preprocessing module for Weather Forecasting RNN.

Provides reusable modular functions for:
- Loading raw Jena Climate dataset
- Cleaning duplicates, timestamps, and faulty sensor values
- Time-series resampling from 10-minute intervals to hourly frequency
- Feature selection
- Chronological splitting (Train/Val/Test)
- Scaling with MinMaxScaler (fit strictly on training data)
- Multi-step sequence generation for RNN/LSTM/GRU forecasting
- Inverse scaling of target temperature predictions
"""

import sys
from pathlib import Path
from typing import Tuple, List, Dict, Optional
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import joblib

# Add src parent to sys.path
current_dir = Path(__file__).resolve().parent
project_root = current_dir.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.config import (
    RAW_DATA_FILE,
    CLEANED_DATA_FILE,
    HOURLY_DATA_FILE,
    TRAIN_DATA_FILE,
    VAL_DATA_FILE,
    TEST_DATA_FILE,
    SEQUENCES_FILE,
    FEATURE_SCALER_FILE,
    TARGET_SCALER_FILE,
    DATETIME_COL,
    DATETIME_FORMAT,
    TARGET_COL,
    FEATURE_COLS,
    WIND_SPEED_COLS,
    INVALID_WIND_VALUE,
    RESAMPLE_FREQ,
    TRAIN_RATIO,
    VAL_RATIO,
    TEST_RATIO,
    SEQUENCE_LENGTH,
    FORECAST_HORIZON,
)


def load_raw_data(filepath: Path = RAW_DATA_FILE) -> pd.DataFrame:
    """Loads the raw Jena Climate CSV dataset."""
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Raw dataset file not found: {filepath}")
    df = pd.read_csv(filepath)
    return df


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans raw Jena Climate dataset:
    1. Parses 'Date Time' to pandas datetime.
    2. Drops exact duplicate records and duplicate timestamps.
    3. Sorts records chronologically.
    4. Replaces faulty sensor values (-9999.0 in wind speed) with linear interpolation.
    """
    cleaned = df.copy()

    # 1. Parse timestamps
    cleaned[DATETIME_COL] = pd.to_datetime(cleaned[DATETIME_COL], format=DATETIME_FORMAT)

    # 2. Handle duplicates
    # Jena dataset contains duplicate rows with identical timestamps
    cleaned = cleaned.drop_duplicates(subset=[DATETIME_COL], keep="first")

    # 3. Sort chronologically
    cleaned = cleaned.sort_values(DATETIME_COL).reset_index(drop=True)

    # 4. Handle invalid sensor error readings in wind speed
    for col in WIND_SPEED_COLS:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].replace(INVALID_WIND_VALUE, np.nan)
            cleaned[col] = cleaned[col].interpolate(method="linear")

    return cleaned


def resample_hourly(cleaned_df: pd.DataFrame, freq: str = RESAMPLE_FREQ) -> pd.DataFrame:
    """
    Resamples ~10-minute weather observations to hourly frequency.
    Aggregates numeric meteorological measurements using the mean.
    Interpolates minor missing hourly intervals to ensure an unbroken timeline.
    """
    df = cleaned_df.copy()
    df = df.set_index(DATETIME_COL)

    # Resample numeric meteorological measurements by hourly mean
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    hourly = df[numeric_cols].resample(freq).mean()

    # Linear interpolation for isolated empty hourly gaps (e.g. sensor downtime)
    hourly = hourly.interpolate(method="linear")

    # Reset index so 'Date Time' is a clean column
    hourly = hourly.reset_index()
    return hourly


def select_features(df: pd.DataFrame, feature_cols: List[str] = FEATURE_COLS) -> pd.DataFrame:
    """Selects the designated input features while retaining Date Time if present."""
    cols = [DATETIME_COL] + [c for c in feature_cols if c != DATETIME_COL and c in df.columns]
    return df[cols].copy()


def split_data_chronological(
    df: pd.DataFrame,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Splits the hourly dataset chronologically without random shuffling:
    - Train: First 70% of observations
    - Validation: Next 15% of observations
    - Test: Final 15% of observations
    """
    total_len = len(df)
    n_train = int(total_len * train_ratio)
    n_val = int(total_len * val_ratio)

    train_df = df.iloc[:n_train].copy().reset_index(drop=True)
    val_df = df.iloc[n_train : n_train + n_val].copy().reset_index(drop=True)
    test_df = df.iloc[n_train + n_val :].copy().reset_index(drop=True)

    return train_df, val_df, test_df


def fit_and_apply_scalers(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str] = FEATURE_COLS,
    target_col: str = TARGET_COL,
    save_scalers: bool = True,
    feature_scaler_path: Path = FEATURE_SCALER_FILE,
    target_scaler_path: Path = TARGET_SCALER_FILE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, MinMaxScaler, MinMaxScaler]:
    """
    Fits MinMaxScaler strictly on the TRAINING set.
    Transforms validation and test sets using the training scalers to prevent data leakage.
    Provides a separate target scaler to allow straightforward inverse transformation of temperature predictions.
    """
    # 1. Feature Scaler (fits on all chosen input features)
    feature_scaler = MinMaxScaler(feature_range=(0, 1))
    feature_scaler.fit(train_df[feature_cols])

    train_features_scaled = feature_scaler.transform(train_df[feature_cols])
    val_features_scaled = feature_scaler.transform(val_df[feature_cols])
    test_features_scaled = feature_scaler.transform(test_df[feature_cols])

    # 2. Target Scaler (fits strictly on target column of training set)
    target_scaler = MinMaxScaler(feature_range=(0, 1))
    target_scaler.fit(train_df[[target_col]])

    train_target_scaled = target_scaler.transform(train_df[[target_col]]).flatten()
    val_target_scaled = target_scaler.transform(val_df[[target_col]]).flatten()
    test_target_scaled = target_scaler.transform(test_df[[target_col]]).flatten()

    if save_scalers:
        feature_scaler_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(feature_scaler, feature_scaler_path)
        joblib.dump(target_scaler, target_scaler_path)

    return (
        train_features_scaled,
        train_target_scaled,
        val_features_scaled,
        val_target_scaled,
        test_features_scaled,
        test_target_scaled,
        feature_scaler,
        target_scaler,
    )


def generate_sequences(
    train_feats: np.ndarray,
    train_targets: np.ndarray,
    val_feats: np.ndarray,
    val_targets: np.ndarray,
    test_feats: np.ndarray,
    test_targets: np.ndarray,
    seq_len: int = SEQUENCE_LENGTH,
    horizon: int = FORECAST_HORIZON,
    use_context: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Creates 3D input sequences and 1D targets for RNN/LSTM/GRU forecasting:
    - Input shape: (samples, seq_len, num_features)
    - Target shape: (samples,)

    Boundary handling:
    - Train sequences are formed strictly within the training split.
    - If use_context=True, Val sequences prepend the last seq_len hours from Train,
      and Test sequences prepend the last seq_len hours from Val.
      This allows predicting all hours of Val and Test without target leakage,
      because targets remain strictly within their respective partition.
    """
    # 1. Train sequences (strictly internal)
    X_train, y_train = [], []
    for i in range(len(train_feats) - seq_len - horizon + 1):
        X_train.append(train_feats[i : i + seq_len])
        y_train.append(train_targets[i + seq_len + horizon - 1])
    X_train = np.array(X_train, dtype=np.float32)
    y_train = np.array(y_train, dtype=np.float32)

    # 2. Validation sequences
    if use_context:
        val_context = train_feats[-seq_len:]
        val_feats_combined = np.vstack([val_context, val_feats])
        X_val, y_val = [], []
        for i in range(len(val_feats)):
            X_val.append(val_feats_combined[i : i + seq_len])
            y_val.append(val_targets[i])
        X_val = np.array(X_val, dtype=np.float32)
        y_val = np.array(y_val, dtype=np.float32)
    else:
        X_val, y_val = [], []
        for i in range(len(val_feats) - seq_len - horizon + 1):
            X_val.append(val_feats[i : i + seq_len])
            y_val.append(val_targets[i + seq_len + horizon - 1])
        X_val = np.array(X_val, dtype=np.float32)
        y_val = np.array(y_val, dtype=np.float32)

    # 3. Test sequences
    if use_context:
        test_context = val_feats[-seq_len:]
        test_feats_combined = np.vstack([test_context, test_feats])
        X_test, y_test = [], []
        for i in range(len(test_feats)):
            X_test.append(test_feats_combined[i : i + seq_len])
            y_test.append(test_targets[i])
        X_test = np.array(X_test, dtype=np.float32)
        y_test = np.array(y_test, dtype=np.float32)
    else:
        X_test, y_test = [], []
        for i in range(len(test_feats) - seq_len - horizon + 1):
            X_test.append(test_feats[i : i + seq_len])
            y_test.append(test_targets[i + seq_len + horizon - 1])
        X_test = np.array(X_test, dtype=np.float32)
        y_test = np.array(y_test, dtype=np.float32)

    return X_train, y_train, X_val, y_val, X_test, y_test


def inverse_transform_target(
    scaled_predictions: np.ndarray,
    target_scaler_path: Optional[Path] = TARGET_SCALER_FILE,
    target_scaler: Optional[MinMaxScaler] = None,
) -> np.ndarray:
    """
    Inverse-transforms scaled temperature predictions back into actual Celsius (°C) values.
    Supports either passing a fitted target_scaler instance or loading it from disk.
    """
    if target_scaler is None:
        if target_scaler_path is None or not Path(target_scaler_path).exists():
            raise FileNotFoundError(f"Target scaler file not found at: {target_scaler_path}")
        target_scaler = joblib.load(target_scaler_path)

    preds_2d = np.array(scaled_predictions).reshape(-1, 1)
    unscaled = target_scaler.inverse_transform(preds_2d)
    return unscaled.flatten()
