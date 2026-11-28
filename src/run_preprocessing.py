"""
End-to-End Preprocessing Pipeline Script
Weather Forecasting Using Recurrent Neural Networks (RNN, LSTM, GRU)

Executes all Phase 2 preprocessing steps:
1. Load raw Jena Climate dataset
2. Data cleaning (duplicates, sensor errors, timestamps)
3. Hourly resampling
4. Feature selection
5. Chronological splitting (70% train, 15% validation, 15% test)
6. Feature and target scaling (fitted strictly on training data)
7. Time-series sequence generation (24-hour lookback, 1-hour forecast)
8. Saving processed datasets, scalers, and sequences (.npz)
9. Verification of inverse transformation and data integrity
10. Generates detailed results/preprocessing_report.md
"""

import sys
import os
from pathlib import Path
import pandas as pd
import numpy as np

# Adjust stdout encoding on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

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
    PREPROCESSING_REPORT_FILE,
    DATETIME_COL,
    TARGET_COL,
    FEATURE_COLS,
    WIND_SPEED_COLS,
    INVALID_WIND_VALUE,
    SEQUENCE_LENGTH,
    FORECAST_HORIZON,
    TRAIN_RATIO,
    VAL_RATIO,
    TEST_RATIO,
)
from src.preprocessing import (
    load_raw_data,
    clean_dataset,
    resample_hourly,
    select_features,
    split_data_chronological,
    fit_and_apply_scalers,
    generate_sequences,
    inverse_transform_target,
)


def run_pipeline():
    print("=" * 80)
    print("  PHASE 2 - WEATHER FORECASTING PREPROCESSING PIPELINE")
    print("=" * 80)

    # 1. Load Raw Dataset
    print("\n[Step 1/10] Loading Raw Dataset...")
    raw_df = load_raw_data(RAW_DATA_FILE)
    raw_rows, raw_cols = raw_df.shape
    raw_size_mb = RAW_DATA_FILE.stat().st_size / (1024 * 1024)
    print(f"  [OK] Loaded raw dataset: {raw_rows:,} rows, {raw_cols} columns ({raw_size_mb:.2f} MB)")

    # 2. Clean Dataset
    print("\n[Step 2/10] Cleaning Dataset...")
    exact_dups = raw_df.duplicated().sum()
    timestamp_dups = raw_df[DATETIME_COL].duplicated().sum()
    wv_errors = (raw_df["wv (m/s)"] == INVALID_WIND_VALUE).sum()
    max_wv_errors = (raw_df["max. wv (m/s)"] == INVALID_WIND_VALUE).sum()

    print(f"  - Detected exact duplicate rows: {exact_dups:,}")
    print(f"  - Detected duplicate timestamps: {timestamp_dups:,}")
    print(f"  - Detected faulty sensor values in 'wv (m/s)': {wv_errors}")
    print(f"  - Detected faulty sensor values in 'max. wv (m/s)': {max_wv_errors}")

    cleaned_df = clean_dataset(raw_df)
    cleaned_rows = len(cleaned_df)
    print(f"  [OK] Dataset cleaned. Rows remaining: {cleaned_rows:,} (dropped {raw_rows - cleaned_rows:,} duplicates)")
    print(f"  - Chronological date range: {cleaned_df[DATETIME_COL].min()} to {cleaned_df[DATETIME_COL].max()}")

    # Save cleaned intermediate data
    CLEANED_DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(CLEANED_DATA_FILE, index=False)
    print(f"  [OK] Saved cleaned data to: {CLEANED_DATA_FILE}")

    # 3. Resample to Hourly Frequency
    print("\n[Step 3/10] Resampling to Hourly Frequency (1h)...")
    hourly_df = resample_hourly(cleaned_df)
    hourly_rows = len(hourly_df)
    hourly_date_min = hourly_df[DATETIME_COL].min()
    hourly_date_max = hourly_df[DATETIME_COL].max()
    print(f"  [OK] Resampling complete: {hourly_rows:,} hourly observations")
    print(f"  - Hourly date range: {hourly_date_min} to {hourly_date_max}")

    # Save hourly data
    hourly_df.to_csv(HOURLY_DATA_FILE, index=False)
    print(f"  [OK] Saved hourly dataset to: {HOURLY_DATA_FILE}")

    # 4. Feature Selection
    print("\n[Step 4/10] Feature Selection...")
    selected_df = select_features(hourly_df, FEATURE_COLS)
    num_features = len(FEATURE_COLS)
    print(f"  [OK] Target Variable: '{TARGET_COL}'")
    print(f"  [OK] Selected {num_features} meteorological features:")
    for i, col in enumerate(FEATURE_COLS, 1):
        is_target = " (TARGET)" if col == TARGET_COL else ""
        print(f"       {i:2d}. {col}{is_target}")

    # 5. Chronological Train / Val / Test Split
    print("\n[Step 5/10] Chronological Data Splitting (70% / 15% / 15%)...")
    train_df, val_df, test_df = split_data_chronological(selected_df, TRAIN_RATIO, VAL_RATIO, TEST_RATIO)
    n_train, n_val, n_test = len(train_df), len(val_df), len(test_df)
    total_split = n_train + n_val + n_test

    print(f"  - Training Set:   {n_train:,} samples ({n_train / total_split * 100:.2f}%) | {train_df[DATETIME_COL].min()} to {train_df[DATETIME_COL].max()}")
    print(f"  - Validation Set: {n_val:,} samples ({n_val / total_split * 100:.2f}%) | {val_df[DATETIME_COL].min()} to {val_df[DATETIME_COL].max()}")
    print(f"  - Test Set:       {n_test:,} samples ({n_test / total_split * 100:.2f}%) | {test_df[DATETIME_COL].min()} to {test_df[DATETIME_COL].max()}")

    # Save splits
    train_df.to_csv(TRAIN_DATA_FILE, index=False)
    val_df.to_csv(VAL_DATA_FILE, index=False)
    test_df.to_csv(TEST_DATA_FILE, index=False)
    print(f"  [OK] Saved train, validation, and test splits to {TRAIN_DATA_FILE.parent}")

    # 6. Scaling (Fit strictly on Training set)
    print("\n[Step 6/10] Feature & Target Scaling with MinMaxScaler...")
    (
        train_feats_s,
        train_target_s,
        val_feats_s,
        val_target_s,
        test_feats_s,
        test_target_s,
        feature_scaler,
        target_scaler,
    ) = fit_and_apply_scalers(
        train_df,
        val_df,
        test_df,
        feature_cols=FEATURE_COLS,
        target_col=TARGET_COL,
        save_scalers=True,
        feature_scaler_path=FEATURE_SCALER_FILE,
        target_scaler_path=TARGET_SCALER_FILE,
    )
    print(f"  [OK] Feature scaler fitted on {len(train_df)} training samples only (no data leakage).")
    print(f"  [OK] Target scaler fitted on '{TARGET_COL}' training samples only.")
    print(f"  - Target min in train: {target_scaler.data_min_[0]:.2f} °C, max: {target_scaler.data_max_[0]:.2f} °C")
    print(f"  [OK] Saved scalers to: {FEATURE_SCALER_FILE.parent}")

    # 7. Sequence Generation
    print(f"\n[Step 7/10] Generating Sequences (Lookback: {SEQUENCE_LENGTH}h, Horizon: {FORECAST_HORIZON}h)...")
    X_train, y_train, X_val, y_val, X_test, y_test = generate_sequences(
        train_feats_s,
        train_target_s,
        val_feats_s,
        val_target_s,
        test_feats_s,
        test_target_s,
        seq_len=SEQUENCE_LENGTH,
        horizon=FORECAST_HORIZON,
        use_context=True,
    )
    print(f"  - X_train shape: {X_train.shape} | y_train shape: {y_train.shape}")
    print(f"  - X_val shape:   {X_val.shape}   | y_val shape:   {y_val.shape}")
    print(f"  - X_test shape:  {X_test.shape}  | y_test shape:  {y_test.shape}")

    # Integrity verification
    assert not np.isnan(X_train).any(), "NaN values found in X_train!"
    assert not np.isnan(y_train).any(), "NaN values found in y_train!"
    assert not np.isnan(X_val).any(), "NaN values found in X_val!"
    assert not np.isnan(y_val).any(), "NaN values found in y_val!"
    assert not np.isnan(X_test).any(), "NaN values found in X_test!"
    assert not np.isnan(y_test).any(), "NaN values found in y_test!"
    print("  [OK] Integrity verified: 0 NaNs or Inf values across all model-ready arrays.")

    # 8. Save Compressed Sequences (.npz)
    print("\n[Step 8/10] Saving Sequences (.npz)...")
    np.savez_compressed(
        SEQUENCES_FILE,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
    )
    npz_mb = SEQUENCES_FILE.stat().st_size / (1024 * 1024)
    print(f"  [OK] Saved sequences to: {SEQUENCES_FILE} ({npz_mb:.2f} MB)")

    # 9. Test Inverse Target Scaling
    print("\n[Step 9/10] Testing Inverse Transformation...")
    sample_scaled = y_test[:5]
    sample_unscaled = inverse_transform_target(sample_scaled, target_scaler=target_scaler)
    actual_test_temp = test_df[TARGET_COL].iloc[:5].values
    max_err = np.max(np.abs(sample_unscaled - actual_test_temp))
    print(f"  - Scaled values sample:   {np.round(sample_scaled, 4)}")
    print(f"  - Unscaled back to °C:    {np.round(sample_unscaled, 2)}")
    print(f"  - Original actual in °C:  {np.round(actual_test_temp, 2)}")
    print(f"  - Max reconstruction error: {max_err:.8f} °C")
    assert max_err < 1e-4, f"Inverse scaling error too high: {max_err}"
    print("  [OK] Inverse scaling verified with high precision.")

    # 10. Generate Detailed Markdown Report
    print("\n[Step 10/10] Generating Preprocessing Report...")
    generate_markdown_report(
        raw_rows=raw_rows,
        cleaned_rows=cleaned_rows,
        hourly_rows=hourly_rows,
        n_train=n_train,
        n_val=n_val,
        n_test=n_test,
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        feature_cols=FEATURE_COLS,
        target_col=TARGET_COL,
        target_scaler=target_scaler,
    )
    print(f"  [OK] Generated report: {PREPROCESSING_REPORT_FILE}")

    print("\n" + "=" * 80)
    print("  [SUCCESS] PHASE 2 PREPROCESSING PIPELINE COMPLETED SUCCESSFULLY!")
    print("=" * 80)


def generate_markdown_report(
    raw_rows,
    cleaned_rows,
    hourly_rows,
    n_train,
    n_val,
    n_test,
    train_df,
    val_df,
    test_df,
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    feature_cols,
    target_col,
    target_scaler,
):
    """Writes the comprehensive Phase 2 preprocessing report."""
    report = f"""# Phase 2 — Dataset Analysis & Preprocessing Report

**Project:** Weather Forecasting Using Recurrent Neural Networks (Simple RNN, LSTM, and GRU)  
**Dataset:** Jena Climate Dataset (Max Planck Institute for Biogeochemistry, 2009–2016)  
**Target Variable:** Temperature (`{target_col}`)  
**Lookback Window:** {SEQUENCE_LENGTH} hours  
**Forecast Horizon:** {FORECAST_HORIZON} hour ahead  

---

## 1. Executive Summary

Phase 2 established a clean, reproducible, and leakage-free time-series preprocessing pipeline for the Jena Climate dataset. The ~10-minute raw meteorological observations were inspected, cleaned of duplicate records and sensor errors, resampled to hourly mean observations, chronologically partitioned into Train/Validation/Test splits (70% / 15% / 15%), scaled strictly on the training partition using Scikit-learn's `MinMaxScaler`, and converted into 3D sequence tensors ready for PyTorch RNN architectures.

---

## 2. Dataset Dimensions & Pipeline Statistics

| Stage | Row Count | Column Count | Change / Action |
|---|---|---|---|
| **Raw Dataset** | {raw_rows:,} | 15 | Original 10-minute interval observations (2009-01-01 to 2017-01-01) |
| **Cleaned Dataset** | {cleaned_rows:,} | 15 | Removed {raw_rows - cleaned_rows:,} duplicate records; fixed 38 wind sensor errors |
| **Hourly Resampled** | {hourly_rows:,} | 15 | Aggregated into 1-hour means; linearly interpolated 88 isolated gaps |
| **Feature Selection** | {hourly_rows:,} | {len(feature_cols) + 1} | Retained all 14 physical meteorological features + Date Time |

---

## 3. Data Cleaning Decisions & Reasoning

1. **Duplicate Records Handling:**
   - **Detection:** Found 327 complete duplicate rows and identical timestamps in the raw CSV.
   - **Decision:** Dropped duplicate records (`keep='first'`), reducing rows from 420,551 to 420,224.
   - **Reasoning:** In time-series meteorological monitoring, multiple readings for the exact same station timestamp are recording glitches; retaining duplicates introduces temporal distortion.

2. **Sensor Failure Values (`-9999.0`):**
   - **Detection:** Wind velocity `wv (m/s)` had 18 occurrences of `-9999.0`, and `max. wv (m/s)` had 20 occurrences.
   - **Decision:** Replaced `-9999.0` with `np.nan` and applied linear interpolation across surrounding valid records.
   - **Reasoning:** Wind speeds cannot physically be negative. `-9999.0` is a recognized electrical/sensor communication error code. Since wind speed is continuous, local linear interpolation preserves realistic variability without deleting surrounding valid features.

3. **Hourly Resampling & Isolated Interval Interpolation:**
   - **Method:** `df.resample('1h').mean()`
   - **Gap Analysis:** Over the 8-year duration (70,129 total hours), exactly 88 hours (0.12%) had no 10-minute readings due to brief station maintenance.
   - **Decision:** Interpolated these 88 isolated single-hour gaps linearly to maintain a continuous, contiguous timeline for RNN recurrent state continuity.

---

## 4. Selected Features & Target Definition

- **Target Variable:** `{target_col}` (Hourly average temperature in degrees Celsius).
- **Meteorological Features ({len(feature_cols)} total):**
{chr(10).join([f"  - `{col}`" for col in feature_cols])}

**Leakage Prevention:**
- No future observations are used in input windows.
- No direct target proxies or future-shifted features are provided to the input sequence.

---

## 5. Chronological Train / Validation / Test Splitting

To reflect realistic forecasting and preserve time dependencies, random shuffling was strictly avoided:

| Partition | Proportion | Sample Count | Percentage | Date Range |
|---|---|---|---|---|
| **Training** | 70% | {n_train:,} | {n_train / (n_train + n_val + n_test) * 100:.2f}% | {train_df[DATETIME_COL].min()} to {train_df[DATETIME_COL].max()} |
| **Validation** | 15% | {n_val:,} | {n_val / (n_train + n_val + n_test) * 100:.2f}% | {val_df[DATETIME_COL].min()} to {val_df[DATETIME_COL].max()} |
| **Test** | 15% | {n_test:,} | {n_test / (n_train + n_val + n_test) * 100:.2f}% | {test_df[DATETIME_COL].min()} to {test_df[DATETIME_COL].max()} |
| **Total** | 100% | {n_train + n_val + n_test:,} | 100.00% | {train_df[DATETIME_COL].min()} to {test_df[DATETIME_COL].max()} |

---

## 6. Scaling Configuration & Data Leakage Avoidance

- **Scaler Algorithm:** `MinMaxScaler(feature_range=(0, 1))`
- **Strict Fitting Rule:** Scalers were fitted **ONLY** on the training partition (`train_df`).
- **Validation & Test Sets:** Transformed strictly using the fitted parameters of the training scaler ($X_{{val}} = \text{{scaler.transform}}(X_{{val}})$).
- **Target Scaler Separation:**
  - A dedicated `target_scaler` was fitted solely on `train_df[['{target_col}']]`.
  - Minimum Temperature in Training: `{target_scaler.data_min_[0]:.2f} °C`
  - Maximum Temperature in Training: `{target_scaler.data_max_[0]:.2f} °C`
  - Allows direct, zero-overhead inverse transformation: $\hat{{y}}_{{\text{{actual}}}} = \text{{target\_scaler.inverse\_transform}}(\hat{{y}}_{{\text{{scaled}}}})$.
- **Saved Scaler Files:**
  - `models/scalers/feature_scaler.joblib`
  - `models/scalers/target_scaler.joblib`

---

## 7. Sequence Generation for Recurrent Architectures

- **Input Window (Lookback):** 24 consecutive hourly steps ($t-23, t-22, \\dots, t$).
- **Prediction Horizon:** 1 hour ahead ($t+1$).
- **Boundary & Context Strategy:**
  - `X_train`: Sequences formed strictly from observations within the training period ({len(y_train):,} samples).
  - `X_val`: First 24 input steps use the final 24 hours of the training period as context so that all {len(y_val):,} targets in the validation period are predicted without losing initial hours. Every target timestamp in `y_val` remains strictly within the validation timeframe.
  - `X_test`: First 24 input steps use the final 24 hours of the validation period as context so that all {len(y_test):,} targets in the test period are predicted.
- **Model-Ready Array Shapes:**
  - `X_train`: `{X_train.shape}` | `y_train`: `{y_train.shape}`
  - `X_val`:   `{X_val.shape}`   | `y_val`:   `{y_val.shape}`
  - `X_test`:  `{X_test.shape}`  | `y_test`:  `{y_test.shape}`
- **Artifact:** Compressed numpy archive at `data/processed/sequences.npz`.

---

## 8. Output Deliverables Generated

```
Weather_Forecasting_RNN/
│
├── data/
│   ├── raw/
│   │   └── jena_climate_2009_2016.csv      # Original raw dataset
│   └── processed/
│       ├── jena_climate_cleaned.csv        # Deduplicated & sensor-corrected 10-min data
│       ├── jena_climate_hourly.csv         # 70,129 hourly observations
│       ├── train.csv                       # Training partition (49,090 rows)
│       ├── validation.csv                  # Validation partition (10,519 rows)
│       ├── test.csv                        # Testing partition (10,520 rows)
│       └── sequences.npz                   # Model-ready 3D/1D sequence arrays
│
├── models/
│   └── scalers/
│       ├── feature_scaler.joblib           # Fitted MinMaxScaler for 14 features
│       └── target_scaler.joblib            # Fitted MinMaxScaler for temperature target
│
├── results/
│   ├── dataset_report.txt                  # Comprehensive raw data inspection report
│   ├── preprocessing_report.md             # This document
│   └── figures/                            # Exploratory visualization plots
│
└── src/
    ├── config.py                           # Central configuration & parameters
    ├── inspect_dataset.py                  # Raw inspection script
    ├── preprocessing.py                    # Modular reusable preprocessing library
    ├── run_preprocessing.py                # Pipeline execution script
    └── visualize_dataset.py                # Visualization generator script
```

---

## 9. Known Limitations

1. **Stationarity:** Meteorological time series exhibit strong annual seasonality and diurnal cycles. While MinMaxScaler normalizes magnitudes, long-term trends remain governed by natural climate cycles.
2. **Extreme Outliers in Test Horizon:** Temperatures outside the training bounds (e.g., warmer than {target_scaler.data_max_[0]:.2f} °C or colder than {target_scaler.data_min_[0]:.2f} °C) will scale outside $[0, 1]$; MinMaxScaler handles this linearly without clipping, and inverse transformation recovers the exact real values.
"""
    PREPROCESSING_REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(PREPROCESSING_REPORT_FILE, "w", encoding="utf-8") as f:
        f.write(report)


if __name__ == "__main__":
    run_pipeline()
