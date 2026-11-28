"""
Dataset Inspection Script
Weather Forecasting Using Recurrent Neural Networks (RNN, LSTM, GRU)

Performs comprehensive data inspection on the raw Jena Climate dataset
and outputs a detailed report to results/dataset_report.txt.
"""

import sys
import os
from pathlib import Path
import pandas as pd
import numpy as np

# Adjust stdout encoding on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Add src parent to sys.path to allow imports
current_dir = Path(__file__).resolve().parent
project_root = current_dir.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.config import (
    RAW_DATA_FILE,
    DATASET_REPORT_FILE,
    DATETIME_COL,
    DATETIME_FORMAT,
    TARGET_COL,
    WIND_SPEED_COLS,
    INVALID_WIND_VALUE,
)


def inspect_dataset(raw_path: Path, output_report_path: Path) -> str:
    """Inspects the raw CSV dataset and writes a comprehensive report."""
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw dataset not found at: {raw_path}")

    report_lines = []

    def log(msg=""):
        print(msg)
        report_lines.append(msg)

    log("=" * 80)
    log("  JENA CLIMATE DATASET (2009-2016) - RAW DATA INSPECTION REPORT")
    log("=" * 80)

    file_size_bytes = raw_path.stat().st_size
    file_size_mb = file_size_bytes / (1024 * 1024)
    log(f"\n[File Information]")
    log(f"  File Path:      {raw_path.resolve()}")
    log(f"  File Size:      {file_size_bytes:,} bytes ({file_size_mb:.2f} MB)")

    # Load dataset
    df = pd.read_csv(raw_path)
    rows, cols = df.shape
    log(f"\n[Dataset Dimensions]")
    log(f"  Total Rows:     {rows:,}")
    log(f"  Total Columns:  {cols}")

    # Column names & data types
    log(f"\n[Columns & Data Types]")
    log(f"  {'#':<4} {'Column Name':<20} {'Data Type':<12} {'Non-Null Count':<16} {'Null Count':<12}")
    log("  " + "-" * 66)
    null_counts = df.isnull().sum()
    for idx, col in enumerate(df.columns, start=1):
        dtype_str = str(df[col].dtype)
        non_null = df[col].notnull().sum()
        nulls = null_counts[col]
        log(f"  {idx:<4} {col:<20} {dtype_str:<12} {non_null:<16} {nulls:<12}")

    # Head and Tail (10 rows)
    log(f"\n[First 10 Rows Preview]")
    log(df.head(10).to_string())

    log(f"\n[Last 10 Rows Preview]")
    log(df.tail(10).to_string())

    # Timestamp Analysis
    log(f"\n[Datetime & Temporal Analysis]")
    if DATETIME_COL in df.columns:
        dt = pd.to_datetime(df[DATETIME_COL], format=DATETIME_FORMAT, errors="coerce")
        failed_parse = dt.isnull().sum()
        log(f"  Datetime Column:             '{DATETIME_COL}'")
        log(f"  Parsing Failed Count:        {failed_parse}")
        log(f"  Start Timestamp:             {dt.min()}")
        log(f"  End Timestamp:               {dt.max()}")
        log(f"  Chronologically Monotonic:   {dt.is_monotonic_increasing}")

        # Check time intervals
        deltas = dt.diff().dropna()
        log(f"  Observed Time Steps (deltas):")
        for delta_val, count in deltas.value_counts().head(8).items():
            log(f"    - Interval {delta_val}: {count:,} times ({count / len(deltas) * 100:.2f}%)")

        negative_deltas = (deltas < pd.Timedelta(0)).sum()
        log(f"  Negative Time Steps (backward jumps): {negative_deltas}")
    else:
        log(f"  [ERROR] Datetime column '{DATETIME_COL}' not found!")

    # Duplicates Analysis
    full_duplicates = df.duplicated().sum()
    timestamp_duplicates = df[DATETIME_COL].duplicated().sum() if DATETIME_COL in df.columns else 0
    log(f"\n[Duplicate Records Analysis]")
    log(f"  Exact Duplicate Rows (all columns):     {full_duplicates:,}")
    log(f"  Duplicate Timestamps:                   {timestamp_duplicates:,}")

    # Numerical Descriptive Statistics
    log(f"\n[Descriptive Statistics - Numerical Columns]")
    num_cols = df.select_dtypes(include=[np.number]).columns
    stats_df = df[num_cols].describe().T
    log(stats_df[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]].to_string())

    # Sensor Error & Outlier Analysis
    log(f"\n[Sensor Errors & Potential Outliers]")
    for col in WIND_SPEED_COLS:
        if col in df.columns:
            err_count = (df[col] == INVALID_WIND_VALUE).sum()
            log(f"  Column '{col}': {err_count} occurrences of {INVALID_WIND_VALUE} (sensor failure flag)")

    # Target Variable Check
    log(f"\n[Target Variable Verification]")
    if TARGET_COL in df.columns:
        t_min = df[TARGET_COL].min()
        t_max = df[TARGET_COL].max()
        t_mean = df[TARGET_COL].mean()
        t_std = df[TARGET_COL].std()
        log(f"  Target: '{TARGET_COL}'")
        log(f"  Min Temperature: {t_min:.2f} °C")
        log(f"  Max Temperature: {t_max:.2f} °C")
        log(f"  Mean Temperature: {t_mean:.2f} °C (± {t_std:.2f} °C)")
    else:
        log(f"  [ERROR] Target column '{TARGET_COL}' not found!")

    log("\n" + "=" * 80)
    log("  END OF DATASET INSPECTION REPORT")
    log("=" * 80)

    # Save to file
    output_report_path.parent.mkdir(parents=True, exist_ok=True)
    report_text = "\n".join(report_lines)
    with open(output_report_path, "w", encoding="utf-8") as f:
        f.write(report_text)

    print(f"\nReport successfully saved to: {output_report_path}")
    return report_text


if __name__ == "__main__":
    inspect_dataset(RAW_DATA_FILE, DATASET_REPORT_FILE)
