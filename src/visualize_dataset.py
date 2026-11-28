"""
Visualization Script
Weather Forecasting Using Recurrent Neural Networks (RNN, LSTM, GRU)

Generates professional, publication-quality figures saved into results/figures/:
1. Temperature across the entire 8-year timeline (2009-2016)
2. Temperature over a representative shorter period (showing diurnal cycles)
3. Hourly temperature distribution and density
4. Correlation heatmap of meteorological features
5. Missing values and faulty sensor readings (-9999) analysis
6. Chronological Train / Validation / Test split timeline
7. Example 24-hour lookback input sequence and 1-hour ahead prediction target
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend to avoid Tkinter GUI requirements
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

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
    HOURLY_DATA_FILE,
    TRAIN_DATA_FILE,
    VAL_DATA_FILE,
    TEST_DATA_FILE,
    SEQUENCES_FILE,
    TARGET_SCALER_FILE,
    FIGURES_DIR,
    DATETIME_COL,
    TARGET_COL,
    FEATURE_COLS,
    WIND_SPEED_COLS,
    INVALID_WIND_VALUE,
    SEQUENCE_LENGTH,
    FORECAST_HORIZON,
)
from src.preprocessing import inverse_transform_target

# Configure Matplotlib styling
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
plt.rcParams["axes.edgecolor"] = "#cccccc"
plt.rcParams["axes.linewidth"] = 0.8


def plot_01_full_timeline(hourly_df: pd.DataFrame, output_dir: Path):
    """Plot 1: Temperature over the entire 8-year time period."""
    fig, ax = plt.subplots(figsize=(14, 5), dpi=200)

    ax.plot(
        hourly_df[DATETIME_COL],
        hourly_df[TARGET_COL],
        color="#1f77b4",
        linewidth=0.6,
        alpha=0.85,
        label="Hourly Temperature (°C)",
    )

    # 30-day moving average to highlight annual seasonality
    rolling_30d = hourly_df[TARGET_COL].rolling(window=24 * 30, center=True).mean()
    ax.plot(
        hourly_df[DATETIME_COL],
        rolling_30d,
        color="#d62728",
        linewidth=1.8,
        label="30-Day Moving Average",
    )

    ax.set_title("Jena Climate Dataset (2009–2016) — Hourly Temperature Timeline", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Date", fontsize=11, fontweight="bold")
    ax.set_ylabel("Temperature (°C)", fontsize=11, fontweight="bold")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_xlim(hourly_df[DATETIME_COL].min(), hourly_df[DATETIME_COL].max())
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)
    plt.tight_layout()

    out_path = output_dir / "01_temperature_full_timeline.png"
    plt.savefig(out_path)
    plt.close()
    print(f"  [OK] Saved: {out_path.name}")


def plot_02_representative_period(hourly_df: pd.DataFrame, output_dir: Path):
    """Plot 2: Temperature over a representative shorter period (July 2014, showing diurnal cycle)."""
    fig, ax = plt.subplots(figsize=(12, 5), dpi=200)

    # Filter a 14-day summer window (July 1 to July 14, 2014)
    start_dt = pd.to_datetime("2014-07-01 00:00:00")
    end_dt = pd.to_datetime("2014-07-15 00:00:00")
    mask = (hourly_df[DATETIME_COL] >= start_dt) & (hourly_df[DATETIME_COL] <= end_dt)
    subset = hourly_df[mask]

    ax.plot(
        subset[DATETIME_COL],
        subset[TARGET_COL],
        color="#ff7f0e",
        linewidth=1.8,
        marker="o",
        markersize=3,
        label="Hourly Temperature (°C)",
    )

    ax.set_title("Representative 14-Day Temperature Sequence (July 1–15, 2014) — Diurnal Cycle", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Date & Time", fontsize=11, fontweight="bold")
    ax.set_ylabel("Temperature (°C)", fontsize=11, fontweight="bold")
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.xaxis.set_minor_locator(mdates.HourLocator(byhour=[6, 12, 18]))
    ax.legend(loc="upper right", frameon=True)
    plt.tight_layout()

    out_path = output_dir / "02_temperature_representative_period.png"
    plt.savefig(out_path)
    plt.close()
    print(f"  [OK] Saved: {out_path.name}")


def plot_03_temperature_distribution(hourly_df: pd.DataFrame, output_dir: Path):
    """Plot 3: Hourly temperature distribution with KDE, median, mean, and quantiles."""
    fig, ax = plt.subplots(figsize=(10, 5), dpi=200)

    temps = hourly_df[TARGET_COL].dropna()
    mean_val = temps.mean()
    median_val = temps.median()
    std_val = temps.std()

    sns.histplot(temps, bins=60, kde=True, color="#2ca02c", ax=ax, stat="density", alpha=0.6)

    ax.axvline(mean_val, color="#d62728", linestyle="--", linewidth=1.8, label=f"Mean: {mean_val:.2f} °C")
    ax.axvline(median_val, color="#1f77b4", linestyle="-.", linewidth=1.8, label=f"Median: {median_val:.2f} °C")
    ax.axvline(mean_val - std_val, color="#7f7f7f", linestyle=":", linewidth=1.2, label=f"±1 Std ({std_val:.2f} °C)")
    ax.axvline(mean_val + std_val, color="#7f7f7f", linestyle=":", linewidth=1.2)

    ax.set_title("Distribution of Hourly Temperature (2009–2016)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Temperature (°C)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Density", fontsize=11, fontweight="bold")
    ax.legend(loc="upper right", frameon=True)
    plt.tight_layout()

    out_path = output_dir / "03_hourly_temperature_distribution.png"
    plt.savefig(out_path)
    plt.close()
    print(f"  [OK] Saved: {out_path.name}")


def plot_04_correlation_heatmap(hourly_df: pd.DataFrame, output_dir: Path):
    """Plot 4: Correlation heatmap of selected meteorological features."""
    fig, ax = plt.subplots(figsize=(12, 10), dpi=200)

    corr = hourly_df[FEATURE_COLS].corr()

    # Shorten labels for clean display
    display_names = {
        "p (mbar)": "p",
        "T (degC)": "T (Target)",
        "Tpot (K)": "Tpot",
        "Tdew (degC)": "Tdew",
        "rh (%)": "rh",
        "VPmax (mbar)": "VPmax",
        "VPact (mbar)": "VPact",
        "VPdef (mbar)": "VPdef",
        "sh (g/kg)": "sh",
        "H2OC (mmol/mol)": "H2OC",
        "rho (g/m**3)": "rho",
        "wv (m/s)": "wv",
        "max. wv (m/s)": "max_wv",
        "wd (deg)": "wd",
    }
    corr_renamed = corr.rename(index=display_names, columns=display_names)

    mask = np.triu(np.ones_like(corr_renamed, dtype=bool))

    cmap = sns.diverging_palette(230, 20, as_cmap=True)
    sns.heatmap(
        corr_renamed,
        mask=mask,
        cmap=cmap,
        vmax=1.0,
        vmin=-1.0,
        center=0,
        annot=True,
        fmt=".2f",
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8, "label": "Pearson Correlation Coefficient"},
        ax=ax,
        annot_kws={"size": 8},
    )

    ax.set_title("Correlation Heatmap of Selected Weather Features", fontsize=14, fontweight="bold", pad=15)
    plt.tight_layout()

    out_path = output_dir / "04_feature_correlation_heatmap.png"
    plt.savefig(out_path)
    plt.close()
    print(f"  [OK] Saved: {out_path.name}")


def plot_05_data_quality(output_dir: Path):
    """Plot 5: Visualizes data cleaning decisions (sensor -9999 correction and duplicate count)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=200)

    # 1. Bar plot of data quality issues
    categories = ["Exact Duplicate\nRows", "Duplicate\nTimestamps", "Wind Speed\n-9999 Errors", "Max Wind Speed\n-9999 Errors"]
    counts = [327, 327, 18, 20]
    colors = ["#1f77b4", "#aec7e8", "#ff7f0e", "#d62728"]

    bars = ax1.bar(categories, counts, color=colors, width=0.55, edgecolor="#333333", linewidth=0.8)
    for bar in bars:
        h = bar.get_height()
        ax1.annotate(f"{h}", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontweight="bold")

    ax1.set_title("Detected Raw Data Quality Anomalies", fontsize=12, fontweight="bold", pad=10)
    ax1.set_ylabel("Count of Records", fontsize=10, fontweight="bold")
    ax1.set_ylim(0, 380)

    # 2. Hourly timeline completeness
    stages = ["Raw (10-min)", "Cleaned (10-min)", "Resampled (1-hour)"]
    records = [420551, 420224, 70129]
    bar_colors = ["#9467bd", "#8c564b", "#2ca02c"]
    bars2 = ax2.bar(stages, records, color=bar_colors, width=0.55, edgecolor="#333333", linewidth=0.8)
    for bar in bars2:
        h = bar.get_height()
        ax2.annotate(f"{h:,}", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 4), textcoords="offset points", ha="center", va="bottom", fontweight="bold")

    ax2.set_title("Dataset Row Count Transformation Across Pipeline", fontsize=12, fontweight="bold", pad=10)
    ax2.set_ylabel("Total Observations", fontsize=10, fontweight="bold")
    ax2.set_ylim(0, 480000)

    plt.tight_layout()
    out_path = output_dir / "05_missing_and_invalid_values.png"
    plt.savefig(out_path)
    plt.close()
    print(f"  [OK] Saved: {out_path.name}")


def plot_06_train_val_test_split(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, output_dir: Path):
    """Plot 6: Chronological Train / Validation / Test split timeline."""
    fig, ax = plt.subplots(figsize=(14, 5), dpi=200)

    # Plot 24h rolling mean to make the split timeline clean and readable
    train_rolling = train_df[TARGET_COL].rolling(24).mean()
    val_rolling = val_df[TARGET_COL].rolling(24).mean()
    test_rolling = test_df[TARGET_COL].rolling(24).mean()

    ax.plot(train_df[DATETIME_COL], train_rolling, color="#1f77b4", linewidth=1.2, label=f"Train (70%): {len(train_df):,} hrs")
    ax.plot(val_df[DATETIME_COL], val_rolling, color="#ff7f0e", linewidth=1.2, label=f"Validation (15%): {len(val_df):,} hrs")
    ax.plot(test_df[DATETIME_COL], test_rolling, color="#2ca02c", linewidth=1.2, label=f"Test (15%): {len(test_df):,} hrs")

    # Split boundaries
    val_start = val_df[DATETIME_COL].min()
    test_start = test_df[DATETIME_COL].min()
    ax.axvline(val_start, color="#333333", linestyle="--", linewidth=1.5, alpha=0.7)
    ax.axvline(test_start, color="#333333", linestyle="--", linewidth=1.5, alpha=0.7)

    # Annotation boxes
    ax.text(train_df[DATETIME_COL].iloc[len(train_df) // 2], 30, "TRAIN (70%)\n2009-01 to 2014-08", ha="center", fontsize=10, fontweight="bold", bbox=dict(boxstyle="round,pad=0.3", fc="#e6f2ff", ec="#1f77b4"))
    ax.text(val_df[DATETIME_COL].iloc[len(val_df) // 2], 30, "VAL (15%)\n2014-08 to 2015-10", ha="center", fontsize=9, fontweight="bold", bbox=dict(boxstyle="round,pad=0.3", fc="#fff2e6", ec="#ff7f0e"))
    ax.text(test_df[DATETIME_COL].iloc[len(test_df) // 2], 30, "TEST (15%)\n2015-10 to 2017-01", ha="center", fontsize=9, fontweight="bold", bbox=dict(boxstyle="round,pad=0.3", fc="#e6ffe6", ec="#2ca02c"))

    ax.set_title("Chronological Train (70%) / Validation (15%) / Test (15%) Partitioning", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Date", fontsize=11, fontweight="bold")
    ax.set_ylabel("Temperature (°C) [24h Rolling Mean]", fontsize=11, fontweight="bold")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="lower left", frameon=True)
    plt.tight_layout()

    out_path = output_dir / "06_train_val_test_split.png"
    plt.savefig(out_path)
    plt.close()
    print(f"  [OK] Saved: {out_path.name}")


def plot_07_sequence_example(output_dir: Path):
    """Plot 7: Actual 24-hour input sequence window and 1-hour ahead prediction target."""
    fig, ax = plt.subplots(figsize=(11, 5), dpi=200)

    # Load sequence from npz and inverse-transform to real temperature
    data = np.load(SEQUENCES_FILE)
    X_test = data["X_test"]
    y_test = data["y_test"]

    # Choose a clear diurnal sequence (sample 100)
    sample_idx = 100
    seq_scaled = X_test[sample_idx]  # shape (24, 14)
    target_scaled = y_test[sample_idx]  # scalar

    # Feature index for T (degC)
    t_feat_idx = FEATURE_COLS.index(TARGET_COL)
    seq_t_scaled = seq_scaled[:, t_feat_idx]

    # Inverse-transform to Celsius
    seq_t_celsius = inverse_transform_target(seq_t_scaled, target_scaler_path=TARGET_SCALER_FILE)
    target_celsius = inverse_transform_target(np.array([target_scaled]), target_scaler_path=TARGET_SCALER_FILE)[0]

    hours_input = np.arange(1, 25)
    hour_target = 25

    # Plot input window
    ax.plot(hours_input, seq_t_celsius, color="#1f77b4", marker="o", linewidth=2.0, markersize=5, label="Input Window: 24 Previous Hours (t-23 ... t)")

    # Plot forecast target
    ax.scatter([hour_target], [target_celsius], color="#d62728", s=120, zorder=5, label=f"Forecast Target: 1 Hour Ahead (t+1)\nValue: {target_celsius:.2f} °C")
    ax.plot([24, hour_target], [seq_t_celsius[-1], target_celsius], color="#d62728", linestyle="--", linewidth=1.5, alpha=0.7)

    # Shaded input region
    ax.axvspan(0.5, 24.5, color="#1f77b4", alpha=0.08, label="Input Context Period (24 Hours)")

    ax.set_title("Recurrent Neural Network Forecasting Setup — Lookback Window & Target", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Hourly Step Relative to Sequence Start", fontsize=11, fontweight="bold")
    ax.set_ylabel("Temperature (°C)", fontsize=11, fontweight="bold")
    ax.set_xticks(list(range(1, 26)))
    ax.legend(loc="upper left", frameon=True)
    plt.tight_layout()

    out_path = output_dir / "07_sequence_window_example.png"
    plt.savefig(out_path)
    plt.close()
    print(f"  [OK] Saved: {out_path.name}")


def generate_all_visualizations():
    print("=" * 80)
    print("  GENERATING PHASE 2 VISUALIZATIONS")
    print("=" * 80)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # Load hourly and split datasets
    print("\nLoading datasets for visualization...")
    hourly_df = pd.read_csv(HOURLY_DATA_FILE)
    hourly_df[DATETIME_COL] = pd.to_datetime(hourly_df[DATETIME_COL])

    train_df = pd.read_csv(TRAIN_DATA_FILE)
    train_df[DATETIME_COL] = pd.to_datetime(train_df[DATETIME_COL])

    val_df = pd.read_csv(VAL_DATA_FILE)
    val_df[DATETIME_COL] = pd.to_datetime(val_df[DATETIME_COL])

    test_df = pd.read_csv(TEST_DATA_FILE)
    test_df[DATETIME_COL] = pd.to_datetime(test_df[DATETIME_COL])

    print("\nRendering plots...")
    plot_01_full_timeline(hourly_df, FIGURES_DIR)
    plot_02_representative_period(hourly_df, FIGURES_DIR)
    plot_03_temperature_distribution(hourly_df, FIGURES_DIR)
    plot_04_correlation_heatmap(hourly_df, FIGURES_DIR)
    plot_05_data_quality(FIGURES_DIR)
    plot_06_train_val_test_split(train_df, val_df, test_df, FIGURES_DIR)
    plot_07_sequence_example(FIGURES_DIR)

    print("\n" + "=" * 80)
    print("  [SUCCESS] ALL 7 VISUALIZATIONS GENERATED SUCCESSFULLY!")
    print("=" * 80)


if __name__ == "__main__":
    generate_all_visualizations()
