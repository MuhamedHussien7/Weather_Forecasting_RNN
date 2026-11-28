# Phase 2 — Dataset Analysis & Preprocessing Report

**Project:** Weather Forecasting Using Recurrent Neural Networks (Simple RNN, LSTM, and GRU)  
**Dataset:** Jena Climate Dataset (Max Planck Institute for Biogeochemistry, 2009–2016)  
**Target Variable:** Temperature (`T (degC)`)  
**Lookback Window:** 24 hours  
**Forecast Horizon:** 1 hour ahead  

---

## 1. Executive Summary

Phase 2 established a clean, reproducible, and leakage-free time-series preprocessing pipeline for the Jena Climate dataset. The ~10-minute raw meteorological observations were inspected, cleaned of duplicate records and sensor errors, resampled to hourly mean observations, chronologically partitioned into Train/Validation/Test splits (70% / 15% / 15%), scaled strictly on the training partition using Scikit-learn's `MinMaxScaler`, and converted into 3D sequence tensors ready for PyTorch RNN architectures.

---

## 2. Dataset Dimensions & Pipeline Statistics

| Stage | Row Count | Column Count | Change / Action |
|---|---|---|---|
| **Raw Dataset** | 420,551 | 15 | Original 10-minute interval observations (2009-01-01 to 2017-01-01) |
| **Cleaned Dataset** | 420,224 | 15 | Removed 327 duplicate records; fixed 38 wind sensor errors |
| **Hourly Resampled** | 70,129 | 15 | Aggregated into 1-hour means; linearly interpolated 88 isolated gaps |
| **Feature Selection** | 70,129 | 15 | Retained all 14 physical meteorological features + Date Time |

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

- **Target Variable:** `T (degC)` (Hourly average temperature in degrees Celsius).
- **Meteorological Features (14 total):**
  - `p (mbar)`
  - `T (degC)`
  - `Tpot (K)`
  - `Tdew (degC)`
  - `rh (%)`
  - `VPmax (mbar)`
  - `VPact (mbar)`
  - `VPdef (mbar)`
  - `sh (g/kg)`
  - `H2OC (mmol/mol)`
  - `rho (g/m**3)`
  - `wv (m/s)`
  - `max. wv (m/s)`
  - `wd (deg)`

**Leakage Prevention:**
- No future observations are used in input windows.
- No direct target proxies or future-shifted features are provided to the input sequence.

---

## 5. Chronological Train / Validation / Test Splitting

To reflect realistic forecasting and preserve time dependencies, random shuffling was strictly avoided:

| Partition | Proportion | Sample Count | Percentage | Date Range |
|---|---|---|---|---|
| **Training** | 70% | 49,090 | 70.00% | 2009-01-01 00:00:00 to 2014-08-08 09:00:00 |
| **Validation** | 15% | 10,519 | 15.00% | 2014-08-08 10:00:00 to 2015-10-20 16:00:00 |
| **Test** | 15% | 10,520 | 15.00% | 2015-10-20 17:00:00 to 2017-01-01 00:00:00 |
| **Total** | 100% | 70,129 | 100.00% | 2009-01-01 00:00:00 to 2017-01-01 00:00:00 |

---

## 6. Scaling Configuration & Data Leakage Avoidance

- **Scaler Algorithm:** `MinMaxScaler(feature_range=(0, 1))`
- **Strict Fitting Rule:** Scalers were fitted **ONLY** on the training partition (`train_df`).
- **Validation & Test Sets:** Transformed strictly using the fitted parameters of the training scaler ($X_{val} = 	ext{scaler.transform}(X_{val})$).
- **Target Scaler Separation:**
  - A dedicated `target_scaler` was fitted solely on `train_df[['T (degC)']]`.
  - Minimum Temperature in Training: `-22.65 °C`
  - Maximum Temperature in Training: `35.52 °C`
  - Allows direct, zero-overhead inverse transformation: $\hat{y}_{	ext{actual}} = 	ext{target\_scaler.inverse\_transform}(\hat{y}_{	ext{scaled}})$.
- **Saved Scaler Files:**
  - `models/scalers/feature_scaler.joblib`
  - `models/scalers/target_scaler.joblib`

---

## 7. Sequence Generation for Recurrent Architectures

- **Input Window (Lookback):** 24 consecutive hourly steps ($t-23, t-22, \dots, t$).
- **Prediction Horizon:** 1 hour ahead ($t+1$).
- **Boundary & Context Strategy:**
  - `X_train`: Sequences formed strictly from observations within the training period (49,066 samples).
  - `X_val`: First 24 input steps use the final 24 hours of the training period as context so that all 10,519 targets in the validation period are predicted without losing initial hours. Every target timestamp in `y_val` remains strictly within the validation timeframe.
  - `X_test`: First 24 input steps use the final 24 hours of the validation period as context so that all 10,520 targets in the test period are predicted.
- **Model-Ready Array Shapes:**
  - `X_train`: `(49066, 24, 14)` | `y_train`: `(49066,)`
  - `X_val`:   `(10519, 24, 14)`   | `y_val`:   `(10519,)`
  - `X_test`:  `(10520, 24, 14)`  | `y_test`:  `(10520,)`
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
2. **Extreme Outliers in Test Horizon:** Temperatures outside the training bounds (e.g., warmer than 35.52 °C or colder than -22.65 °C) will scale outside $[0, 1]$; MinMaxScaler handles this linearly without clipping, and inverse transformation recovers the exact real values.
