# Weather Forecasting Using Recurrent Neural Networks

## Project Description

This project explores the use of Recurrent Neural Network architectures for weather forecasting using the **Jena Climate Dataset (2009–2016)**. The project is implemented in **Python** using the **PyTorch** deep learning framework.

The goal is to compare the performance of three RNN variants — **Simple RNN**, **LSTM**, and **GRU** — on a multivariate time series forecasting task, predicting future weather conditions based on historical climate observations.

## Objectives

- Analyze and preprocess the Jena Climate Dataset.
- Implement and train three recurrent neural network architectures:
  - **Simple RNN** (Vanilla RNN)
  - **Long Short-Term Memory (LSTM)**
  - **Gated Recurrent Unit (GRU)**
- Compare model performance using appropriate evaluation metrics (MAE, RMSE, R²).
- Visualize predictions against actual values.
- Document findings and insights.

## Dataset

**Jena Climate Dataset** — recorded by the Max Planck Institute for Biogeochemistry in Jena, Germany.

- **Time span:** January 2009 – December 2016
- **Recording interval:** Every 10 minutes
- **Features:** 14 meteorological variables including temperature, pressure, humidity, wind speed, and more
- **Total records:** 420,551 observations
- **File size:** 41.16 MB (43,164,220 bytes)

The original raw dataset is located at: `data/raw/jena_climate_2009_2016.csv`

## Project Structure

```
Weather_Forecasting_RNN/
│
├── data/
│   ├── raw/
│   │   └── jena_climate_2009_2016.csv    # Original raw dataset (420,551 rows)
│   │
│   └── processed/
│       ├── jena_climate_cleaned.csv      # Cleaned 10-minute dataset (420,224 rows)
│       ├── jena_climate_hourly.csv       # Resampled hourly dataset (70,129 rows)
│       ├── train.csv                     # Training split (49,090 rows, 70%)
│       ├── validation.csv                # Validation split (10,519 rows, 15%)
│       ├── test.csv                      # Testing split (10,520 rows, 15%)
│       └── sequences.npz                 # Model-ready 3D sequences & targets
│
├── models/
│   ├── __init__.py                       # Package exports
│   ├── rnn_model.py                      # Simple RNN (Vanilla) implementation
│   ├── lstm_model.py                     # Long Short-Term Memory implementation
│   ├── gru_model.py                      # Gated Recurrent Unit implementation
│   ├── model_factory.py                  # Factory creation interface
│   └── scalers/
│       ├── feature_scaler.joblib         # Fitted MinMaxScaler for 14 input features
│       └── target_scaler.joblib          # Fitted MinMaxScaler for temperature target
│
├── results/
│   ├── dataset_report.txt                # Raw data quality and statistical inspection
│   ├── preprocessing_report.md           # Preprocessing pipeline summary report
│   ├── model_architecture_comparison.csv # Architecture parameter comparison
│   ├── model_architecture_summary.txt    # Detailed architectural text summaries
│   └── figures/                          # Exploratory data visualizations
│       ├── 01_temperature_full_timeline.png
│       ├── 02_temperature_representative_period.png
│       ├── 03_hourly_temperature_distribution.png
│       ├── 04_feature_correlation_heatmap.png
│       ├── 05_missing_and_invalid_values.png
│       ├── 06_train_val_test_split.png
│       └── 07_sequence_window_example.png
│
├── notebooks/                            # Jupyter notebooks for interactive analysis
│
├── src/                                  # Source code
│   ├── __init__.py
│   ├── check_environment.py              # Environment verification script
│   ├── config.py                         # Central configuration parameters & paths
│   ├── inspect_dataset.py                # Dataset inspection & report generator
│   ├── preprocessing.py                  # Modular data preprocessing library
│   ├── run_preprocessing.py              # End-to-end preprocessing pipeline script
│   ├── visualize_dataset.py              # Figure generation script
│   ├── model_utils.py                    # Device selection, parameter counting, summaries
│   └── test_models.py                    # 10-test model verification suite
│
├── .venv/                                # Python virtual environment
├── requirements.txt                      # Project dependencies
├── .gitignore                            # Git exclusions
└── README.md                             # Project documentation
```

## Technologies Used

| Technology     | Purpose                              |
|----------------|--------------------------------------|
| Python 3.13    | Programming language                 |
| PyTorch        | Deep learning framework              |
| Pandas         | Data loading and manipulation        |
| NumPy          | Numerical computations               |
| Matplotlib     | Data visualization                   |
| Seaborn        | Statistical data visualization       |
| Scikit-learn   | Preprocessing and evaluation metrics |
| Joblib         | Scaler serialization                 |
| Jupyter        | Interactive notebooks                |
| Streamlit      | Interactive web dashboard            |

---

## Phase 2: Dataset Analysis & Preprocessing

Phase 2 prepares the raw Jena Climate dataset for deep learning sequence modeling.

### 1. Data Cleaning
- **Duplicate Records:** Detected and dropped 327 exact duplicate rows and timestamps, reducing 420,551 records to 420,224.
- **Sensor Glitches:** Fixed 38 instances of `-9999.0` sensor errors (18 in `wv (m/s)` and 20 in `max. wv (m/s)`) via local linear interpolation.
- **Chronological Order:** Sorted all observations strictly by datetime.

### 2. Hourly Resampling
- Aggregated 10-minute records to **1-hour** mean observations (`70,129` total hours from 2009-01-01 to 2017-01-01).
- Interpolated 88 isolated empty single-hour intervals to ensure an unbroken, contiguous timeline.

### 3. Feature Selection & Target Definition
- **Target Variable:** `T (degC)` (temperature in Celsius).
- **Input Features (14 total):** `p (mbar)`, `T (degC)`, `Tpot (K)`, `Tdew (degC)`, `rh (%)`, `VPmax (mbar)`, `VPact (mbar)`, `VPdef (mbar)`, `sh (g/kg)`, `H2OC (mmol/mol)`, `rho (g/m**3)`, `wv (m/s)`, `max. wv (m/s)`, `wd (deg)`.

### 4. Chronological Splitting (No Random Shuffling)
- **Train (70%):** 49,090 hours (`2009-01-01 00:00:00` to `2014-08-08 09:00:00`)
- **Validation (15%):** 10,519 hours (`2014-08-08 10:00:00` to `2015-10-20 16:00:00`)
- **Test (15%):** 10,520 hours (`2015-10-20 17:00:00` to `2017-01-01 00:00:00`)

### 5. Scaling & Leakage Prevention
- Scaled using Scikit-learn's `MinMaxScaler(feature_range=(0, 1))`.
- **Strict Rule:** Scalers were fitted **ONLY on the training partition**. Validation and test data were transformed using the training scaler parameters.
- A dedicated `target_scaler.joblib` was fitted on `T (degC)` to enable exact inverse transformation back to real Celsius degrees.

### 6. Sequence Generation
- **Lookback Window:** 24 hours ($t-23, \dots, t$).
- **Forecast Horizon:** 1 hour ahead ($t+1$).
- **Array Shapes:**
  - `X_train`: `(49066, 24, 14)` | `y_train`: `(49066,)`
  - `X_val`:   `(10519, 24, 14)` | `y_val`:   `(10519,)`
  - `X_test`:  `(10520, 24, 14)` | `y_test`:  `(10520,)`
- Saved in compressed format at `data/processed/sequences.npz`.

---

## Phase 3: Deep Learning Model Implementation

Phase 3 implements three foundational recurrent neural network architectures in **PyTorch** for multivariate time-series temperature forecasting.

### 1. Architectures Description & Comparison

| Feature | Simple RNN | LSTM (Long Short-Term Memory) | GRU (Gated Recurrent Unit) |
|---|---|---|---|
| **PyTorch Module** | `torch.nn.RNN` | `torch.nn.LSTM` | `torch.nn.GRU` |
| **Gating Mechanism** | None (Single tanh state) | 3 Gates (Input, Forget, Output) | 2 Gates (Reset, Update) |
| **Memory State** | Hidden state $h_t$ | Hidden state $h_t$ & Cell state $c_t$ | Hidden state $h_t$ |
| **Vanishing Gradients** | Vulnerable across longer horizons | Mitigated via additive cell state | Mitigated via update gate |
| **Computational Cost** | Lowest / Fastest | Highest (4 matrix multiplications/step) | Moderate (3 matrix multiplications/step) |
| **Trainable Parameters** *(at defaults)* | **13,505** | **53,825** | **40,385** |

#### Why Each Architecture is Included:
- **Simple RNN (Baseline):** Serves as the classic recurrent baseline to quantify the performance gain provided by gated memory units.
- **LSTM:** The standard reference in sequential modeling, specifically designed to eliminate vanishing gradients through its dedicated error carousel (cell state $c_t$) and forget gates.
- **GRU:** A streamlined modern alternative that merges the hidden and cell states into a single representation, evaluating whether a more parameter-efficient architecture can match or exceed LSTM accuracy on weather observations.

### 2. Unified Tensor Interface
All three architectures share an identical, drop-in replacement API:
- **Input Tensor Shape:** `[batch_size, sequence_length, num_features]` $\rightarrow$ `[32, 24, 14]`
- **Output Tensor Shape:** `[batch_size, output_size]` $\rightarrow$ `[32, 1]` (scalar temperature forecast)
- Supports arbitrary dynamic batch sizes ($1, 16, 32, \dots$) and variable lookback sequence lengths.

### 3. Model Hyperparameters
Configured centrally in `src/config.py`:
```python
DEFAULT_MODEL_CONFIG = {
    "input_size": 14,         # 14 meteorological features
    "sequence_length": 24,    # 24 previous hourly steps
    "hidden_size": 64,        # Recurrent hidden units
    "num_layers": 2,          # Number of stacked recurrent layers
    "output_size": 1,         # Predict 1 continuous temperature value
    "dropout": 0.2,           # Dropout rate (applied between layers and before FC)
    "batch_first": True,      # Tensor dimension order: (batch, seq, feature)
}
```

### 4. Model Factory Creation Example
Models can be instantiated through `create_model`:
```python
from models.model_factory import create_model

# Create an LSTM model
lstm_model = create_model(
    "lstm",
    input_size=14,
    hidden_size=64,
    num_layers=2,
    dropout=0.2,
    output_size=1
)

# Create a GRU model
gru_model = create_model("gru", hidden_size=64, num_layers=2)

# Create a Simple RNN model
rnn_model = create_model("rnn", hidden_size=64, num_layers=2)
```

### 5. Running the Model Verification Suite
Run the 10-test verification suite to validate model initialization, forward pass, output shape, variable batch sizes, sequence lengths, dimension rejection, differentiability, and device compatibility:

```bash
python src/test_models.py
```

### 6. Architecture Comparison Artifacts
- **CSV:** [results/model_architecture_comparison.csv](file:///C:/Users/moham/Downloads/Weather_Forecasting_RNN/results/model_architecture_comparison.csv)
- **Text Summary:** [results/model_architecture_summary.txt](file:///C:/Users/moham/Downloads/Weather_Forecasting_RNN/results/model_architecture_summary.txt)

---

## Project Status

- [x] Phase 1 — Environment Setup (Complete)
- [x] Phase 2 — Dataset Analysis & Preprocessing (Complete)
- [x] Phase 3 — Deep Learning Model Implementation (Complete)
- [x] Phase 4 — Model Training & Evaluation (Simple RNN, LSTM, GRU) (Complete)
- [x] Phase 5 — Visualization, Error Analysis & Gradio Dashboard (Complete)

## License

This project is developed for academic and educational purposes.
