"""
Evaluation and Benchmarking Pipeline for Weather Forecasting RNN Models.

Evaluates trained Simple RNN, LSTM, and GRU models against the test partition:
- Loads best checkpoint per architecture from models/checkpoints/{model_name}_best.pt
- Generates predictions across test and validation sets
- Inverse-transforms predictions and targets to real degrees Celsius (°C)
- Computes standard regression metrics in real units: MAE, RMSE, MSE, and R²
- Evaluates a naive persistence baseline (T(t+1) = T(t)) for meteorological benchmarking
- Exports:
  - results/test_predictions_{model_name}.csv
  - results/metrics_{model_name}.json
  - results/model_comparison_metrics.csv (comparative performance table)
"""

import sys
import json
from pathlib import Path
from typing import Dict, Any, Tuple, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# Adjust stdout encoding on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Add project root to sys.path
current_dir = Path(__file__).resolve().parent
project_root = current_dir.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.config import (
    SEQUENCES_FILE,
    CHECKPOINTS_DIR,
    RESULTS_DIR,
    TARGET_SCALER_FILE,
    FEATURE_COLS,
    TARGET_COL,
    EVALUATION_METRICS_CSV,
)
from models.model_factory import create_model
from src.model_utils import count_parameters


def calculate_metrics(y_true_celsius: np.ndarray, y_pred_celsius: np.ndarray) -> Dict[str, float]:
    """
    Computes regression evaluation metrics in degrees Celsius.

    Note on MAPE:
    MAPE is intentionally excluded because temperature in Celsius frequently crosses
    or hovers near 0 °C, which produces mathematical division by near-zero and causes
    percentage error to explode to infinity without physical meaning.
    """
    mae = mean_absolute_error(y_true_celsius, y_pred_celsius)
    mse = mean_squared_error(y_true_celsius, y_pred_celsius)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true_celsius, y_pred_celsius)

    return {
        "MAE": round(float(mae), 4),
        "RMSE": round(float(rmse), 4),
        "MSE": round(float(mse), 4),
        "R2": round(float(r2), 4),
        "mape_exclusion_note": "MAPE is excluded because temperatures near 0 °C cause division by zero / extreme distortion.",
    }


def load_model_from_checkpoint(
    checkpoint_path: Path,
    device: torch.device = torch.device("cpu"),
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Loads a trained PyTorch model and its metadata from a checkpoint file."""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model_name = checkpoint["model_name"]
    model_config = checkpoint["model_config"]

    model = create_model(model_name, **model_config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, checkpoint


def predict_dataset(
    model: nn.Module,
    X_data: np.ndarray,
    device: torch.device = torch.device("cpu"),
    batch_size: int = 128,
) -> np.ndarray:
    """Generates predictions for an array of input sequences in batches."""
    model.eval()
    predictions = []
    num_samples = len(X_data)

    with torch.no_grad():
        for i in range(0, num_samples, batch_size):
            batch_x = torch.from_numpy(X_data[i : i + batch_size]).float().to(device)
            batch_pred = model(batch_x)
            predictions.append(batch_pred.cpu().numpy())

    return np.vstack(predictions).flatten()


def evaluate_persistence_baseline(
    X_test: np.ndarray,
    y_test_scaled: np.ndarray,
    target_scaler: Any,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    """
    Computes performance of a naive persistence meteorological baseline:
    Predicts T(t+1) = T(t) (the temperature observed at the final step of the lookback window).
    """
    t_idx = FEATURE_COLS.index(TARGET_COL)  # Column index of T (degC)
    # The last time step of each lookback sequence is index -1 (step 23)
    last_known_temp_scaled = X_test[:, -1, t_idx]

    # Inverse-transform persistence predictions and actual targets
    y_true_celsius = target_scaler.inverse_transform(y_test_scaled.reshape(-1, 1)).flatten()
    y_baseline_celsius = target_scaler.inverse_transform(last_known_temp_scaled.reshape(-1, 1)).flatten()

    metrics = calculate_metrics(y_true_celsius, y_baseline_celsius)
    return metrics, y_true_celsius, y_baseline_celsius


def evaluate_all_models(
    models_to_eval: list = ["rnn", "lstm", "gru"],
    device: torch.device = torch.device("cpu"),
    save_results: bool = True,
) -> pd.DataFrame:
    """
    Loads and evaluates all trained models and the persistence baseline on test and val sets.
    Generates comparison tables and saves all predictions.
    """
    print("=" * 80)
    print("  PHASE 4: MODEL EVALUATION & BENCHMARKING (TEST SET)")
    print("=" * 80)

    # 1. Load preprocessed sequence arrays
    data = np.load(SEQUENCES_FILE)
    X_val = data["X_val"]
    y_val_scaled = data["y_val"]
    X_test = data["X_test"]
    y_test_scaled = data["y_test"]

    # 2. Load target scaler for inverse transformation
    target_scaler = joblib.load(TARGET_SCALER_FILE)
    y_val_celsius = target_scaler.inverse_transform(y_val_scaled.reshape(-1, 1)).flatten()
    y_test_celsius = target_scaler.inverse_transform(y_test_scaled.reshape(-1, 1)).flatten()

    print(f"  Test samples: {len(y_test_celsius):,} | Validation samples: {len(y_val_celsius):,}")
    print(f"  Target variable: '{TARGET_COL}' | Unit: Celsius (°C)")
    print("-" * 80)

    comparison_records = []

    # 3. Evaluate Naive Persistence Baseline
    print("  Evaluating Naive Persistence Baseline (T(t+1) = T(t))...")
    baseline_metrics, _, y_base_celsius = evaluate_persistence_baseline(X_test, y_test_scaled, target_scaler)
    val_base_scaled = X_val[:, -1, FEATURE_COLS.index(TARGET_COL)]
    val_base_celsius = target_scaler.inverse_transform(val_base_scaled.reshape(-1, 1)).flatten()
    val_base_metrics = calculate_metrics(y_val_celsius, val_base_celsius)

    print(f"    Baseline Test MAE: {baseline_metrics['MAE']:.4f} °C | RMSE: {baseline_metrics['RMSE']:.4f} °C | R²: {baseline_metrics['R2']:.4f}")

    comparison_records.append({
        "model_name": "Persistence Baseline",
        "architecture": "Naive Baseline",
        "parameters": 0,
        "test_mae_degC": baseline_metrics["MAE"],
        "test_rmse_degC": baseline_metrics["RMSE"],
        "test_mse_degC": baseline_metrics["MSE"],
        "test_r2": baseline_metrics["R2"],
        "val_mae_degC": val_base_metrics["MAE"],
        "val_rmse_degC": val_base_metrics["RMSE"],
        "val_r2": val_base_metrics["R2"],
        "best_epoch": 0,
        "best_val_loss_scaled": float(mean_squared_error(y_val_scaled, val_base_scaled)),
        "training_time_sec": 0.0,
    })

    if save_results:
        # Save baseline predictions
        base_df = pd.DataFrame({
            "y_true_degC": y_test_celsius,
            "y_pred_degC": y_base_celsius,
        })
        base_df.to_csv(RESULTS_DIR / "test_predictions_baseline.csv", index=False)

    # 4. Evaluate Deep Learning Models
    for model_name in models_to_eval:
        ckpt_path = CHECKPOINTS_DIR / f"{model_name.lower()}_best.pt"
        if not ckpt_path.exists():
            print(f"  [WARN] Checkpoint for {model_name} not found at {ckpt_path}. Skipping.")
            continue

        print(f"\n  Evaluating {model_name.upper()}...")
        model, ckpt = load_model_from_checkpoint(ckpt_path, device=device)
        params = count_parameters(model)

        # Test set predictions
        y_test_pred_scaled = predict_dataset(model, X_test, device=device)
        y_test_pred_celsius = target_scaler.inverse_transform(y_test_pred_scaled.reshape(-1, 1)).flatten()
        test_metrics = calculate_metrics(y_test_celsius, y_test_pred_celsius)

        # Validation set predictions
        y_val_pred_scaled = predict_dataset(model, X_val, device=device)
        y_val_pred_celsius = target_scaler.inverse_transform(y_val_pred_scaled.reshape(-1, 1)).flatten()
        val_metrics = calculate_metrics(y_val_celsius, y_val_pred_celsius)

        print(f"    Test MAE:  {test_metrics['MAE']:.4f} °C")
        print(f"    Test RMSE: {test_metrics['RMSE']:.4f} °C")
        print(f"    Test MSE:  {test_metrics['MSE']:.4f} (°C)²")
        print(f"    Test R²:   {test_metrics['R2']:.4f}")
        print(f"    Trainable Parameters: {params['trainable_params']:,}")
        print(f"    Best Epoch: {ckpt['best_epoch']} | Best Val Loss (scaled): {ckpt['best_val_loss']:.6f}")

        comparison_records.append({
            "model_name": model_name.upper(),
            "architecture": ckpt["model_name"].upper(),
            "parameters": params["trainable_params"],
            "test_mae_degC": test_metrics["MAE"],
            "test_rmse_degC": test_metrics["RMSE"],
            "test_mse_degC": test_metrics["MSE"],
            "test_r2": test_metrics["R2"],
            "val_mae_degC": val_metrics["MAE"],
            "val_rmse_degC": val_metrics["RMSE"],
            "val_r2": val_metrics["R2"],
            "best_epoch": ckpt["best_epoch"],
            "best_val_loss_scaled": round(float(ckpt["best_val_loss"]), 6),
            "training_time_sec": round(float(ckpt.get("total_training_time_sec", 0.0)), 2),
        })

        if save_results:
            # Save test predictions CSV
            pred_df = pd.DataFrame({
                "y_true_degC": y_test_celsius,
                "y_pred_degC": y_test_pred_celsius,
            })
            pred_file = RESULTS_DIR / f"test_predictions_{model_name.lower()}.csv"
            pred_df.to_csv(pred_file, index=False)
            print(f"    [OK] Saved predictions: {pred_file}")

            # Also save .npy for fast array access in Phase 5
            npy_file = RESULTS_DIR / f"test_predictions_{model_name.lower()}.npy"
            np.save(npy_file, y_test_pred_celsius)

            # Save detailed metrics JSON
            metrics_payload = {
                "model_name": model_name,
                "parameters": params,
                "best_epoch": ckpt["best_epoch"],
                "best_val_loss_scaled": ckpt["best_val_loss"],
                "training_time_sec": ckpt.get("total_training_time_sec", 0.0),
                "test_metrics": test_metrics,
                "validation_metrics": val_metrics,
            }
            json_file = RESULTS_DIR / f"metrics_{model_name.lower()}.json"
            with open(json_file, "w", encoding="utf-8") as f:
                json.dump(metrics_payload, f, indent=2)
            print(f"    [OK] Saved metrics JSON: {json_file}")

    # 5. Build and save comparative summary table
    comparison_df = pd.DataFrame(comparison_records)
    if save_results:
        comparison_df.to_csv(EVALUATION_METRICS_CSV, index=False)
        print(f"\n  [OK] Saved comparative metrics table to: {EVALUATION_METRICS_CSV}")

    print("\n" + "=" * 80)
    print("  MODEL COMPARISON SUMMARY (EVALUATION ON TEST SET)")
    print("=" * 80)
    print(comparison_df.to_string(index=False))
    print("=" * 80)

    return comparison_df


if __name__ == "__main__":
    evaluate_all_models()
