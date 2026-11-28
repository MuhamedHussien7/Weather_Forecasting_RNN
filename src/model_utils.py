"""
Model Utilities module for Weather Forecasting PyTorch models.

Provides reusable utilities for:
- Automatic hardware device selection (CUDA / CPU)
- Model parameter counting (total and trainable)
- Human-readable model summaries
- Architectural comparison across Simple RNN, LSTM, and GRU
"""

import sys
from pathlib import Path
from typing import Dict, Any, Optional
import torch
import torch.nn as nn
import pandas as pd

# Add src parent to sys.path
current_dir = Path(__file__).resolve().parent
project_root = current_dir.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.config import (
    DEFAULT_MODEL_CONFIG,
    MODEL_COMPARISON_CSV,
    MODEL_SUMMARY_TXT,
)
from models.model_factory import create_model


def get_device() -> torch.device:
    """
    Selects the optimal hardware device: CUDA if available, otherwise CPU.

    Returns:
    --------
    torch.device
        Device object ('cuda' or 'cpu').
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    return device


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """
    Counts total and trainable parameters of a PyTorch model.

    Parameters:
    -----------
    model : nn.Module
        PyTorch neural network.

    Returns:
    --------
    dict
        Dictionary containing 'total_params' and 'trainable_params'.
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
    }


def get_model_summary(
    model: nn.Module,
    model_name: str = "Model",
    input_shape: tuple = (32, 24, 14),
    device: Optional[torch.device] = None,
) -> str:
    """
    Generates a clean text summary of model architecture, dimensions, and parameter counts.
    """
    if device is None:
        device = next(model.parameters()).device if list(model.parameters()) else torch.device("cpu")

    param_info = count_parameters(model)
    hidden_size = getattr(model, "hidden_size", "N/A")
    num_layers = getattr(model, "num_layers", "N/A")
    input_size = getattr(model, "input_size", "N/A")
    output_size = getattr(model, "output_size", "N/A")
    dropout = getattr(model, "dropout_rate", "N/A")

    lines = [
        "=" * 65,
        f"  Model Summary: {model_name.upper()}",
        "=" * 65,
        f"  Architecture Class:      {model.__class__.__name__}",
        f"  Input Features:          {input_size}",
        f"  Sequence Length:         {input_shape[1]} timesteps",
        f"  Recurrent Hidden Size:   {hidden_size}",
        f"  Recurrent Layers:        {num_layers}",
        f"  Output Dimension:        {output_size}",
        f"  Dropout Probability:     {dropout}",
        f"  Target Device:           {device}",
        "-" * 65,
        f"  Trainable Parameters:    {param_info['trainable_params']:,}",
        f"  Non-trainable Params:    {param_info['total_params'] - param_info['trainable_params']:,}",
        f"  Total Parameters:        {param_info['total_params']:,}",
        "=" * 65,
    ]
    return "\n".join(lines)


def generate_architecture_comparison(
    config: Optional[Dict[str, Any]] = None,
    csv_path: Path = MODEL_COMPARISON_CSV,
    txt_path: Path = MODEL_SUMMARY_TXT,
) -> pd.DataFrame:
    """
    Compares Simple RNN, LSTM, and GRU under identical architectural parameters.
    Saves comparison to CSV and formatted summary to TXT.
    """
    if config is None:
        config = DEFAULT_MODEL_CONFIG

    models_to_test = [
        ("Simple RNN", "rnn"),
        ("LSTM", "lstm"),
        ("GRU", "gru"),
    ]

    records = []
    summary_text_blocks = []

    for display_name, factory_key in models_to_test:
        model = create_model(
            factory_key,
            input_size=config["input_size"],
            hidden_size=config["hidden_size"],
            num_layers=config["num_layers"],
            output_size=config["output_size"],
            dropout=config["dropout"],
            batch_first=config["batch_first"],
        )
        params = count_parameters(model)
        summary = get_model_summary(model, model_name=display_name, input_shape=(32, config["sequence_length"], config["input_size"]))
        summary_text_blocks.append(summary)

        records.append({
            "model_name": display_name,
            "architecture": factory_key.upper(),
            "input_features": config["input_size"],
            "sequence_length": config["sequence_length"],
            "hidden_size": config["hidden_size"],
            "num_layers": config["num_layers"],
            "output_size": config["output_size"],
            "dropout": config["dropout"],
            "trainable_parameters": params["trainable_params"],
            "total_parameters": params["total_params"],
        })

    df = pd.DataFrame(records)

    # Save CSV
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)

    # Save TXT
    header = "=" * 75 + "\n  WEATHER FORECASTING RNN - ARCHITECTURE COMPARISON SUMMARY\n" + "=" * 75
    full_text = (
        header + "\n\n"
        f"Configuration: input_size={config['input_size']}, seq_len={config['sequence_length']}, "
        f"hidden_size={config['hidden_size']}, num_layers={config['num_layers']}, dropout={config['dropout']}\n\n"
        + df.to_string(index=False)
        + "\n\n"
        + "\n\n".join(summary_text_blocks)
        + "\n"
    )
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(full_text)

    return df
