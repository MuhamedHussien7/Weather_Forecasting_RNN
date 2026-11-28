"""
Training Pipeline for Weather Forecasting Recurrent Neural Networks.

Handles:
- Complete reproducibility via deterministic seeding
- PyTorch DataLoaders for train, validation, and test sequence tensors
- Standardized training loop with Adam optimizer and MSELoss
- Gradient clipping for recurrent numerical stability
- Learning rate scheduling via ReduceLROnPlateau
- Early stopping with automatic restoration of the best checkpoint
- JSON history recording and checkpoint persistence (.pt)
- Flexible CLI for training individual models or all architectures
"""

import sys
import time
import json
import copy
import random
import argparse
from pathlib import Path
from typing import Dict, Any, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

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
    DEFAULT_MODEL_CONFIG,
    DEFAULT_TRAIN_CONFIG,
)
from models.model_factory import create_model


def set_seed(seed: int = 42) -> None:
    """
    Sets deterministic random seeds across Python, NumPy, and PyTorch
    to ensure full experimental reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_dataloaders(
    sequences_path: Path = SEQUENCES_FILE,
    batch_size: int = DEFAULT_TRAIN_CONFIG["batch_size"],
    shuffle_train: bool = DEFAULT_TRAIN_CONFIG["shuffle_train"],
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Loads preprocessed sequence arrays from sequences.npz and wraps them into PyTorch DataLoaders.

    Returns:
    --------
    train_loader, val_loader, test_loader
    """
    sequences_path = Path(sequences_path)
    if not sequences_path.exists():
        raise FileNotFoundError(f"Sequences file not found at: {sequences_path}")

    data = np.load(sequences_path)

    X_train = torch.from_numpy(data["X_train"]).float()
    y_train = torch.from_numpy(data["y_train"]).float().unsqueeze(1)

    X_val = torch.from_numpy(data["X_val"]).float()
    y_val = torch.from_numpy(data["y_val"]).float().unsqueeze(1)

    X_test = torch.from_numpy(data["X_test"]).float()
    y_test = torch.from_numpy(data["y_test"]).float().unsqueeze(1)

    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)
    test_dataset = TensorDataset(X_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle_train)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    clip_norm: float = 1.0,
) -> float:
    """Trains the model for one epoch and returns the average batch loss."""
    model.train()
    total_loss = 0.0
    num_batches = len(dataloader)

    for x_batch, y_batch in dataloader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()
        predictions = model(x_batch)
        loss = criterion(predictions, y_batch)
        loss.backward()

        if clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_norm)

        optimizer.step()
        total_loss += loss.item()

    return total_loss / max(num_batches, 1)


def validate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Evaluates the model on validation data without gradient computation."""
    model.eval()
    total_loss = 0.0
    num_batches = len(dataloader)

    with torch.no_grad():
        for x_batch, y_batch in dataloader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            predictions = model(x_batch)
            loss = criterion(predictions, y_batch)
            total_loss += loss.item()

    return total_loss / max(num_batches, 1)


def train_model(
    model_name: str,
    model_config: Optional[Dict[str, Any]] = None,
    train_config: Optional[Dict[str, Any]] = None,
    train_loader: Optional[DataLoader] = None,
    val_loader: Optional[DataLoader] = None,
    save_checkpoint: bool = True,
    verbose: bool = True,
) -> Tuple[nn.Module, Dict[str, Any], Dict[str, Any]]:
    """
    Executes the full training lifecycle for a single model:
    - Model initialization via factory
    - Adam optimization + MSE loss
    - Gradient norm clipping
    - ReduceLROnPlateau scheduling
    - Early stopping with best checkpoint restoration
    - Artifact and history persistence (.pt and .json)
    """
    m_cfg = copy.deepcopy(DEFAULT_MODEL_CONFIG)
    if model_config is not None:
        m_cfg.update(model_config)

    t_cfg = copy.deepcopy(DEFAULT_TRAIN_CONFIG)
    if train_config is not None:
        t_cfg.update(train_config)

    # 1. Reproducibility
    set_seed(t_cfg["seed"])

    # 2. Device
    if t_cfg["device"] == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(t_cfg["device"])

    # 3. DataLoaders (load if not provided)
    if train_loader is None or val_loader is None:
        tr_loader, v_loader, _ = get_dataloaders(
            batch_size=t_cfg["batch_size"],
            shuffle_train=t_cfg["shuffle_train"],
        )
        if train_loader is None:
            train_loader = tr_loader
        if val_loader is None:
            val_loader = v_loader

    # 4. Model instantiation
    model = create_model(
        model_name,
        input_size=m_cfg["input_size"],
        hidden_size=m_cfg["hidden_size"],
        num_layers=m_cfg["num_layers"],
        output_size=m_cfg["output_size"],
        dropout=m_cfg["dropout"],
        batch_first=m_cfg["batch_first"],
    ).to(device)

    # 5. Optimizer, Criterion, Scheduler
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=t_cfg["learning_rate"],
        weight_decay=t_cfg["weight_decay"],
    )
    criterion = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode=t_cfg["scheduler_mode"],
        factor=t_cfg["scheduler_factor"],
        patience=t_cfg["scheduler_patience"],
    )

    if verbose:
        print("=" * 75)
        print(f"  TRAINING: {model_name.upper()} on {device}")
        print("=" * 75)
        print(f"  Batch size: {t_cfg['batch_size']} | Learning rate: {t_cfg['learning_rate']} | Max epochs: {t_cfg['max_epochs']}")
        print(f"  Early stopping patience: {t_cfg['early_stopping_patience']} | Grad clip norm: {t_cfg['gradient_clip_norm']}")
        print("-" * 75)

    # 6. Training Loop with Early Stopping
    history = {
        "model_name": model_name,
        "epochs": [],
        "train_loss": [],
        "val_loss": [],
        "learning_rate": [],
        "epoch_time_sec": [],
    }

    best_val_loss = float("inf")
    best_epoch = 0
    best_state_dict = None
    patience_counter = 0
    total_start_time = time.time()

    for epoch in range(1, t_cfg["max_epochs"] + 1):
        epoch_start = time.time()

        train_loss = train_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            clip_norm=t_cfg["gradient_clip_norm"],
        )

        val_loss = validate(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
        )

        epoch_duration = time.time() - epoch_start
        current_lr = optimizer.param_groups[0]["lr"]

        # Step scheduler
        scheduler.step(val_loss)

        # Record history
        history["epochs"].append(epoch)
        history["train_loss"].append(float(train_loss))
        history["val_loss"].append(float(val_loss))
        history["learning_rate"].append(float(current_lr))
        history["epoch_time_sec"].append(round(epoch_duration, 2))

        # Check for best model
        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())
            patience_counter = 0
            flag = "(* BEST)"
        else:
            patience_counter += 1
            flag = f"(patience: {patience_counter}/{t_cfg['early_stopping_patience']})"

        if verbose:
            print(
                f"  Epoch {epoch:02d}/{t_cfg['max_epochs']:02d} | "
                f"Train Loss (MSE): {train_loss:.6f} | "
                f"Val Loss (MSE): {val_loss:.6f} | "
                f"LR: {current_lr:.1e} | "
                f"Time: {epoch_duration:.2f}s {flag}"
            )

        # Early stopping trigger
        if patience_counter >= t_cfg["early_stopping_patience"]:
            if verbose:
                print(f"\n  [INFO] Early stopping triggered at epoch {epoch}. Restoring best epoch {best_epoch}.")
            break

    total_training_time = time.time() - total_start_time

    # 7. Restore best model weights
    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    # 8. Summary dict
    summary = {
        "model_name": model_name,
        "best_epoch": best_epoch,
        "best_val_loss": float(best_val_loss),
        "total_epochs_trained": len(history["epochs"]),
        "total_training_time_sec": round(total_training_time, 2),
        "device": str(device),
        "model_config": m_cfg,
        "train_config": t_cfg,
    }

    if verbose:
        print("-" * 75)
        print(f"  Training Complete: {model_name.upper()}")
        print(f"  Best Epoch: {best_epoch} | Best Validation Loss (scaled MSE): {best_val_loss:.6f}")
        print(f"  Total Duration: {total_training_time:.2f}s ({total_training_time / 60:.2f} min)")
        print("=" * 75 + "\n")

    # 9. Persistence
    if save_checkpoint and best_state_dict is not None:
        CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
        checkpoint_path = CHECKPOINTS_DIR / f"{model_name.lower()}_best.pt"
        torch.save(
            {
                "model_name": model_name,
                "model_state_dict": best_state_dict,
                "model_config": m_cfg,
                "train_config": t_cfg,
                "best_epoch": best_epoch,
                "best_val_loss": best_val_loss,
                "total_training_time_sec": total_training_time,
            },
            checkpoint_path,
        )
        if verbose:
            print(f"  [OK] Saved checkpoint: {checkpoint_path}")

        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        history_path = RESULTS_DIR / f"history_{model_name.lower()}.json"
        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)
        if verbose:
            print(f"  [OK] Saved training history: {history_path}")

    return model, history, summary


def main():
    parser = argparse.ArgumentParser(description="Train Weather Forecasting RNN Models")
    parser.add_argument(
        "--model",
        type=str,
        default="all",
        choices=["all", "rnn", "lstm", "gru"],
        help="Model architecture to train (default: 'all')",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override maximum epochs")
    parser.add_argument("--batch_size", type=int, default=None, help="Override batch size")
    parser.add_argument("--lr", type=float, default=None, help="Override initial learning rate")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed")
    parser.add_argument("--hidden_size", type=int, default=None, help="Override recurrent hidden size")
    parser.add_argument("--num_layers", type=int, default=None, help="Override recurrent layer count")

    args = parser.parse_args()

    train_config = copy.deepcopy(DEFAULT_TRAIN_CONFIG)
    if args.epochs is not None:
        train_config["max_epochs"] = args.epochs
    if args.batch_size is not None:
        train_config["batch_size"] = args.batch_size
    if args.lr is not None:
        train_config["learning_rate"] = args.lr
    if args.seed is not None:
        train_config["seed"] = args.seed

    model_config = copy.deepcopy(DEFAULT_MODEL_CONFIG)
    if args.hidden_size is not None:
        model_config["hidden_size"] = args.hidden_size
    if args.num_layers is not None:
        model_config["num_layers"] = args.num_layers

    target_models = ["rnn", "lstm", "gru"] if args.model == "all" else [args.model]

    print("=" * 80)
    print("  PHASE 4: MODEL TRAINING PIPELINE")
    print(f"  Target Architectures: {target_models}")
    print(f"  Max Epochs: {train_config['max_epochs']} | Batch Size: {train_config['batch_size']}")
    print("=" * 80 + "\n")

    # Load data loaders once to share across models
    train_loader, val_loader, _ = get_dataloaders(
        batch_size=train_config["batch_size"],
        shuffle_train=train_config["shuffle_train"],
    )

    summaries = []
    for m_name in target_models:
        _, _, summary = train_model(
            model_name=m_name,
            model_config=model_config,
            train_config=train_config,
            train_loader=train_loader,
            val_loader=val_loader,
            save_checkpoint=True,
            verbose=True,
        )
        summaries.append(summary)

    print("\n" + "=" * 80)
    print("  PHASE 4 TRAINING COMPLETE - ALL ARCHITECTURES PROCESSED")
    print("=" * 80)
    for s in summaries:
        print(
            f"  {s['model_name'].upper():<8} | "
            f"Best Epoch: {s['best_epoch']:02d}/{s['total_epochs_trained']:02d} | "
            f"Best Val MSE: {s['best_val_loss']:.6f} | "
            f"Time: {s['total_training_time_sec']:.1f}s"
        )
    print("=" * 80)


if __name__ == "__main__":
    main()
