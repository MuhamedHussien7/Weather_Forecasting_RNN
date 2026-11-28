r"""
Phase 5: Visualization & Comparison (reads saved Phase 4 artifacts only).

Run from the project root:
    .\.venv\Scripts\python.exe src/visualize.py

Optional:
    --start 2000     first hour of the 7-day window in the prediction plot
    --days 7         length of that window in days

Everything is read from results/. Nothing is retrained.
Figures are saved to results/figures/ (PNG, dpi=200).
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    sys.exit("matplotlib is missing. Run:  .\\.venv\\Scripts\\python.exe -m pip install matplotlib")

MODELS = ["rnn", "lstm", "gru"]
LABEL = {"rnn": "Simple RNN", "lstm": "LSTM", "gru": "GRU", "baseline": "Persistence"}
COLOR = {"rnn": "#E8A33D", "lstm": "#4FA3A5", "gru": "#8E5BA8", "baseline": "#7F8C8D"}
CSV_KEY = {"RNN": "rnn", "LSTM": "lstm", "GRU": "gru", "Persistence Baseline": "baseline"}

plt.rcParams.update({
    "font.size": 11, "axes.grid": True, "grid.alpha": 0.3,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100,
})


# ----------------------------------------------------------------- loading
def _series(h, keys):
    """Find a per-epoch series in a history file (dict of lists or list of dicts)."""
    for k in keys:
        v = h.get(k)
        if isinstance(v, list) and v and not isinstance(v[0], dict):
            return np.array(v, dtype=float)
    eps = h.get("epochs", [])
    if eps and isinstance(eps[0], dict):
        for k in keys:
            if k in eps[0]:
                return np.array([e[k] for e in eps], dtype=float)
    return None


def load_history(res, name):
    with open(res / f"history_{name}.json", encoding="utf-8") as f:
        h = json.load(f)
    if isinstance(h, list):
        h = {"epochs": h}
    train = _series(h, ["train_loss", "train_losses", "train"])
    val = _series(h, ["val_loss", "val_losses", "val"])
    lr = _series(h, ["learning_rate", "lr", "learning_rates"])
    if train is None or val is None:
        raise KeyError(f"history_{name}.json: could not find train/val loss. Keys: {list(h.keys())}")
    return {"train": train, "val": val, "lr": lr}


def load_preds(res, name):
    path = res / f"test_predictions_{name}.csv"
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.reader(f) if r]
    header = [c.strip().lower() for c in rows[0]]
    ti = next((i for i, c in enumerate(header) if "true" in c or "actual" in c), None)
    pi = next((i for i, c in enumerate(header) if "pred" in c), None)
    if ti is None or pi is None:
        if len(header) == 2:
            ti, pi = 0, 1
        else:
            raise KeyError(f"{path.name}: cannot find true/pred columns. Header: {rows[0]}")
    y = np.array([float(r[ti]) for r in rows[1:]])
    p = np.array([float(r[pi]) for r in rows[1:]])
    return y, p


def load_table(res):
    with open(res / "model_comparison_metrics.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {CSV_KEY[r["model_name"]]: r for r in rows if r["model_name"] in CSV_KEY}


def calc(y, p):
    e = p - y
    mae = float(np.abs(e).mean())
    rmse = float(np.sqrt((e ** 2).mean()))
    r2 = float(1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum())
    return mae, rmse, r2


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"  [OK] {path.name}")


# ----------------------------------------------------------------- figures
def fig_loss_curves(hist, out):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharey=True)
    for ax, m in zip(axes, MODELS):
        h = hist[m]
        ep = np.arange(1, len(h["val"]) + 1)
        best = int(np.argmin(h["val"])) + 1
        ax.plot(ep, h["train"], color=COLOR[m], lw=2, label="Train")
        ax.plot(ep, h["val"], color=COLOR[m], lw=2, ls="--", label="Validation")
        ax.axvline(best, color="black", lw=1, ls=":", label=f"Best epoch ({best})")
        ax.set_yscale("log")
        ax.set_title(LABEL[m])
        ax.set_xlabel("Epoch")
        ax.legend()
    axes[0].set_ylabel("MSE loss (scaled, log axis)")
    fig.suptitle("Training and validation loss per model")
    save(fig, out / "loss_curves.png")


def fig_val_all(hist, out):
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for m in MODELS:
        v = hist[m]["val"]
        ax.plot(np.arange(1, len(v) + 1), v, color=COLOR[m], lw=2, label=LABEL[m])
    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation MSE (scaled, log axis)")
    ax.set_title("Validation loss of all models")
    ax.legend()
    save(fig, out / "validation_loss_all_models.png")


def fig_lr(hist, out):
    if any(hist[m]["lr"] is None for m in MODELS):
        print("  [skip] learning-rate plot (no lr in history files)")
        return
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for m in MODELS:
        lr = hist[m]["lr"]
        ax.step(np.arange(1, len(lr) + 1), lr, where="post", color=COLOR[m], lw=2, label=LABEL[m])
    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning rate")
    ax.set_title("Learning-rate schedule (ReduceLROnPlateau)")
    ax.legend()
    save(fig, out / "learning_rate_schedule.png")


def fig_week(preds, out, start, hours):
    y = preds["rnn"][0]
    start = min(start, max(len(y) - hours, 0))
    sl = slice(start, start + hours)
    x = np.arange(hours)
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(x, y[sl], color="black", lw=2.5, label="Actual")
    ax.plot(x, preds["baseline"][1][sl], color=COLOR["baseline"], lw=1.2, ls="--", label=LABEL["baseline"])
    for m in MODELS:
        ax.plot(x, preds[m][1][sl], color=COLOR[m], lw=1.6, label=LABEL[m])
    ax.set_xlabel(f"Hours from test index {start}")
    ax.set_ylabel("Temperature (°C)")
    ax.set_title(f"Predicted vs actual temperature, {hours // 24} days of the test set")
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.14), frameon=False)
    save(fig, out / "predicted_vs_actual_week.png")


def fig_scatter(preds, out):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    lo = min(preds["rnn"][0].min(), preds["rnn"][1].min()) - 1
    hi = max(preds["rnn"][0].max(), preds["rnn"][1].max()) + 1
    for ax, m in zip(axes, MODELS):
        y, p = preds[m]
        _, _, r2 = calc(y, p)
        ax.scatter(y, p, s=4, alpha=0.25, color=COLOR[m])
        ax.plot([lo, hi], [lo, hi], color="black", lw=1.2, ls="--")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_xlabel("Actual (°C)")
        ax.set_ylabel("Predicted (°C)")
        ax.set_title(f"{LABEL[m]}   R² = {r2:.4f}")
    save(fig, out / "scatter_pred_vs_actual.png")


def fig_errors(preds, out):
    fig, ax = plt.subplots(figsize=(9, 5))
    allres = np.concatenate([preds[m][1] - preds[m][0] for m in MODELS])
    lim = float(np.percentile(np.abs(allres), 99.5))
    bins = np.linspace(-lim, lim, 80)
    for m in MODELS:
        r = preds[m][1] - preds[m][0]
        ax.hist(r, bins=bins, density=True, histtype="step", lw=2, color=COLOR[m],
                label=f"{LABEL[m]} (mean {r.mean():+.3f}, std {r.std():.3f})")
    ax.axvline(0, color="black", lw=1)
    ax.set_xlabel("Error: predicted − actual (°C)")
    ax.set_ylabel("Density")
    ax.set_title("Distribution of prediction errors (test set)")
    ax.legend()
    save(fig, out / "error_distribution.png")


def fig_metrics(table, out):
    keys = ["baseline"] + MODELS
    names = [LABEL[k] for k in keys]
    cols = [COLOR[k] for k in keys]
    panels = [
        ("test_mae_degC", "MAE (°C), lower is better", 1.0),
        ("test_rmse_degC", "RMSE (°C), lower is better", 1.0),
        ("training_time_sec", "Training time (minutes)", 1 / 60),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, (col, title, scale) in zip(axes, panels):
        vals = [float(table[k][col]) * scale for k in keys]
        bars = ax.bar(names, vals, color=cols)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=15)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}" if scale == 1.0 else f"{v:.1f}",
                    ha="center", va="bottom", fontsize=10)
    fig.suptitle("Model comparison on the test set")
    save(fig, out / "metrics_comparison.png")


def fig_improvement(table, out):
    base_mae = float(table["baseline"]["test_mae_degC"])
    base_rmse = float(table["baseline"]["test_rmse_degC"])
    x = np.arange(2)
    w = 0.25
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, m in enumerate(MODELS):
        imp = [100 * (base_mae - float(table[m]["test_mae_degC"])) / base_mae,
               100 * (base_rmse - float(table[m]["test_rmse_degC"])) / base_rmse]
        bars = ax.bar(x + (i - 1) * w, imp, w, color=COLOR[m], label=LABEL[m])
        for b, v in zip(bars, imp):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}%", ha="center", va="bottom", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(["MAE", "RMSE"])
    ax.set_ylabel("Improvement over persistence (%)")
    ax.set_title("Error reduction versus the persistence baseline")
    ax.legend()
    save(fig, out / "improvement_over_baseline.png")


def fig_complexity(table, out):
    fig, ax = plt.subplots(figsize=(7, 5))
    for m in MODELS:
        ax.scatter(float(table[m]["parameters"]), float(table[m]["test_mae_degC"]),
                   s=160, color=COLOR[m], label=LABEL[m], zorder=3)
    ax.set_xlabel("Trainable parameters")
    ax.set_ylabel("Test MAE (°C)")
    ax.set_title("Accuracy versus model size")
    ax.legend()
    save(fig, out / "complexity_vs_accuracy.png")


# -------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--start", type=int, default=2000)
    ap.add_argument("--days", type=int, default=7)
    a = ap.parse_args()

    res = Path(a.root) / "results"
    out = res / "figures"
    out.mkdir(parents=True, exist_ok=True)

    print("Loading saved artifacts...")
    hist = {m: load_history(res, m) for m in MODELS}
    preds = {m: load_preds(res, m) for m in MODELS + ["baseline"]}
    table = load_table(res)

    print("Consistency check (recomputed from predictions vs saved table):")
    for m in MODELS + ["baseline"]:
        mae, rmse, _ = calc(*preds[m])
        s_mae, s_rmse = float(table[m]["test_mae_degC"]), float(table[m]["test_rmse_degC"])
        flag = "OK" if abs(mae - s_mae) < 1e-3 and abs(rmse - s_rmse) < 1e-3 else "MISMATCH"
        print(f"  {LABEL[m]:12s} MAE {mae:.4f} vs {s_mae:.4f} | RMSE {rmse:.4f} vs {s_rmse:.4f} -> {flag}")

    print("Creating figures in", out)
    fig_loss_curves(hist, out)
    fig_val_all(hist, out)
    fig_lr(hist, out)
    fig_week(preds, out, a.start, a.days * 24)
    fig_scatter(preds, out)
    fig_errors(preds, out)
    fig_metrics(table, out)
    fig_improvement(table, out)
    fig_complexity(table, out)
    print("Done.")


if __name__ == "__main__":
    main()
