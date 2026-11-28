r"""
Phase 6: Demo application (Gradio). Put this file in the PROJECT ROOT, next to src/ and models/.

    .\.venv\Scripts\python.exe app.py --check    verify everything first (no web page)
    .\.venv\Scripts\python.exe app.py            start the demo at http://127.0.0.1:7860

Needs gradio:   .\.venv\Scripts\python.exe -m pip install gradio

It only LOADS saved checkpoints, scalers and data. Nothing is retrained or refitted.
"""
import argparse
import csv
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
RES = ROOT / "results"
PROC = ROOT / "data" / "processed"
CKPT = ROOT / "models" / "checkpoints"

MODELS = ["rnn", "lstm", "gru"]
LABEL = {"rnn": "Simple RNN", "lstm": "LSTM", "gru": "GRU"}
COLOR = {"rnn": "#E8A33D", "lstm": "#2A9D8F", "gru": "#7B5EA7"}
COLOR_DARK = {"rnn": "#E8A33D", "lstm": "#3DBFB0", "gru": "#A58BD6"}
KEY = {v: k for k, v in LABEL.items()}
SEQ_LEN, N_FEAT = 24, 14
JENA_FEATURES = [
    "p (mbar)", "T (degC)", "Tpot (K)", "Tdew (degC)", "rh (%)", "VPmax (mbar)",
    "VPact (mbar)", "VPdef (mbar)", "sh (g/kg)", "H2OC (mmol/mol)",
    "rho (g/m**3)", "wv (m/s)", "max. wv (m/s)", "wd (deg)"
]


# ------------------------------------------------------------ data loading
class State:
    X = None          # scaled test windows [N, 24, 14]
    y_c = None        # true next-hour temperature in degC [N]
    fs = None         # feature scaler (14 features)
    ts = None         # target scaler (temperature)
    tcol = 1          # index of T (degC) among the 14 features
    names = None


S = State()
_MODELS = {}


def _find(patterns, folders):
    for folder in folders:
        if not Path(folder).exists():
            continue
        for pat in patterns:
            hits = sorted(Path(folder).rglob(pat))
            if hits:
                return hits[0]
    return None


def _load_array(path):
    if path.suffix == ".npy":
        return np.load(path)
    import torch
    t = torch.load(path, map_location="cpu", weights_only=False)
    return t.numpy() if hasattr(t, "numpy") else np.asarray(t)


def _load_scalers():
    import joblib
    fs = ts = None
    for folder in (PROC, ROOT / "models"):
        if not folder.exists():
            continue
        for p in sorted(folder.rglob("*")):
            if p.suffix.lower() not in (".pkl", ".joblib", ".pickle"):
                continue
            try:
                obj = joblib.load(p)
            except Exception:
                continue
            n = getattr(obj, "n_features_in_", None)
            if n is None:
                continue
            if n == 1 or "target" in p.name.lower():
                ts = ts or obj
            elif n == N_FEAT:
                fs = fs or obj
    return fs, ts


def _find_tcol(fs, ts):
    """Locate the temperature column by matching the target scaler's statistics."""
    try:
        if hasattr(fs, "data_min_") and hasattr(ts, "data_min_"):
            d = np.abs(fs.data_min_ - ts.data_min_[0]) + np.abs(fs.data_max_ - ts.data_max_[0])
        else:
            d = np.abs(fs.mean_ - ts.mean_[0]) + np.abs(fs.scale_ - ts.scale_[0])
        j = int(np.argmin(d))
        if d[j] < 1e-3:
            return j
    except Exception:
        pass
    return 1


def load_state():
    if S.X is not None:
        return
    xp = _find(["X_test.npy", "X_test*.npy", "X_test*.pt"], [PROC, ROOT / "data"])
    yp = _find(["y_test.npy", "y_test*.npy", "y_test*.pt"], [PROC, ROOT / "data"])
    if xp is not None and yp is not None:
        X_raw, y_raw = _load_array(xp), _load_array(yp)
    else:
        npz = _find(["sequences.npz", "*.npz"], [PROC, ROOT / "data"])
        if npz is None:
            raise FileNotFoundError(
                f"No test arrays found under {PROC}. Files there: "
                f"{[p.name for p in PROC.glob('*')] if PROC.exists() else 'folder missing'}"
            )
        d = np.load(npz, allow_pickle=True)
        keys = list(d.keys())
        kx = next((k for k in keys if "test" in k.lower() and k.lower().startswith("x")), None)
        ky = next((k for k in keys if "test" in k.lower() and k.lower().startswith("y")), None)
        if kx is None or ky is None:
            raise KeyError(f"{npz.name}: cannot find test X / y arrays. Keys: {keys}")
        X_raw, y_raw = d[kx], d[ky]
    S.X = np.asarray(X_raw).astype(np.float32)
    y = np.asarray(y_raw).astype(np.float32).reshape(-1, 1)
    S.fs, S.ts = _load_scalers()
    if S.ts is None:
        raise FileNotFoundError("Target scaler (temperature) not found in data/processed or models/.")
    S.y_c = S.ts.inverse_transform(y).ravel()
    S.tcol = _find_tcol(S.fs, S.ts) if S.fs is not None else 1
    if S.fs is not None and hasattr(S.fs, "feature_names_in_"):
        S.names = [str(n) for n in S.fs.feature_names_in_]
    else:
        S.names = JENA_FEATURES if S.X.shape[2] == N_FEAT else [f"f{i}" for i in range(S.X.shape[2])]


# ----------------------------------------------------------------- models
def load_model(name):
    if name in _MODELS:
        return _MODELS[name]
    import torch
    path = CKPT / f"{name}_best.pt"
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = None
    if isinstance(ck, dict):
        for k in ("model_state_dict", "state_dict", "model_state", "model"):
            if isinstance(ck.get(k), dict):
                sd = ck[k]
                break
        if sd is None and ck and all(hasattr(v, "shape") for v in ck.values()):
            sd = ck
    if sd is None:
        raise KeyError(f"{path.name}: no state dict found. Keys: {list(ck.keys()) if isinstance(ck, dict) else type(ck)}")
    cfg = None
    if isinstance(ck, dict):
        for k in ("model_config", "config", "model_kwargs", "hyperparameters"):
            if isinstance(ck.get(k), dict):
                cfg = ck[k]
                break
    try:
        from models import create_model
    except ImportError:
        from models.model_factory import create_model
    model = None
    if cfg:
        try:
            model = create_model(name, **cfg)
            model.load_state_dict(sd)
        except Exception:
            model = None
    if model is None:
        model = create_model(name)
        model.load_state_dict(sd)
    model.eval()
    _MODELS[name] = model
    return model


def predict(name, window_scaled):
    """window_scaled: [24, 14] already scaled. Returns next-hour temperature in degC."""
    import torch
    model = load_model(name)
    x = torch.tensor(np.asarray(window_scaled, dtype=np.float32)[None])
    with torch.no_grad():
        out = model(x)
    v = float(out.reshape(-1)[0])
    return float(S.ts.inverse_transform([[v]])[0, 0])


def history_degc(window_scaled):
    if S.fs is not None:
        return S.fs.inverse_transform(window_scaled)[:, S.tcol]
    return S.ts.inverse_transform(window_scaled[:, S.tcol:S.tcol + 1]).ravel()


# ------------------------------------------------------------------ check
def _saved_preds(name):
    p = RES / f"test_predictions_{name}.csv"
    if not p.exists():
        return None
    with open(p, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.reader(f) if r]
    header = [c.strip().lower() for c in rows[0]]
    pi = next((i for i, c in enumerate(header) if "pred" in c), None)
    if pi is None:
        return None
    return np.array([float(r[pi]) for r in rows[1:]])


def check():
    load_state()
    print(f"X_test: {S.X.shape} | true temperatures: {S.y_c.shape} | range {S.y_c.min():.1f} to {S.y_c.max():.1f} degC")
    print(f"Feature scaler: {'found' if S.fs is not None else 'NOT found'} | target scaler: found | temperature column: {S.tcol}")
    ok = True
    for m in MODELS:
        try:
            saved = _saved_preds(m)
            preds = np.array([predict(m, S.X[i]) for i in range(5)])
            if saved is None:
                print(f"  {LABEL[m]:11s} loaded, first prediction {preds[0]:.3f} degC (no saved CSV to compare)")
            else:
                diff = float(np.abs(preds - saved[:5]).max())
                flag = "OK" if diff < 1e-2 else "MISMATCH"
                ok = ok and flag == "OK"
                print(f"  {LABEL[m]:11s} loaded | max diff vs saved predictions (5 samples): {diff:.5f} degC -> {flag}")
        except Exception as e:
            ok = False
            print(f"  {LABEL[m]:11s} FAILED: {e}")
    print("CHECK PASSED" if ok else "CHECK FOUND PROBLEMS: send this output to get help")


# --------------------------------------------------------------------- UI
def make_plot(hist, preds, actual=None, dark=False):
    """Last 24 h as a line, next-hour predictions to the right inside a shaded forecast band."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if dark:
        ink, mute, grid, band, face, spine = "#E6EBF0", "#98A4B0", "#2A3642", "#1F2B37", "#17212B", "#3A4753"
    else:
        ink, mute, grid, band, face, spine = "#14202B", "#6B7885", "#E3E8ED", "#EEF2F5", "#FFFFFF", "#C9D1D9"
    colors = COLOR_DARK if dark else COLOR
    fig, ax = plt.subplots(figsize=(10, 4.4), dpi=130, facecolor=face)
    ax.set_facecolor(face)
    x = np.arange(-len(hist) + 1, 1)
    ax.axvspan(0, 2.8, color=band, zorder=0)
    ax.text(1.4, 1.0, "Forecast", transform=ax.get_xaxis_transform(), ha="center",
            va="top", fontsize=9.5, color=mute)
    ax.plot(x, hist, color=ink, lw=2, zorder=3, label="Last 24 h (observed)")
    ax.plot(x[-1:], hist[-1:], "o", color=ink, ms=6, zorder=4)

    n = len(preds)
    xs = np.linspace(0.9, 2.0, n) if n > 1 else [1.4]
    for xp, (m, v) in zip(xs, preds.items()):
        ax.plot([0, xp], [hist[-1], v], color=colors[m], lw=1.2, ls="--", zorder=2)
        ax.scatter([xp], [v], s=90, color=colors[m], edgecolor=face,
                   linewidth=1.5, zorder=5, label=f"{LABEL[m]}  {v:.2f} °C")
    if actual is not None:
        ax.hlines(actual, 0.4, 2.5, colors=ink, lw=1.4, ls=":", zorder=4,
                  label=f"Actual  {actual:.2f} °C")

    ax.set_xlim(-len(hist) + 1, 2.8)
    ax.set_xticks([-24, -18, -12, -6, 0])
    ax.set_xticklabels(["-24 h", "-18 h", "-12 h", "-6 h", "now"])
    ax.set_ylabel("Temperature (°C)", color=mute, fontsize=10, labelpad=8)
    ax.grid(axis="y", color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(spine)
    ax.tick_params(colors=mute, length=0, pad=7, labelsize=9.5)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=5,
              frameon=False, fontsize=9.5, labelcolor=ink, handlelength=1.6)
    fig.tight_layout(pad=1.2)
    return fig


def both_plots(hist, preds, actual=None):
    """Light and dark versions; the page shows whichever matches the current mode."""
    return make_plot(hist, preds, actual, dark=False), make_plot(hist, preds, actual, dark=True)


def readout_html(preds, actual=None, baseline=None):
    """Large per-model readout shown above the chart."""
    rows = []
    for m, p in preds.items():
        err = f'<span class="ro-err">off by {abs(p - actual):.2f} °C</span>' if actual is not None else "<span></span>"
        rows.append(
            f'<div class="ro-row"><i style="background:var(--c-{m})"></i>'
            f'<span class="ro-name">{LABEL[m]}</span><span class="ro-val">{p:.2f} °C</span>{err}</div>'
        )
    if baseline is not None:
        err = (f'<span class="ro-err">off by {abs(baseline - actual):.2f} °C</span>'
               if actual is not None else "<span></span>")
        rows.append(
            '<div class="ro-row ro-base"><i style="background:#9AA5B1"></i>'
            '<span class="ro-name">Persistence baseline<small>repeats the last observed hour</small></span>'
            f'<span class="ro-val">{baseline:.2f} °C</span>{err}</div>'
        )
    foot = (f'<div class="ro-actual"><span>Actual temperature, next hour</span><b>{actual:.2f} °C</b></div>'
            if actual is not None else "")
    return f'<div class="readout">{"".join(rows)}{foot}</div>'


EMPTY_READOUT = '<div class="readout"><div class="ro-empty">Choose a sample and select Run forecast.</div></div>'


def read_window(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.reader(f) if r]
    try:
        float(rows[0][0])
    except ValueError:
        rows = rows[1:]
    try:
        arr = np.array([[float(v) for v in r] for r in rows], dtype=np.float64)
    except ValueError:
        raise ValueError("The file contains non-numeric values. Use the example template.")
    if arr.shape != (SEQ_LEN, N_FEAT):
        raise ValueError(
            f"Expected {SEQ_LEN} rows x {N_FEAT} columns, got "
            f"{arr.shape[0]} x {arr.shape[1] if arr.ndim == 2 else '?'}."
        )
    if not np.isfinite(arr).all():
        raise ValueError("The file contains empty or NaN values.")
    return arr


def write_template():
    load_state()
    path = RES / "demo_input_template.csv"
    RES.mkdir(exist_ok=True)
    window = S.X[0]
    raw = S.fs.inverse_transform(window) if S.fs is not None else window
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(S.names)
        for row in raw:
            w.writerow([f"{v:.4f}" for v in row])
    return str(path)


_PRED_CACHE = {}


def all_preds(name):
    """Next-hour predictions (degC) for every test sample: saved CSV if it matches, else one batched pass."""
    if name in _PRED_CACHE:
        return _PRED_CACHE[name]
    saved = _saved_preds(name)
    if saved is not None and len(saved) == len(S.y_c):
        out = np.asarray(saved, dtype=np.float64)
    else:
        import torch
        model = load_model(name)
        parts = []
        with torch.no_grad():
            for i in range(0, len(S.X), 1024):
                parts.append(model(torch.tensor(S.X[i:i + 1024])).reshape(-1).numpy())
        out = S.ts.inverse_transform(np.concatenate(parts).reshape(-1, 1)).ravel()
    _PRED_CACHE[name] = out
    return out


def worst_rows(name, k):
    """Rows for the k samples with the largest absolute error, plus overall error statistics."""
    pred = all_preds(name)
    err = np.abs(pred - S.y_c)
    order = np.argsort(err)[::-1][: int(k)]
    rows = [[int(i), round(float(S.y_c[i]), 2), round(float(pred[i]), 2), round(float(err[i]), 2)] for i in order]
    return rows, [int(i) for i in order], float(err.mean()), float((err > 2).mean())


CSS = """
:root { --ink:#14202B; --mute:#566371; --mute2:#6B7885; --line:#DDE3E9; --line2:#EDF0F3; --line3:#E3E8ED;
        --soft:#F4F6F8; --soft2:#FAFBFC; --surface:#FFFFFF; --rule:#D5DCE3; --note:#3E4B58;
        --c-rnn:#E8A33D; --c-lstm:#2A9D8F; --c-gru:#7B5EA7; }
.dark { --ink:#E6EBF0; --mute:#A9B4BF; --mute2:#8F9BA7; --line:#2A3642; --line2:#222D38; --line3:#2A3642;
        --soft:#1D2832; --soft2:#141E27; --surface:#17212B; --rule:#2A3642; --note:#C3CCD5;
        --c-rnn:#E8A33D; --c-lstm:#3DBFB0; --c-gru:#A58BD6; }
#topbar { border-bottom:1px solid var(--rule); margin-bottom:6px; padding-bottom:14px; gap:12px; align-items:flex-start; }
#theme-btn { width:42px !important; min-width:42px !important; height:42px; padding:0 !important;
             font-size:0 !important; color:transparent !important; margin-top:12px;
             background-repeat:no-repeat !important; background-position:center !important; background-size:20px !important;
             background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%2314202B' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z'/%3E%3C/svg%3E") !important; }
.dark #theme-btn {
             background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%23E6EBF0' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='12' cy='12' r='4'/%3E%3Cpath d='M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M4.93 19.07l1.41-1.41M17.66 6.34l1.41-1.41'/%3E%3C/svg%3E") !important; }
.plot-dark { display:none !important; }
.dark .plot-dark { display:block !important; }
.dark .plot-light { display:none !important; }

.gradio-container { max-width: 1320px !important; margin: 0 auto !important; }
footer { display: none !important; }
.top { padding:10px 0 4px; }
.hd { display:flex; justify-content:space-between; align-items:flex-start; gap:32px; flex-wrap:wrap; }
.intro { flex:1 1 420px; min-width:0; }
.top h1 { font-size:28px; font-weight:600; letter-spacing:-.4px; margin:0 0 6px; color:var(--ink); }
.top p { margin:0; max-width:580px; color:var(--mute); font-size:14.5px; line-height:1.55; }
.facts { display:flex; flex-direction:column; gap:14px; margin:0; padding-left:26px; border-left:1px solid var(--line); flex:0 0 auto; }
.facts dt { font-size:12px; color:var(--mute2); }
.facts dd { margin:2px 0 0; font-size:14px; font-weight:600; color:var(--ink); }

.readout { border:1px solid var(--line); border-radius:8px; background:var(--surface); overflow:hidden; }
.ro-row { display:grid; grid-template-columns:14px 1fr auto 150px; align-items:center;
          gap:14px; padding:13px 18px; border-top:1px solid var(--line2); }
.ro-row:first-child { border-top:0; }
.ro-row i { width:10px; height:10px; border-radius:50%; display:block; }
.ro-name { font-weight:500; color:var(--ink); }
.ro-val { font-size:21px; font-weight:600; color:var(--ink); font-variant-numeric:tabular-nums; }
.ro-err { text-align:right; font-size:13px; color:var(--mute2); font-variant-numeric:tabular-nums; }
.ro-actual { background:var(--soft); border-top:1px solid var(--line2); padding:11px 18px;
             display:flex; justify-content:space-between; align-items:center;
             font-size:13px; color:var(--mute); }
.ro-actual b { color:var(--ink); font-size:15px; font-variant-numeric:tabular-nums; }
.ro-name small { display:block; font-weight:400; font-size:12px; color:var(--mute2); margin-top:1px; }
.ro-base { background:var(--soft2); }
.ro-base .ro-name, .ro-base .ro-val { color:var(--mute); }
.brand { display:flex; align-items:center; gap:14px; margin:0 0 18px; }
.brand img { height:46px; width:auto; display:block; }
.brand .org { font-size:14px; font-weight:600; color:var(--ink); line-height:1.3; }
.brand .who { font-size:13px; color:var(--mute); line-height:1.4; }
.ro-empty { padding:22px 18px; color:var(--mute2); font-size:14px; }

.spec { display:grid; grid-template-columns:160px 1fr; margin:6px 0 0; max-width:820px; }
.spec dt, .spec dd { padding:15px 0; border-bottom:1px solid var(--line3); margin:0; }
.spec dt { font-weight:600; color:var(--ink); }
.spec dd { color:var(--note); line-height:1.6; font-size:14.5px; }
.note { color:var(--note); font-size:14.5px; line-height:1.6; max-width:760px; margin:4px 0 12px; }
.step-title { font-size:15px; font-weight:600; color:var(--ink); margin:0 0 4px; }

@media (max-width:640px) {
  .ro-row { grid-template-columns:14px 1fr auto; }
  .ro-err { display:none; }
  .spec { grid-template-columns:1fr; }
  .spec dt { border:0; padding-bottom:0; }
  .facts { flex-direction:row; gap:20px; padding-left:0; border-left:0; }
}
"""

# Page size: 1.0 = original, 1.18 = about 18% larger (like browser zoom 118%). Tune to taste.
UI_ZOOM = 1.18
CSS += (
    ".gradio-container { zoom: %s; }\n"
    "@media (max-width: 900px) { .gradio-container { zoom: 1 !important; } }\n" % UI_ZOOM
)

# ---- Edit these for your presentation (leave a value empty to hide that line) ----
UNIVERSITY = "Beni Suef National University · Faculty of Computer Science and Artificial Intelligence"
PROJECT_LINE = "Practical Project"
STUDENT = "Code Hub Team"
SUPERVISOR = "Supervisor by: Dr/ Fatma Negm"
LOGO_FILE = "assets/logo.png"      # put your logo here (png / jpg / svg); optional


def brand_html():
    import base64, html, mimetypes
    logo = ROOT / LOGO_FILE
    img = ""
    if logo.exists():
        mime = mimetypes.guess_type(logo.name)[0] or "image/png"
        b64 = base64.b64encode(logo.read_bytes()).decode()
        img = f'<img alt="" src="data:{mime};base64,{b64}">'
    org = html.escape(UNIVERSITY)
    who = " · ".join(html.escape(x) for x in (PROJECT_LINE, STUDENT, SUPERVISOR) if x)
    if not (img or org or who):
        return ""
    return (f'<div class="brand">{img}<div>'
            f'<div class="org" dir="auto">{org}</div><div class="who" dir="auto">{who}</div>'
            '</div></div>')


INIT_THEME_JS = """() => {
  let d = false;
  try { d = localStorage.getItem('theme') === 'dark'; } catch (e) {}
  document.body.classList.toggle('dark', d);
  const b = document.querySelector('#theme-btn');
  if (b) { b.title = 'Switch between light and dark mode'; b.setAttribute('aria-label', 'Toggle dark mode'); }
}"""
TOGGLE_THEME_JS = """() => {
  const d = document.body.classList.toggle('dark');
  try { localStorage.setItem('theme', d ? 'dark' : 'light'); } catch (e) {}
}"""


def build_app():
    import gradio as gr
    load_state()
    if S.fs is None:
        print("Warning: feature scaler not found. The 'Your data' tab will be disabled.")
    n = len(S.X)
    choices = ["All models"] + [LABEL[m] for m in MODELS]

    def names_for(choice):
        return MODELS if choice == "All models" else [KEY[choice]]

    def forecast(idx, choice):
        try:
            idx = int(idx)
            window = S.X[idx]
            actual = float(S.y_c[idx])
            preds = {m: predict(m, window) for m in names_for(choice)}
            hist = history_degc(window)
            return readout_html(preds, actual, float(hist[-1])), *both_plots(hist, preds, actual)
        except Exception as e:
            raise gr.Error(f"Could not forecast: {e}")

    def custom(file, choice):
        if file is None:
            raise gr.Error("Upload a CSV file first. Use the template as a starting point.")
        try:
            arr = read_window(getattr(file, "name", file))
            scaled = S.fs.transform(arr).astype(np.float32)
            preds = {m: predict(m, scaled) for m in names_for(choice)}
            return readout_html(preds, None, float(arr[-1, S.tcol])), *both_plots(arr[:, S.tcol], preds)
        except gr.Error:
            raise
        except Exception as e:
            raise gr.Error(str(e))

    comp_rows, comp_head = [], []
    cp = RES / "model_comparison_metrics.csv"
    if cp.exists():
        with open(cp, newline="", encoding="utf-8") as f:
            data = list(csv.DictReader(f))
        cols = ["model_name", "parameters", "test_mae_degC", "test_rmse_degC", "test_r2", "best_epoch", "training_time_sec"]
        comp_head = ["Model", "Parameters", "Test MAE (°C)", "Test RMSE (°C)", "Test R²", "Best epoch", "Training time (s)"]
        comp_rows = [[r.get(c, "") for c in cols] for r in data]

    gallery = [
        str(RES / "figures" / f)
        for f in ["loss_curves.png", "predicted_vs_actual_week.png", "metrics_comparison.png", "error_distribution.png"]
        if (RES / "figures" / f).exists()
    ]
    template = write_template() if S.fs is not None else None

    theme = gr.themes.Base(
        primary_hue="sky", neutral_hue="slate",
        font=[gr.themes.GoogleFont("IBM Plex Sans"), "system-ui", "sans-serif"],
    ).set(
        body_background_fill="#F4F6F8",
        body_text_color="#14202B",
        block_background_fill="#FFFFFF",
        block_border_color="#DDE3E9",
        block_radius="8px",
        block_shadow="none",
        input_radius="6px",
        button_large_radius="6px",
        button_primary_background_fill="#0B4F6C",
        button_primary_background_fill_hover="#083D54",
        button_primary_text_color="#FFFFFF",
        slider_color="#0B4F6C",
        body_background_fill_dark="#0F1720",
        body_text_color_dark="#E6EBF0",
        block_background_fill_dark="#17212B",
        block_border_color_dark="#2A3642",
        input_background_fill_dark="#111B25",
        button_primary_background_fill_dark="#2B8CB8",
        button_primary_background_fill_hover_dark="#3A9DC9",
        button_primary_text_color_dark="#FFFFFF",
        slider_color_dark="#3A9DC9",
    )

    with gr.Blocks(title="Next-hour temperature forecast", theme=theme, css=CSS, js=INIT_THEME_JS) as demo:
        with gr.Row(elem_id="topbar", equal_height=False):
            gr.HTML(
                """
                <header class="top">
                  {brand}
                  <div class="hd">
                    <div class="intro">
                      <h1>Next-hour temperature forecast</h1>
                      <p>Simple RNN, LSTM and GRU models predict the temperature one hour ahead
                      from the previous 24 hours of weather readings.</p>
                    </div>
                    <dl class="facts">
                      <div><dt>Dataset</dt><dd>Jena Climate, 2009–2016</dd></div>
                      <div><dt>Input</dt><dd>24 h × 14 variables</dd></div>
                      <div><dt>Test samples</dt><dd>{n:,}</dd></div>
                    </dl>
                  </div>
                </header>
                """.format(n=n, brand=brand_html())
            )
            theme_btn = gr.Button("Toggle theme", variant="secondary", size="sm", scale=0,
                                  min_width=42, elem_id="theme-btn")
        theme_btn.click(None, None, None, js=TOGGLE_THEME_JS)

        with gr.Tabs() as tabs:
            with gr.Tab("Forecast", id="forecast"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=1, min_width=280):
                        idx = gr.Slider(
                            0, n - 1, value=min(500, n - 1), step=1, label="Test sample",
                            info=f"Each sample is one 24-hour window (0 to {n - 1}).",
                        )
                        choice = gr.Radio(choices, value="All models", label="Model")
                        btn = gr.Button("Run forecast", variant="primary", size="lg")
                        rnd = gr.Button("Random sample", variant="secondary", size="lg")
                    with gr.Column(scale=3):
                        ro = gr.HTML(EMPTY_READOUT)
                        plot = gr.Plot(show_label=False, elem_classes=["plot-light"])
                        plot_d = gr.Plot(show_label=False, elem_classes=["plot-dark"])
                btn.click(forecast, [idx, choice], [ro, plot, plot_d])
                rnd.click(lambda: int(np.random.randint(0, n)), None, idx).then(
                    forecast, [idx, choice], [ro, plot, plot_d]
                )

            if S.fs is not None:
                with gr.Tab("Your data", id="custom"):
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=1, min_width=280):
                            gr.HTML(
                                '<div class="note">Upload 24 consecutive hourly rows with 14 raw (unscaled) '
                                'weather values each, in the same column order as the template.</div>'
                            )
                            gr.File(value=template, label="CSV template", interactive=False)
                            up = gr.File(label="Your CSV file", file_types=[".csv"])
                            choice2 = gr.Radio(choices, value="All models", label="Model")
                            btn2 = gr.Button("Predict next hour", variant="primary", size="lg")
                        with gr.Column(scale=3):
                            ro2 = gr.HTML(EMPTY_READOUT.replace("Choose a sample and select Run forecast.",
                                                                "Upload a CSV file and select Predict next hour."))
                            plot2 = gr.Plot(show_label=False, elem_classes=["plot-light"])
                            plot2_d = gr.Plot(show_label=False, elem_classes=["plot-dark"])
                    btn2.click(custom, [up, choice2], [ro2, plot2, plot2_d])

            with gr.Tab("Performance", id="performance"):
                if comp_rows:
                    gr.Dataframe(value=comp_rows, headers=comp_head, interactive=False, wrap=True)
                else:
                    gr.HTML('<div class="note">No metrics file found at results/model_comparison_metrics.csv.</div>')
                gr.HTML(
                    '<div class="note">All three models cut the error by about 31% to 32% compared with the '
                    'persistence baseline. The gap between RNN, LSTM and GRU is under 0.01 °C in a single run, '
                    'so we do not rank them.</div>'
                )
                if gallery:
                    gr.Gallery(value=gallery, columns=2, height="auto", label="Experiment figures", object_fit="contain")

            with gr.Tab("Worst samples", id="worst"):
                gr.HTML(
                    '<div class="note">The test samples where a model is furthest from the real temperature. '
                    'Select a row to open that sample in the Forecast tab.</div>'
                )
                with gr.Row(equal_height=False):
                    with gr.Column(scale=1, min_width=280):
                        wmodel = gr.Radio([LABEL[m] for m in MODELS], value=LABEL["lstm"], label="Model")
                        wk = gr.Slider(5, 25, value=10, step=1, label="Number of samples")
                    with gr.Column(scale=3):
                        wnote = gr.HTML("")
                        wtable = gr.Dataframe(
                            headers=["Sample", "Actual (°C)", "Predicted (°C)", "Error (°C)"],
                            interactive=False,
                        )
                worder = gr.State([])

            with gr.Tab("About", id="about"):
                gr.HTML(
                    """
                    <dl class="spec">
                      <dt>Dataset</dt><dd>Jena Climate 2009 to 2016: 14 weather variables resampled to hourly values.</dd>
                      <dt>Task</dt><dd>Read 24 hours × 14 features and output the temperature at t+1.</dd>
                      <dt>Models</dt><dd>Simple RNN, LSTM and GRU in PyTorch, each with 2 recurrent layers, hidden size 64 and dropout 0.2.</dd>
                      <dt>Training</dt><dd>Adam (learning rate 1e-3), MSE loss, ReduceLROnPlateau, early stopping and gradient clipping at 1.0.</dd>
                      <dt>Limitations</dt><dd>One-hour horizon, one location, a single training run and no hyperparameter search.</dd>
                    </dl>
                    """
                )

        def worst(model_label, k):
            try:
                rows, order, mean_err, share = worst_rows(KEY[model_label], k)
            except Exception as e:
                raise gr.Error(f"Could not rank samples: {e}")
            note = (f'<div class="note">{model_label}: average error over all {n:,} test samples is '
                    f'{mean_err:.2f} °C, and {share:.1%} of samples are off by more than 2 °C.</div>')
            return rows, order, note

        def open_sample(order, evt: gr.SelectData):
            try:
                i = int(evt.row_value[0])
            except Exception:
                i = order[evt.index[0]]
            readout, fig, fig_d = forecast(i, "All models")
            return i, "All models", readout, fig, fig_d, gr.Tabs(selected="forecast")

        wmodel.change(worst, [wmodel, wk], [wtable, worder, wnote])
        wk.release(worst, [wmodel, wk], [wtable, worder, wnote])
        wtable.select(open_sample, [worder], [idx, choice, ro, plot, plot_d, tabs])

        demo.load(forecast, [idx, choice], [ro, plot, plot_d])
        demo.load(worst, [wmodel, wk], [wtable, worder, wnote])
    return demo




def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="verify files and predictions, then exit")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    if a.check:
        check()
        return
    try:
        import gradio  # noqa: F401
    except ImportError:
        sys.exit("gradio is missing. Run:  .\\.venv\\Scripts\\python.exe -m pip install gradio")
    build_app().launch(server_name="127.0.0.1", server_port=a.port, inbrowser=True)


if __name__ == "__main__":
    main()