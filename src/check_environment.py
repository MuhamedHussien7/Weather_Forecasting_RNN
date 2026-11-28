"""
Environment Verification Script
Weather Forecasting Using Recurrent Neural Networks (RNN, LSTM, GRU)

This script checks that all project dependencies are installed correctly
and that the dataset is accessible.
"""

import sys
import os

# Ensure UTF-8 output encoding on Windows consoles
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def check_package(name, import_name=None):
    """Try to import a package and return its version."""
    if import_name is None:
        import_name = name
    try:
        mod = __import__(import_name)
        version = getattr(mod, "__version__", "unknown")
        return True, version
    except ImportError:
        return False, None


def main():
    print("=" * 60)
    print("  Weather Forecasting RNN - Environment Verification")
    print("=" * 60)

    # Python info
    print(f"\n{'Python Version:':<25} {sys.version}")
    print(f"{'Python Executable:':<25} {sys.executable}")

    # Dependencies
    print("\n" + "-" * 60)
    print("  Installed Dependencies")
    print("-" * 60)

    packages = [
        ("PyTorch", "torch"),
        ("Pandas", "pandas"),
        ("NumPy", "numpy"),
        ("Scikit-learn", "sklearn"),
        ("Matplotlib", "matplotlib"),
        ("Seaborn", "seaborn"),
        ("Streamlit", "streamlit"),
    ]

    all_ok = True
    for display_name, import_name in packages:
        ok, version = check_package(display_name, import_name)
        if ok:
            print(f"  [OK] {display_name:<20} {version}")
        else:
            print(f"  [FAIL] {display_name:<20} NOT INSTALLED")
            all_ok = False

    # Jupyter check
    import shutil
    jupyter_path = shutil.which("jupyter")
    if jupyter_path:
        print(f"  [OK] {'Jupyter':<20} available ({jupyter_path})")
    else:
        # Check inside venv Scripts
        venv_jupyter = os.path.join(os.path.dirname(sys.executable), "jupyter.exe")
        if os.path.exists(venv_jupyter):
            print(f"  [OK] {'Jupyter':<20} available ({venv_jupyter})")
        else:
            print(f"  [FAIL] {'Jupyter':<20} NOT FOUND in PATH")
            all_ok = False

    # CUDA
    print("\n" + "-" * 60)
    print("  CUDA Status")
    print("-" * 60)
    try:
        import torch
        cuda_available = torch.cuda.is_available()
        print(f"  CUDA Available:      {cuda_available}")
        if cuda_available:
            print(f"  CUDA Version:        {torch.version.cuda}")
            print(f"  GPU Device:          {torch.cuda.get_device_name(0)}")
        else:
            print("  Hardware: CPU mode (CUDA not available/not required)")
    except ImportError:
        print("  PyTorch not installed - cannot check CUDA.")

    # Dataset
    print("\n" + "-" * 60)
    print("  Dataset Status")
    print("-" * 60)
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dataset_path = os.path.join(project_root, "data", "raw", "jena_climate_2009_2016.csv")

    if os.path.isfile(dataset_path):
        size_bytes = os.path.getsize(dataset_path)
        size_mb = size_bytes / (1024 * 1024)
        print(f"  [OK] Dataset found")
        print(f"       Path:  {dataset_path}")
        print(f"       Size:  {size_bytes:,} bytes ({size_mb:.2f} MB)")

        # Quick read test
        try:
            import pandas as pd
            df = pd.read_csv(dataset_path, nrows=5)
            print(f"       Columns: {len(df.columns)}")
            print(f"       Preview columns: {list(df.columns[:5])} ...")
        except Exception as e:
            print(f"       [WARN] Could not read CSV: {e}")
    else:
        print(f"  [FAIL] Dataset NOT FOUND at {dataset_path}")
        all_ok = False

    # PyTorch Tensor Operation Test
    print("\n" + "-" * 60)
    print("  PyTorch Basic Tensor Test")
    print("-" * 60)
    try:
        import torch
        t = torch.tensor([1.0, 2.0, 3.0])
        t_sum = t.sum().item()
        print(f"  [OK] Tensor creation: {t}")
        print(f"  [OK] Tensor operation (sum): {t_sum}")
    except Exception as e:
        print(f"  [FAIL] PyTorch tensor test failed: {e}")
        all_ok = False

    # Summary
    print("\n" + "=" * 60)
    if all_ok:
        print("  [SUCCESS] All checks passed. Environment is ready for Phase 2!")
    else:
        print("  [ERROR] Some checks failed. Please review the issues above.")
    print("=" * 60)

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
