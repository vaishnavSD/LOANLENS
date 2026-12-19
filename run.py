"""Run the case study from any working directory."""
from pathlib import Path
import os
import subprocess
import sys

root = Path(__file__).resolve().parent
os.environ.update(MPLBACKEND="Agg", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="3")
os.environ.setdefault("MPLCONFIGDIR", str(root / "artifacts/mpl"))
subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests"], cwd=root, check=True)
for name in ("download_data", "run_eda", "train_all", "predict", "fairness_threshold",
             "diagnostics", "report", "slides", "package"):
    print(f"Running {name}", flush=True)
    subprocess.run([sys.executable, "-u", root / "scripts" / f"{name}.py"], cwd=root, check=True)
