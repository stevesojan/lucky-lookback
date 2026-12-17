"""Shared setup: single-threaded BLAS per worker, project path, output helpers."""
import os, sys, pathlib
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(v, "1")
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RES = ROOT / "results"
CACHE = RES / "cache"
CACHE.mkdir(parents=True, exist_ok=True)
GRID = list(range(5, 251))
