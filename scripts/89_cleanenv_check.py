"""Clean-environment check of the submission zip: isolated interpreter (python -I), training-only packages blocked
(pandas, scikit-learn, lightgbm, matplotlib, seaborn, statsmodels raise ImportError), both entrypoints called on synthetic
inputs; the schedules must be finite, shaped (24,) or (24,1) and not all zero (the all-zero schedule is the failure fallback).
usage: python scripts/89_cleanenv_check.py [--zip submission_ready.zip]
"""
import argparse, os, subprocess, sys, tempfile, zipfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
TEST = r'''
import sys, os, json, importlib
sys.path.append(os.path.expanduser("~/.local/lib/python%d.%d/site-packages" % sys.version_info[:2]))   # -I drops the user site (torch lives there)
BLOCK = ("pandas", "sklearn", "lightgbm", "matplotlib", "seaborn", "statsmodels")
for m in BLOCK:
    sys.modules[m] = None
sub = sys.argv[1]; sys.path.insert(0, sub)
import numpy as np
sl = importlib.import_module("schedule_lossless").schedule_lossless
sy = importlib.import_module("schedule_lossy").schedule_lossy
import bess.deploy as dep
assert dep.__file__.startswith(sub), dep.__file__
rng = np.random.default_rng(0)
hist_p = 20 + 10 * rng.random((7, 24)); hist_nl = 5 + rng.random((7, 24)); hist_f = hist_nl + 0.3 * rng.standard_normal((7, 24))
out = {}
for name, fn in (("lossless", sl), ("lossy", sy)):
    a = np.asarray(fn(3, 15, 6, 2.5, 10, 5 + rng.random(24), hist_f, hist_nl, hist_p), dtype=float)
    assert a.shape in ((24,), (24, 1)), a.shape
    assert np.isfinite(a).all()
    assert np.abs(a).sum() > 0, f"{name}: all-zero schedule (fallback?)"
    out[name] = {"abs_sum": round(float(np.abs(a).sum()), 3), "max": float(a.max()), "min": float(a.min())}
loaded = [m for m in sys.modules if m.split(".")[0] in BLOCK and sys.modules[m] is not None]
assert not loaded, loaded
print("CLEAN-ENV OK", json.dumps(out))
'''


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--zip", default="submission_ready.zip"); a = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="bess_cleanenv_"))
    with zipfile.ZipFile(ROOT / a.zip) as z:
        z.extractall(tmp)
    r = subprocess.run([sys.executable, "-I", "-c", TEST, str(tmp)], capture_output=True, text=True, cwd=tmp)
    print(r.stdout.strip()); print(r.stderr.strip()[-2000:], file=sys.stderr)
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()
