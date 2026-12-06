"""Assemble the evaluator-ready submission folder + zip from a manifest of trained member files.

usage: python scripts/build_submission.py --members results/.../ckpt/full_seed0.pt.final ... --kind forecast --out submission
"""
import argparse, json, shutil, zipfile, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
MODULES = ["__init__.py", "battery.py", "data.py", "features.py", "models.py", "train.py", "solvers.py", "deploy.py",
           "policy.py", "dfl.py", "cv.py", "evaluator.py", "classical.py", "diffusion.py", "online.py"]
ENTRY = '''"""Official evaluator entrypoint ({fn}). Delegates to bess.deploy (CPU, offline, no hidden files)."""
import sys
from pathlib import Path
_here = str(Path(__file__).resolve().parent)
if _here not in sys.path:
    sys.path.insert(0, _here)
from bess.deploy import schedule as _schedule


def {fn}(month, day, weekday, initial_energy, days_remaining, net_load_forecast,
             past_net_load_forecasts, past_realized_net_load, past_realized_da_prices):
    return _schedule("{battery}", month, day, weekday, initial_energy, days_remaining, net_load_forecast,
                     past_net_load_forecasts, past_realized_net_load, past_realized_da_prices)
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", nargs="+", required=True)
    ap.add_argument("--kind", default="forecast")
    ap.add_argument("--out", default="submission")
    ap.add_argument("--time-limit", type=float, default=10.0)
    ap.add_argument("--horizon-used", type=int, default=1)
    ap.add_argument("--terminal-value", type=float, default=0.0)
    ap.add_argument("--zip", default="submission_ready.zip")
    a = ap.parse_args()
    out = ROOT / a.out
    if out.exists():
        shutil.rmtree(out)
    (out / "bess").mkdir(parents=True)
    (out / "saved_models").mkdir()
    (out / "scripts").mkdir()
    for m in MODULES:
        shutil.copy(ROOT / "bess" / m, out / "bess" / m)
    for s in sorted((ROOT / "scripts").glob("*.py")):
        shutil.copy(s, out / "scripts" / s.name)
    members = []
    for i, m in enumerate(a.members):
        dst = f"saved_models/member_{i:02d}.pt"
        shutil.copy(m, out / dst)
        members.append(dst)
    (out / "saved_models" / "manifest.json").write_text(json.dumps(
        {"kind": a.kind, "members": members, "time_limit_s": a.time_limit, "horizon_used": a.horizon_used,
         "terminal_value": a.terminal_value, "built": time.strftime("%Y-%m-%d %H:%M:%S"), "sources": a.members}, indent=1))
    for fn, bat in (("schedule_lossless", "lossless"), ("schedule_lossy", "lossy")):
        (out / f"{fn}.py").write_text(ENTRY.format(fn=fn, battery=bat))
    shutil.copy(ROOT / "requirements.txt", out / "requirements.txt") if (ROOT / "requirements.txt").exists() else None
    if (ROOT / "submission_README.md").exists():
        shutil.copy(ROOT / "submission_README.md", out / "README.md")
    (out / "data").mkdir(exist_ok=True)
    (out / "data" / "README.txt").write_text("Place training_data.csv and initial_history.csv here to retrain (not needed for inference).\n")
    zpath = ROOT / a.zip
    if zpath.exists():
        zpath.unlink()
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in out.rglob("*"):
            if f.is_file() and "__pycache__" not in f.parts:
                z.write(f, f.relative_to(out))
    print("built", out, "->", zpath, f"{zpath.stat().st_size/1e6:.2f} MB")


if __name__ == "__main__":
    main()
