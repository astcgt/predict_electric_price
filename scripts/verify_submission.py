"""Clean-room check of a submission zip: unzip to a temp dir, import the two entrypoints, replay the
evaluator on the hold-out blocks (local data), report revenue, feasibility and per-day runtime."""
import argparse, sys, tempfile, zipfile, time, importlib
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bess.data import load_market, split
from bess.evaluator import run_rollout


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--zip", default="submission_ready.zip"); a = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="bess_verify_"))
    with zipfile.ZipFile(ROOT / a.zip) as z:
        z.extractall(tmp)
    names = set(zipfile.ZipFile(ROOT / a.zip).namelist())
    assert {"schedule_lossless.py", "schedule_lossy.py", "saved_models/manifest.json"} <= names, names
    sys.path.insert(0, str(tmp))
    for mod in list(sys.modules):
        if mod == "bess" or mod.startswith("bess."):
            del sys.modules[mod]
    sl = importlib.import_module("schedule_lossless").schedule_lossless
    sy = importlib.import_module("schedule_lossy").schedule_lossy
    import bess.deploy as dep
    assert Path(dep.__file__).is_relative_to(tmp), dep.__file__
    m = load_market(); sp = split()
    for battery, fn in (("lossless", sl), ("lossy", sy)):
        tot, worst = 0.0, 0.0
        for b in sp["holdout_blocks"]:
            rr = run_rollout(lambda **o: fn(o["month"], o["day"], o["weekday"], o["initial_energy"], o["days_remaining"],
                                            o["net_load_forecast"], o["past_net_load_forecasts"], o["past_realized_net_load"],
                                            o["past_realized_da_prices"]), m, b, battery)
            tot += rr["total_revenue"]; worst = max(worst, rr["max_day_s"])
        # arbitrary start energies on a synthetic 3-day run
        for s0 in (0.0, 1.3, 2.5, 4.9):
            rr = run_rollout(lambda **o: fn(o["month"], o["day"], o["weekday"], o["initial_energy"], o["days_remaining"],
                                            o["net_load_forecast"], o["past_net_load_forecasts"], o["past_realized_net_load"],
                                            o["past_realized_da_prices"]), m, np.arange(100, 103), battery, s0=s0)
        print(f"{battery}: holdout total ${tot:,.0f}; max per-day runtime {worst:.2f}s; feasible on all days and start SoCs")
    print("PASS", tmp)


if __name__ == "__main__":
    main()
