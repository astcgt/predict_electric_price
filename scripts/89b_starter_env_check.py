"""Run the packaged entrypoints through the course starter's own BatteryEnv / validate_schedule (starter_raw/battery_submission_starter/env.py)
on the starter's synthetic 3-day example (same flow as the starter's verify_submission.py, minus its check that the packaged predictor
is the baseline Transformer, which only applies to the starter's own layout). Checks: (24,1) finite output, feasibility under the
official validator, day-to-day energy bookkeeping, three start SoCs, both batteries. Synthetic interface test, not revenue evidence.
usage: python scripts/89b_starter_env_check.py [--zip submission_ready.zip]
"""
import argparse, subprocess, sys, tempfile, zipfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
STARTER = ROOT / "starter_raw/battery_submission_starter"
TEST = r'''
import sys, inspect, importlib
from pathlib import Path
import numpy as np
sub, starter = sys.argv[1], sys.argv[2]
sys.path.insert(0, starter)          # env.py (official battery semantics)
sys.path.insert(0, sub)              # our schedule_lossless/schedule_lossy shadow the starter's
from env import BatteryEnv, validate_schedule
sl = importlib.import_module("schedule_lossless"); sy = importlib.import_module("schedule_lossy")
assert sl.__file__.startswith(sub) and sy.__file__.startswith(sub), (sl.__file__, sy.__file__)
for fn in (sl.schedule_lossless, sy.schedule_lossy):
    assert len(inspect.signature(fn).parameters) == 9
def example_day(i):
    h = np.arange(24, dtype=float)
    return dict(day_idx=i, month=1, day_of_month=i + 1, day_of_week=(i % 7) + 1,
                forecast=1100 + 50 * np.sin(2 * np.pi * h / 24) + 3 * i,
                realized_load=1100 + 40 * np.sin(2 * np.pi * (h + 1) / 24) + 3 * i,
                realized_price=45 + 20 * np.sin(2 * np.pi * (h - 7) / 24) + 0.2 * i)
history = [example_day(i) for i in range(7)]; days = [example_day(i + 7) for i in range(3)]
for battery, fn in (("lossless", sl.schedule_lossless), ("lossy", sy.schedule_lossy)):
    for s0 in (0.0, 2.5, 5.0):
        env = BatteryEnv(days, initial_energy=s0, battery=battery, history_days=history); total = 0.0; nz = 0.0
        for _ in days:
            obs = env.get_observation()
            args = (obs["month"], obs["day_of_month"], obs["day_of_week"], float(obs["initial_energy"]), int(obs["days_remaining"]),
                    obs["forecast"].reshape(24, 1), obs["past_forecasts"], obs["past_realized_load"], obs["past_realized_prices"])
            a = np.asarray(fn(*args), dtype=np.float64)
            assert a.shape == (24, 1) and np.isfinite(a).all(), a.shape
            chk = validate_schedule(a, env.energy, battery); ex = env.apply_day(a)
            assert abs(chk["end_energy"] - ex["end_energy"]) <= 1e-6
            total += ex["daily_revenue"]; nz += float(np.abs(a).sum())
        assert env.day_index == len(days)
        assert nz > 0, f"{battery} s0={s0}: all-zero schedules"
        print(f"OK {fn.__name__}: 3/3 days; start SoC {s0:.1f}; end SoC {env.energy:.4f}; synthetic ${total:.2f}; |a| sum {nz:.2f}")
print("STARTER-ENV PASS")
'''


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--zip", default="submission_ready.zip"); a = ap.parse_args()
    assert (STARTER / "env.py").exists(), STARTER
    tmp = Path(tempfile.mkdtemp(prefix="bess_starter_"))
    with zipfile.ZipFile(ROOT / a.zip) as z:
        z.extractall(tmp)
    r = subprocess.run([sys.executable, "-c", TEST, str(tmp), str(STARTER)], capture_output=True, text=True, cwd=tmp)
    print(r.stdout.strip()); print(r.stderr.strip()[-2000:], file=sys.stderr)
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()
