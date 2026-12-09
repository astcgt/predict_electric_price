"""Independent end-to-end check of a submission zip, written against the course specification rather than the bess package.

Child process (python -I, run from the extracted zip, training-only packages blocked, pinned to 4 CPUs when taskset exists):
  * imports schedule_lossless / schedule_lossy from the extracted zip and checks the nine-argument signatures;
  * reads the course CSVs with the csv module (no pandas, no bess.data) and checks columns, 24 hours per day, hour order and the
    calendar (consecutive dates, 1 = Sunday);
  * builds the nine inputs itself (rows = hours, column 1 = yesterday ... column 7 = seven days ago, today's forecast only);
  * replays every trading day from a full battery (5 MWh) with its own battery equations at the official tolerance 1e-7
    (SoC in [-1e-7, 5+1e-7], |p| <= 2.5+1e-7), carrying SoC between days, as the course evaluator does;
  * runs 3-day replays from start SoC 0, 1.3, 2.5, 4.9, 5.0 at several dates, input-format variants, repeated calls
    (determinism) and stressed price histories; records wall time, per-day time, peak RSS and whether CUDA was touched.
Parent process (repo environment): checks the CSV loader against bess.data, and the normalisation statistics stored in every
checkpoint against statistics recomputed from the 366 training days.
usage: python scripts/96_independent_check.py --zip submission_ready.zip [--save schedules.npz] [--compare other.npz]
Exit code 0 only if every check passes.
"""
from __future__ import annotations
import argparse, json, shutil, subprocess, sys, tempfile, zipfile
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]

CHILD = r'''
import sys, os, csv, json, time, inspect, datetime, resource, importlib
sys.path.append(os.path.expanduser("~/.local/lib/python%d.%d/site-packages" % sys.version_info[:2]))   # -I drops the user site
BLOCK = ("pandas", "sklearn", "lightgbm", "matplotlib", "seaborn", "statsmodels")
for m in BLOCK:
    sys.modules[m] = None
sub, data_dir, save = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, sub)
import numpy as np
TOL, SMAX, PMAX = 1e-7, 5.0, 2.5
ARGS = ["month", "day", "weekday", "initial_energy", "days_remaining", "net_load_forecast", "past_net_load_forecasts",
        "past_realized_net_load", "past_realized_da_prices"]
COLS = ["month", "day_of_month", "day_of_week", "hour", "da_net_load_forecast_mw", "realized_net_load_mw", "da_price_usd_per_mwh"]
fails, report = [], {}
def check(ok, msg):
    if not ok:
        fails.append(msg)
    return ok

t_imp = time.perf_counter()
mods = {}
for name in ("schedule_lossless", "schedule_lossy"):
    mod = importlib.import_module(name)
    check(os.path.realpath(mod.__file__).startswith(os.path.realpath(sub)), f"{name} imported from {mod.__file__}")
    fn = getattr(mod, name)
    params = list(inspect.signature(fn).parameters)
    check(params == ARGS, f"{name} signature {params}")
    mods[name] = fn
import bess.deploy as dep
check(os.path.realpath(dep.__file__).startswith(os.path.realpath(sub)), f"bess.deploy imported from {dep.__file__}")
report["import_s"] = round(time.perf_counter() - t_imp, 3)

# ---------------------------------------------------------------- data, read independently
def read(path):
    with open(path, newline="") as f:
        r = csv.reader(f); head = next(r); rows = [[float(x) for x in row] for row in r]
    if head[-1] == "da_price_used_per_mwh":
        head[-1] = COLS[-1]
    check(head == COLS, f"{path}: columns {head}")
    a = np.asarray(rows)
    check(len(a) % 24 == 0, f"{path}: {len(a)} rows not a multiple of 24")
    d = a.reshape(-1, 24, 7)
    check(bool((d[:, :, 3] == np.arange(1, 25)).all()), f"{path}: hour column is not 1..24 in order")
    for k in (0, 1, 2):
        check(bool((d[:, :, k] == d[:, :1, k]).all()), f"{path}: calendar column {COLS[k]} changes within a day")
    check(bool(np.isfinite(a).all()), f"{path}: non-finite values")
    return d
hist, train = read(os.path.join(data_dir, "initial_history.csv")), read(os.path.join(data_dir, "training_data.csv"))
check(len(hist) == 7, f"initial_history has {len(hist)} days")
D = np.concatenate([hist, train])                    # (7+N, 24, 7)
N = len(train)
report["trading_days"] = N
# calendar: consecutive dates, weekday 1 = Sunday; the year is inferred from the first trading day's weekday
def cal_ok(first):
    return all(((dt := first + datetime.timedelta(days=i)).month, dt.day, (dt.isoweekday() % 7) + 1) == tuple(int(x) for x in D[i, 0, :3])
               for i in range(len(D)))
yrs = [y for y in range(2000, 2040) if cal_ok(datetime.date(y, int(train[0, 0, 0]), int(train[0, 0, 1])) - datetime.timedelta(days=7))]
check(len(yrs) > 0, "no calendar year makes the dates consecutive with weekday 1 = Sunday")
yr = yrs[0] if yrs else 0
first = datetime.date(yr or 2000, int(train[0, 0, 0]), int(train[0, 0, 1])) - datetime.timedelta(days=7)
report["calendar"] = f"{first} .. {first + datetime.timedelta(days=len(D) - 1)} consecutive (year inferred {yr})"
FC, LOAD, PRICE = D[:, :, 4], D[:, :, 5], D[:, :, 6]

def inputs(i, s, dr):
    """Nine inputs for trading day i (0-based): rows = hours, column j = j+1 days ago. Today's price/load are never passed."""
    k = i + 7
    past = lambda X: np.stack([X[k - 1 - j] for j in range(7)], 1)     # (24,7), column 0 = yesterday
    return (int(D[k, 0, 0]), int(D[k, 0, 1]), int(D[k, 0, 2]), float(s), int(dr), FC[k].reshape(24, 1).copy(),
            past(FC), past(LOAD), past(PRICE))

def step(s, p, eta):
    return s + eta * max(p, 0.0) + min(p, 0.0) / eta

def check_day(a, s, eta, tag):
    ok = check(isinstance(a, np.ndarray), f"{tag}: output type {type(a)}")
    a = np.asarray(a)
    ok &= check(a.shape == (24, 1), f"{tag}: shape {a.shape}")
    ok &= check(np.isrealobj(a) and bool(np.isfinite(a).all()), f"{tag}: non-finite or complex output")
    traj = [s]
    for t, p in enumerate(np.asarray(a, float).reshape(-1)):
        ok &= check(-PMAX - TOL <= p <= PMAX + TOL, f"{tag} h{t+1}: power {p}")
        s = step(s, p, eta); traj.append(s)
        ok &= check(-TOL <= s <= SMAX + TOL, f"{tag} h{t+1}: SoC {s}")
    return s, np.asarray(traj), ok

def rollout(fn, eta, days, s0, tag):
    s, rev, times, acts, trajs = s0, [], [], [], []
    for n, i in enumerate(days):
        x = inputs(i, s, len(days) - n - 1)
        t0 = time.perf_counter(); a = fn(*x); times.append(time.perf_counter() - t0)
        s, traj, ok = check_day(a, s, eta, f"{tag} day {i}")
        if not ok:
            break
        a = np.asarray(a, float).reshape(-1)
        rev.append(float(-(PRICE[i + 7] * a).sum())); acts.append(a); trajs.append(traj)
    return dict(total=float(sum(rev)), rev=np.asarray(rev), times=np.asarray(times), acts=np.asarray(acts), trajs=np.asarray(trajs))

out_arrays = {}
for name, eta in (("schedule_lossless", 1.0), ("schedule_lossy", 0.95)):
    fn, b = mods[name], name.split("_")[1]
    r = {}
    t0 = time.perf_counter()
    full = rollout(fn, eta, list(range(N)), SMAX, f"{b} full")
    r["full_year"] = dict(days=len(full["rev"]), total_usd=round(full["total"], 2), wall_s=round(time.perf_counter() - t0, 2),
                          max_day_s=round(float(full["times"].max()), 3), mean_day_s=round(float(full["times"].mean()), 4),
                          zero_days=int((np.abs(full["acts"]).sum(1) == 0).sum()),
                          min_soc=float(full["trajs"].min()), max_soc=float(full["trajs"].max()),
                          max_charge=float(full["acts"].max()), max_discharge=float(full["acts"].min()))
    check(len(full["rev"]) == N, f"{b}: full-year replay stopped early")
    out_arrays[f"{b}_acts"] = full["acts"]
    # arbitrary start SoC, 3-day runs at several dates (first days, mid-year, the last 3 days with days_remaining -> 0)
    starts = {}
    for s0 in (0.0, 1.3, 2.5, 4.9, 5.0):
        tots = []
        for d0 in (0, 150, 250, N - 3):
            rr = rollout(fn, eta, list(range(d0, d0 + 3)), s0, f"{b} s0={s0} d0={d0}")
            check(len(rr["rev"]) == 3, f"{b} s0={s0} d0={d0}: stopped")
            tots.append(round(rr["total"], 2))
            if d0 == 150:
                starts.setdefault("first_action", {})[str(s0)] = round(float(rr["acts"][0][0]), 4)
        starts[str(s0)] = tots
    r["start_soc_3day_totals_usd"] = starts
    # input-format variants must give the same schedule
    x = list(inputs(200, 2.0, 10)); ref = np.asarray(fn(*x))
    variants = {"fc_flat": [*x[:5], x[5].reshape(24), *x[6:]], "lists": [*x[:5], x[5].tolist(), x[6].tolist(), x[7].tolist(), x[8].tolist()],
                "np_scalars": [np.int64(x[0]), np.int64(x[1]), np.int64(x[2]), np.float64(x[3]), np.int64(x[4]), *x[5:]],
                "0d_arrays": [np.array(x[0]), np.array(x[1]), np.array(x[2]), np.array(x[3]), np.array(x[4]), *x[5:]],
                "1x1_arrays": [np.array([[x[0]]]), np.array([[x[1]]]), np.array([[x[2]]]), np.array([[x[3]]]), np.array([[x[4]]]), *x[5:]],
                "float_calendar": [float(x[0]), float(x[1]), float(x[2]), x[3], float(x[4]), *x[5:]]}
    r["input_variants"] = {}
    for k, v in variants.items():
        got = np.asarray(fn(*v))
        r["input_variants"][k] = bool(check(got.shape == (24, 1) and np.array_equal(got, ref), f"{b}: input variant {k} differs"))
    # determinism: same inputs, repeated calls
    reps = [np.asarray(fn(*inputs(d, 3.3, 5))) for d in (40, 40, 40)]
    r["deterministic"] = bool(check(all(np.array_equal(reps[0], q) for q in reps[1:]), f"{b}: repeated calls differ"))
    # stressed histories (prices x10, all negative, a 2000 $/MWh spike, flat): output must stay finite and feasible
    stress = {}
    for k, f_ in (("x10", lambda p: 10 * p), ("negative", lambda p: -np.abs(p) - 5), ("spike", lambda p: np.where(np.arange(24)[:, None] == 18, 2000.0, p)),
                  ("flat", lambda p: np.full_like(p, 30.0))):
        x = list(inputs(100, 2.5, 3)); x[8] = f_(x[8])
        a = fn(*x); _, _, ok = check_day(a, 2.5, eta, f"{b} stress {k}")
        stress[k] = dict(ok=bool(ok), abs_sum=round(float(np.abs(np.asarray(a)).sum()), 3))
    r["stress"] = stress
    report[b] = r
import torch
report["cuda_initialized"] = bool(torch.cuda.is_initialized())
check(not report["cuda_initialized"], "CUDA was initialised during inference")
report["torch_threads"] = torch.get_num_threads()
report["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
check(report["peak_rss_mb"] < 6144, "peak RSS above 6 GB")
loaded = [m for m in sys.modules if m.split(".")[0] in BLOCK and sys.modules[m] is not None]
check(not loaded, f"training-only packages loaded: {loaded}")
np.savez(save, **out_arrays)
report["fails"] = fails[:50]
report["n_fails"] = len(fails)
print("REPORT " + json.dumps(report))
'''


def parent_checks():
    """Repo-side cross-checks: bess.data observations == independent construction; checkpoint norms == statistics from the CSVs."""
    sys.path.insert(0, str(ROOT))
    import torch
    from bess.data import load_market
    from bess.features import fit_norm
    m = load_market()
    out, fails = {}, []
    # observation construction: column j = j+1 days ago, today's realised values never included
    for i in (0, 1, 100, m.n_days - 1):
        o = m.obs(i, 5.0, 0); k = i + 7
        for j in range(7):
            if not (np.array_equal(o["past_realized_da_prices"][:, j], m.price[k - 1 - j]) and np.array_equal(o["past_realized_net_load"][:, j], m.load[k - 1 - j])
                    and np.array_equal(o["past_net_load_forecasts"][:, j], m.fc[k - 1 - j])):
                fails.append(f"bess.data obs day {i} column {j}")
        if not np.array_equal(o["net_load_forecast"].reshape(24), m.fc[k]):
            fails.append(f"bess.data obs day {i} forecast")
    pkg = ROOT / "submission" if (ROOT / "submission/saved_models").is_dir() else ROOT     # repository checkout or extracted package
    man = json.loads((pkg / "saved_models/manifest.json").read_text())
    paths = sorted({p for ent in man["combo"].values() for v in ent["members"].values() for p in v})
    ref = fit_norm(m, np.arange(m.n_days))
    norms = {}
    for p in paths:
        ck = torch.load(pkg / p, map_location="cpu", weights_only=False)
        n = ck["norm"]
        diff = max(abs(n[k] - ref[k]) for k in ("fc_mean", "fc_std", "price_mean", "price_std") if k in n)
        norms[p] = {"seed": ck["cfg"].get("seed"), "name": ck["cfg"].get("name"), "max_norm_diff": diff}
        if diff > 1e-6:
            fails.append(f"{p}: norm differs from the 366-day statistics by {diff}")
    out["norm_check"] = norms
    out["fails"] = fails
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default="submission_ready.zip"); ap.add_argument("--data", default=str(ROOT / "data"))
    ap.add_argument("--save", default=None); ap.add_argument("--compare", default=None); ap.add_argument("--skip-parent", action="store_true")
    a = ap.parse_args()
    tmp = Path(tempfile.mkdtemp(prefix="bess_indep_"))
    with zipfile.ZipFile(Path(a.zip).resolve()) as z:
        z.extractall(tmp)
    save = a.save or str(tmp / "schedules.npz")
    cmd = [sys.executable, "-I", "-c", CHILD, str(tmp), str(Path(a.data).resolve()), save]
    if shutil.which("taskset"):
        cmd = ["taskset", "-c", "0-3"] + cmd
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=tmp)
    line = next((l for l in r.stdout.splitlines() if l.startswith("REPORT ")), None)
    if r.returncode != 0 or line is None:
        print(r.stdout[-3000:]); print(r.stderr[-5000:], file=sys.stderr); sys.exit(1)
    rep = json.loads(line[7:])
    rep["pinned_cpus"] = "0-3" if shutil.which("taskset") else "not pinned (no taskset)"
    if not a.skip_parent:
        rep["parent"] = parent_checks()
    if a.compare:
        A, B = np.load(save), np.load(a.compare)
        rep["compare"] = {k: {"identical": bool(np.array_equal(A[k], B[k])), "max_abs_diff": float(np.abs(A[k] - B[k]).max())} for k in A.files}
    print(json.dumps(rep, indent=1))
    bad = rep["n_fails"] + len(rep.get("parent", {}).get("fails", [])) + sum(not v["identical"] for v in rep.get("compare", {}).values())
    print("INDEPENDENT CHECK", "PASS" if bad == 0 else f"FAIL ({bad})")
    sys.exit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
