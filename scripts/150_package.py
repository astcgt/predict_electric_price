"""150 candidate packages for the course validation evaluator (prereg results/150_LOSSY_GAP_PREREGISTRATION.md, 封裝). Copies the
shipped package submission/ to candidates/<name>/, for an online candidate replaces bess/online.py and bess/deploy.py with the research
versions (online wrappers + run-state handling); everything else is byte-identical to the shipped package, writes the manifest's online section, zips
it, and (optionally) runs scripts/96_independent_check.py on the zip and the G3 plumbing check: the package's 366-day replay must
equal a harness-side rollout of the same wrapper on the package's raw combo forecasts (<= $0.01 per day). The shipped
submission/ and submission_ready.zip are not touched.
usage: python scripts/150_package.py --name lvl7 --online-lossy '{"type":"level","half_life":7}' [--online-lossless '{...}'] [--check] [--g3]
"""
from __future__ import annotations
import argparse, importlib, json, shutil, site, subprocess, sys, time, zipfile
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
CAND = ROOT / "candidates"


def replace_members(dst, man, member_src):
    """member_src: {"cbest": dir, "ebest:lossy": dir, ...} -> the package files of that logical member (per battery or both) are
    overwritten with <dir>/ckpt/full_seed{i}.pt.final in order; the manifest's sources record the new origin."""
    for key, d in member_src.items():
        logical, _, bat = key.partition(":")
        for b in (("lossless", "lossy") if not bat else (bat,)):
            ent = man["combo"][b]
            if logical not in ent["members"]:
                continue
            files = ent["members"][logical]; srcs = []
            for i, rel in enumerate(files):
                src = ROOT / d / "ckpt" / f"full_seed{i}.pt.final"
                assert src.exists(), src
                shutil.copy2(src, dst / rel); srcs.append(str(src.relative_to(ROOT)))
            ent["sources"][logical] = srcs
    return man


def build(name, online, member_src=None, extra=None):
    dst = CAND / name
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(ROOT / "submission", dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    if online:                                   # only an online candidate needs the research deploy/online modules
        for f in ("online.py", "deploy.py"):
            shutil.copy2(ROOT / "bess" / f, dst / "bess" / f)
    for src, rel in (extra or {}).items():       # 190: extra data files of a candidate (e.g. the analog library), relative to the package root
        (dst / rel).parent.mkdir(parents=True, exist_ok=True); shutil.copy2(ROOT / src, dst / rel)
    mp = dst / "saved_models/manifest.json"; man = json.loads(mp.read_text())
    for k in ("online", "online_lossless", "online_lossy"):
        man.pop(k, None)
    if member_src:
        man = replace_members(dst, man, member_src)
    man.update(online); man["candidate"] = {"name": name, "built": time.strftime("%Y-%m-%d %H:%M:%S"), "base": "submission/ (shipped package)" + (" + bess/online.py, bess/deploy.py" if online else "")}
    mp.write_text(json.dumps(man, indent=1))
    zp = CAND / f"{name}.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(dst.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                z.write(p, p.relative_to(dst))
    return dst, zp


def g3(dst, battery):
    """Package replay (deploy with the online state machine) vs harness rollout (raw combo forecast -> same wrapper class -> same
    solver) over the 366 trading days from a full battery; returns max |daily revenue difference| and the two totals."""
    sys.path.insert(0, str(dst)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.append(site.getusersitepackages())
    for m in list(sys.modules):
        if m == "bess" or m.startswith("bess."):
            del sys.modules[m]
    import bess.deploy as dep
    from bess.data import load_market
    from bess.evaluator import run_rollout
    from bess.solvers import solve_exact
    from bess.battery import eta_of, project
    market = load_market(ROOT / "data"); days = np.arange(market.n_days)
    fn = {"lossless": dep.schedule_lossless if hasattr(dep, "schedule_lossless") else None}.get(battery)
    sched = (lambda **o: dep.schedule(battery, **o))
    dep._ONLINE.clear()
    r_pkg = run_rollout(sched, market, days, battery)
    man, _, combos = dep._manifest(); kind, obj, fns = combos[battery]
    spec = man.get(f"online_{battery}", man.get("online"))
    w = dep._make_online(spec, battery) if spec else None
    eta = eta_of(battery)

    def harness(**o):
        p = np.asarray(obj([o])[0, 0, :, 0], float)
        if w is not None:
            if spec["type"] == "expert":
                from bess.combo import daytype_fn, mean7_fn
                ex = {"mean7": mean7_fn([o])[0, 0, :, 0], "daytype": daytype_fn([o])[0, 0, :, 0], **{k: np.asarray(f([o])[0, 0, :, 0], float) for k, f in fns.items()}}
                p = w(o, p, experts=ex)
            else:
                p = w(o, p)
        r = solve_exact(p, float(o["initial_energy"]), battery, terminal_value=0.0, time_limit=float(man.get("time_limit_s", 10)))
        a = r["actions"][:24] if r.get("actions") is not None else np.zeros(24)
        return project(np.asarray(a, float), float(o["initial_energy"]), eta)
    r_h = run_rollout(harness, market, days, battery)
    return {"max_abs_daily_diff": float(np.abs(r_pkg["daily_revenue"] - r_h["daily_revenue"]).max()), "package_total": r_pkg["total_revenue"],
            "harness_total": r_h["total_revenue"], "max_day_s": r_pkg["max_day_s"], "runtime_s": r_pkg["runtime_s"]}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True)
    ap.add_argument("--online-lossy", default=None); ap.add_argument("--online-lossless", default=None); ap.add_argument("--online", default=None)
    ap.add_argument("--member-src", action="append", default=[], help="logical[:battery]=results dir with ckpt/full_seed{i}.pt.final")
    ap.add_argument("--extra", action="append", default=[], help="repo-relative source file=path inside the package")
    ap.add_argument("--check", action="store_true"); ap.add_argument("--g3", action="store_true"); a = ap.parse_args()
    online = {}
    for k, v in (("online", a.online), ("online_lossless", a.online_lossless), ("online_lossy", a.online_lossy)):
        if v:
            online[k] = json.loads(v)
    member_src = dict(kv.split("=", 1) for kv in a.member_src)
    extra = dict(kv.split("=", 1) for kv in a.extra)
    dst, zp = build(a.name, online, member_src, extra)
    rec = {"name": a.name, "online": online, "member_src": member_src, "extra": extra, "zip": str(zp.relative_to(ROOT)), "zip_bytes": zp.stat().st_size}
    if a.g3:
        rec["g3"] = {b: g3(dst, b) for b in ("lossless", "lossy") if (f"online_{b}" in online or "online" in online)}
        print("G3", json.dumps(rec["g3"]), flush=True)
    if a.check:
        t0 = time.time()
        r = subprocess.run([sys.executable, str(ROOT / "scripts/96_independent_check.py"), "--zip", str(zp), "--save", str(CAND / f"{a.name}_schedules.npz")],
                           capture_output=True, text=True, cwd=ROOT)
        rec["check96"] = {"rc": r.returncode, "time_s": time.time() - t0, "tail": r.stdout[-3000:], "stderr_tail": r.stderr[-1500:]}
        print("96 rc", r.returncode, r.stdout[-1200:], flush=True)
    (CAND / f"{a.name}.json").write_text(json.dumps(rec, indent=1))


if __name__ == "__main__":
    main()
