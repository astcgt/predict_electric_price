"""Run a list of configs through the CV/hold-out Runner. Resumable.

usage: python scripts/run_cv.py --exp 10_s1 --configs path.json [--seeds 0,1,2] [--mode dev|holdout] [--device cuda]
Writes results/<exp>/<name>_<hash>/summary.json per config and a DONE marker per config.

Preregistrations: results/000_STUDY_DESIGN_PREREGISTRATION.md, results/010_S1_PTO_PREREGISTRATION.md
(each later experiment adds its own preregistration file under results/ before its configs are scheduled).
"""
from __future__ import annotations
import argparse, json, sys, time, os, site
from pathlib import Path
# python -I drops the user site-packages where torch/lightgbm live; add it back explicitly.
_us = site.getusersitepackages()
if _us not in sys.path:
    sys.path.append(_us)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from bess.cv import Runner, RESULTS, cfg_hash


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--configs", required=True)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--mode", default="dev")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--only", default=None, help="comma-separated config names to run")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    # one live process per configs file: a duplicate queue entry exits immediately instead of clashing
    lock = Path(args.configs).with_suffix(".lock")
    if lock.exists():
        try:
            other = int(lock.read_text().strip())
            os.kill(other, 0)
            print(f"another run_cv (pid {other}) is working on {args.configs}; exiting"); return
        except (ValueError, ProcessLookupError, PermissionError):
            pass
    lock.write_text(str(os.getpid()))
    seeds = [int(s) for s in args.seeds.split(",")]
    cfgs = json.loads(Path(args.configs).read_text())
    if args.only:
        keep = set(args.only.split(","))
        cfgs = [c for c in cfgs if c.get("name") in keep]
    for cfg in cfgs:
        r = Runner(args.exp, cfg, seeds, args.device, mode=args.mode)
        done = r.dir / f"DONE_{args.mode}_{'-'.join(map(str, seeds))}"
        if done.exists():
            print("skip", r.name); continue
        r.run()
        done.write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    lock.unlink(missing_ok=True)
    print("ALL DONE")


if __name__ == "__main__":
    main()
