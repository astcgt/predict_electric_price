"""130: scripts/run_cv.py with the information-time wrapper (scripts/lib130.InfoMarket) applied when a config carries an
"info" key ({"lag": 0|1, "fc": "target"|"decision"|"none"}). Everything else is the Runner unchanged (same folds, seeds,
schedulers, ledger, DONE markers). Configs without "info" (the y7 channel cells) run exactly as run_cv.py would.

usage: python scripts/130_run_cv.py --exp 130_info --configs results/130_info/configs/<name>.json --seeds 0,1 --mode dev
Preregistration: results/130_INFO_ABLATION_PREREGISTRATION.md
"""
from __future__ import annotations
import argparse, json, sys, time, os, site
from pathlib import Path
_us = site.getusersitepackages()                      # python -I drops the user site-packages where torch lives
if _us not in sys.path:
    sys.path.append(_us)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import torch
from bess.cv import Runner
from lib130 import wrap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--configs", required=True)
    ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--mode", default="dev")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    lock = Path(args.configs).with_suffix(".lock")
    if lock.exists():
        try:
            other = int(lock.read_text().strip()); os.kill(other, 0)
            print(f"another run (pid {other}) is working on {args.configs}; exiting"); return
        except (ValueError, ProcessLookupError, PermissionError):
            pass
    lock.write_text(str(os.getpid()))
    seeds = [int(s) for s in args.seeds.split(",")]
    for cfg in json.loads(Path(args.configs).read_text()):
        r = Runner(args.exp, cfg, seeds, args.device, mode=args.mode)
        if cfg.get("info"):
            r.market = wrap(r.market, cfg["info"])
        done = r.dir / f"DONE_{args.mode}_{'-'.join(map(str, seeds))}"
        if done.exists():
            print("skip", r.name); continue
        r.run()
        if cfg.get("info"):
            (r.dir / "info_fallback_days.json").write_text(json.dumps(sorted(r.market.fallback_days)))
        done.write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    lock.unlink(missing_ok=True)
    print("ALL DONE")


if __name__ == "__main__":
    main()
