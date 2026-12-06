"""Queue run_cv jobs on gpusched for every configs file matching a glob (one job per file), with a done-check built from
each config's name + cfg_hash.  usage: python scripts/90_launch.py --exp 90c_hpsearch --glob 'results/90c_hpsearch/configs/*.json'
--seeds 0,1 --mode dev --prefix hp [--vram 3000 --ram 6000 --threads 2] [--go]
"""
from __future__ import annotations
import argparse, glob, json, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bess.cv import cfg_hash


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True); ap.add_argument("--glob", required=True); ap.add_argument("--seeds", default="0,1")
    ap.add_argument("--mode", default="dev"); ap.add_argument("--prefix", required=True)
    ap.add_argument("--vram", default="3000"); ap.add_argument("--ram", default="6000"); ap.add_argument("--threads", default="2")
    ap.add_argument("--go", action="store_true"); a = ap.parse_args()
    tag = "-".join(a.seeds.split(","))
    for i, p in enumerate(sorted(glob.glob(a.glob))):
        p = Path(p).resolve(); cfgs = json.loads(p.read_text())
        done = " && ".join(f"test -f results/{a.exp}/{c['name']}_{cfg_hash(c)}/DONE_{a.mode}_{tag}" for c in cfgs)
        name = f"{a.prefix}_{p.stem}"
        cmd = ["gpusched", "add", "--res", "gpu", "--vram", a.vram, "--ram", a.ram, "--threads", a.threads, "--name", name,
               "--cmd", f"OMP_NUM_THREADS={a.threads} /opt/tljh/user/bin/python3 -I -u scripts/run_cv.py --exp {a.exp} --configs {p.relative_to(ROOT)} --seeds {a.seeds} --mode {a.mode}",
               "--done", f"bash -c '{done}'"]
        print(name, [c["name"] for c in cfgs])
        if a.go:
            print(subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT).stdout.strip())
    if not a.go:
        print("(dry run; add --go to queue)")


if __name__ == "__main__":
    main()
