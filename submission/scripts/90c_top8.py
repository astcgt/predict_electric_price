"""090-C: after the random search, re-run the top-8 configs (by seed-mean dev total, union of the two batteries' top-8) with a
third seed (seeds 0,1 are resumed from disk, so only seed 2 is trained). Seed 2 is replication only: selection used seeds 0,1.
usage: python scripts/90c_top8.py [--go]"""
import argparse, glob, json, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(); ap.add_argument("--go", action="store_true"); a = ap.parse_args()
rows = []
for f in glob.glob(str(ROOT / "results/90c_hpsearch/*/summary.json")):
    s = json.load(open(f))
    if len([k for k in s["folds"] if k.endswith("/0")]) == 10 and len([k for k in s["folds"] if k.endswith("/1")]) == 10:
        rows.append((s["name"], s["totals"]["lossless"]["seed_mean"], s["totals"]["lossy"]["seed_mean"], json.load(open(Path(f).parent / "config.json"))))
top = set(n for n, *_ in sorted(rows, key=lambda r: -r[1])[:8]) | set(n for n, *_ in sorted(rows, key=lambda r: -r[2])[:8])
cfgs = [r[3] for r in rows if r[0] in top]
out = ROOT / "results/90c_hpsearch/configs/top8.json"; out.write_text(json.dumps(cfgs, indent=1))
print(f"{len(rows)} complete configs; top-8 union = {len(cfgs)}: {sorted(top)}")
(ROOT / "results/90c_hpsearch/top8_selection.json").write_text(json.dumps({"n_complete": len(rows), "top8_union": sorted(top),
    "ranking_lossless": [r[0] for r in sorted(rows, key=lambda r: -r[1])[:8]], "ranking_lossy": [r[0] for r in sorted(rows, key=lambda r: -r[2])[:8]]}, indent=1))
if a.go:
    subprocess.run([sys.executable, str(ROOT / "scripts/90_launch.py"), "--exp", "90c_hpsearch", "--glob", str(out), "--seeds", "0,1,2", "--prefix", "hp3", "--go"], check=True)
