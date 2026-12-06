"""Split results/80_holdout/configs/winners.json into gpusched jobs and (with --go) queue them.

Rules: a warm-started config (init_from) goes in the same chunk as its base and after it; chunks are otherwise
balanced by count. Each chunk runs `run_cv.py --exp 80_holdout --mode holdout --seeds 0,1,2` sequentially, so the
base checkpoint always exists before its fine-tune starts.
usage: python scripts/83_holdout_launch.py [--chunks 4] [--go]
Preregistration: results/000_STUDY_DESIGN_PREREGISTRATION.md (hold-out phase), results/070_FURTHER_OPTIMIZATION_PREREGISTRATION.md
"""
import argparse, json, subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "results/80_holdout/configs"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--chunks", type=int, default=4); ap.add_argument("--go", action="store_true")
    a = ap.parse_args()
    cfgs = json.load(open(CFG / "winners.json"))
    by_name = {c["name"]: c for c in cfgs}
    groups = []                       # list of lists; a base and its fine-tunes form one group
    used = set()
    for c in cfgs:
        if c.get("init_from"):
            continue
        g = [c] + [d for d in cfgs if d.get("init_from") and d["init_from"]["name"] == c["name"]]
        groups.append(g); used.update(x["name"] for x in g)
    for c in cfgs:
        if c["name"] not in used:
            raise SystemExit(f"{c['name']} warm-starts from a config not in winners.json")
    groups.sort(key=len, reverse=True)
    chunks = [[] for _ in range(min(a.chunks, len(groups)))]
    for g in groups:                  # greedy: put each group in the currently smallest chunk
        chunks.sort(key=len); chunks[0].extend(g)
    cmds = []
    for i, ch in enumerate(chunks):
        p = CFG / f"holdout_{i:02d}.json"; p.write_text(json.dumps(ch, indent=1))
        names = [c["name"] for c in ch]
        done = " && ".join(f"test -f results/80_holdout/{c['name']}_*/DONE_holdout_0-1-2" for c in ch)
        cmd = ["gpusched", "add", "--res", "gpu", "--vram", "3000", "--ram", "6000", "--threads", "2", "--name", f"ho_{i:02d}",
               "--cmd", f"OMP_NUM_THREADS=2 /opt/tljh/user/bin/python3 -I -u scripts/run_cv.py --exp 80_holdout --configs {p.relative_to(ROOT)} --seeds 0,1,2 --mode holdout",
               "--done", f"bash -c '{done}'"]
        print(f"chunk {i}: {names}")
        cmds.append(cmd)
    if a.go:
        for cmd in cmds:
            print(subprocess.run(cmd, capture_output=True, text=True).stdout.strip())
    else:
        print("(dry run; add --go to queue)")


if __name__ == "__main__":
    main()
