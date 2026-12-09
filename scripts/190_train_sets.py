"""190 GPU stage (prereg results/190_FRAME_SHIFT_COUPLING_PREREGISTRATION.md, S2/S3): member sets for the seasonal-shift testbed.
REV  = the four shipped member configs (results/100_forward/*/config.json, unchanged) trained on dev blocks 3-9, tested on 0-2;
REV+0 / REV+01 add the revealed blocks 0 / 0,1 (periodic-refit simulation); STL+6 / STL+67 add blocks 6 / 6,7 to blocks 0-2
(the stored forward set 3 is the STL base). w3 variants repeat the revealed blocks three times in the training index.
One bess.cv.Runner per config with the folds replaced; checkpoints land in results/190_sets/<member>_<hash>/ckpt/<set>_seed<s>.pt.final.
usage: python scripts/190_train_sets.py --member dfl_44 [--seeds 0,1] [--device cuda]
"""
from __future__ import annotations
import argparse, glob, json, os, re, site, sys, time
_us = site.getusersitepackages()                      # python -I drops the user site-packages where torch lives
if _us not in sys.path:
    sys.path.append(_us)
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
MEMBERS = ("dfl_44", "e5fourier_dfl", "e1full_mse", "tl_spo_a0.5")
# set name -> (training blocks, blocks repeated (weight 3), test blocks)
SETS = {"rev": ((3, 4, 5, 6, 7, 8, 9), (), (0, 1, 2)),
        "rev_p0": ((3, 4, 5, 6, 7, 8, 9, 0), (), (1, 2)),
        "rev_p01": ((3, 4, 5, 6, 7, 8, 9, 0, 1), (), (2,)),
        "rev_p0w3": ((3, 4, 5, 6, 7, 8, 9, 0), (0,), (1, 2)),
        "rev_p01w3": ((3, 4, 5, 6, 7, 8, 9, 0, 1), (0, 1), (2,)),
        "stl_p6": ((0, 1, 2, 6), (), (7, 8)),
        "stl_p67": ((0, 1, 2, 6, 7), (), (8,)),
        "stl_p6w3": ((0, 1, 2, 6), (6,), (7, 8)),
        "stl_p67w3": ((0, 1, 2, 6, 7), (6, 7), (8,))}


def member_cfg(name):
    hits = [p for p in glob.glob(str(ROOT / "results/100_forward" / f"{name}_*" / "config.json")) if re.search(rf"/{re.escape(name)}_[0-9a-f]{{8}}/config\.json$", p)]
    assert len(hits) == 1, (name, hits)
    return json.load(open(hits[0]))


def folds(devb):
    out = []
    for sname, (tr, rep, te) in SETS.items():
        days = [np.asarray(devb[k]) for k in tr] + [np.asarray(devb[k]) for k in rep for _ in range(2)]   # repeated blocks appear 3x in total
        train = np.concatenate(days); test = np.concatenate([np.asarray(devb[k]) for k in te])
        assert not set(train.tolist()) & set(test.tolist())
        out.append((train, test, sname))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--member", required=True, choices=MEMBERS)
    ap.add_argument("--seeds", default="0,1"); ap.add_argument("--device", default="cuda"); a = ap.parse_args()
    import torch
    from bess.cv import Runner
    from bess.data import split
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    sp = split(); devb = sp["dev_blocks"]; hold = set(np.concatenate(sp["holdout_blocks"]).tolist())
    seeds = [int(s) for s in a.seeds.split(",")]
    r = Runner("190_sets", member_cfg(a.member), seeds, a.device, mode="dev")
    r.folds = folds(devb)
    for tr, te, _ in r.folds:
        assert not (set(tr.tolist()) | set(te.tolist())) & hold, "hold-out days must not appear"
    t0 = time.time(); r.run()
    (r.dir / f"DONE_sets_{'-'.join(map(str, seeds))}").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    print(f"[190_sets/{a.member}] done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
