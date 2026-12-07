"""End-to-end equivalence check of the packaged submission path (bess.deploy + manifest "combo") against the 91_holdout2 numbers
(phase 2, second-look hold-out). For each hold-out block i: package the hold-out-trained members
(results/80_holdout/<run>/ckpt/holdout_i_seed{0,1,2}.pt.final for tf03/tlspo; results/91_holdout2/h2m_<alias>_<battery>_<hash>/ckpt/... for
the phase-2 members) with the picked combination specs via scripts/build_submission.py into a scratch zip, replay block i through the
official entrypoints in a clean-room subprocess (the zip's own bess package), and compare the block total with
results/91_holdout2/combo_<name>_<battery>/holdout_i_ens.json. Writes results/94_e2e_check2.json; exit 2 on any mismatch > $0.01.
usage: python scripts/94_e2e_check2.py
"""
from __future__ import annotations
import glob, json, os, subprocess, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
RUN80 = {"tf03": "s1_tf_03", "tlspo_lossless": "s2b_tl_spo_a0", "tlspo_lossy": "s2b_tl_spo_a0.5"}
REPLAY = r'''
import sys, json, importlib
from pathlib import Path
root, sub, blk = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3])
sys.path.insert(0, root)
from bess.data import load_market, split
from bess.evaluator import run_rollout
for mod in list(sys.modules):
    if mod == "bess" or mod.startswith("bess."):
        del sys.modules[mod]
sys.path.insert(0, str(sub))
sl = importlib.import_module("schedule_lossless").schedule_lossless
sy = importlib.import_module("schedule_lossy").schedule_lossy
import bess.deploy as dep
assert Path(dep.__file__).is_relative_to(sub), dep.__file__
m = load_market(); sp = split(); days = sp["holdout_blocks"][blk]
out = {}
for battery, fn in (("lossless", sl), ("lossy", sy)):
    rr = run_rollout(lambda **o: fn(o["month"], o["day"], o["weekday"], o["initial_energy"], o["days_remaining"], o["net_load_forecast"],
                                    o["past_net_load_forecasts"], o["past_realized_net_load"], o["past_realized_da_prices"]), m, days, battery)
    out[battery] = {"total": rr["total_revenue"], "max_day_s": rr["max_day_s"]}
print(json.dumps(out))
'''


def run_dir(root, prefix):
    c = [p for p in glob.glob(str(root / f"{prefix}_*")) if Path(p).is_dir() and len(Path(p).name) == len(prefix) + 9 and (Path(p) / "ckpt").is_dir()]
    assert len(c) == 1, (prefix, c)
    return Path(c[0])


def aliases(spec, acc=None):
    acc = set() if acc is None else acc
    if isinstance(spec, dict):
        if spec.get("type") == "member":
            acc.add(spec["name"])
        for v in spec.values():
            aliases(v, acc)
    elif isinstance(spec, list):
        for v in spec:
            aliases(v, acc)
    return acc


def main():
    H = json.load(open(ROOT / "results/91_holdout2/holdout2.json"))["batteries"]
    E = json.load(open(ROOT / "results/91_holdout2/entrants.json"))["entrants"]
    scratch = Path(os.environ.get("TMPDIR", tempfile.gettempdir())) / "94_e2e"; scratch.mkdir(parents=True, exist_ok=True)
    res = {"blocks": {}, "ok": True, "picks": {b: H[b]["pick"] for b in H}}
    for i in range(3):
        combo, expect = {}, {}
        for b in ("lossless", "lossy"):
            pick = H[b]["pick"]; cname = pick.split("/", 1)[1]
            ent = next(e for e in E[b] if e["name"] == pick); assert ent["kind"] == "combo" and not ent["fitted"], (b, pick)
            spec = json.loads(json.dumps(ent["spec"]))
            members = {}
            for al in sorted(aliases(spec)):
                if al in ("tf03", "tlspo"):
                    d = run_dir(ROOT / "results/80_holdout", RUN80[al if al == "tf03" else f"tlspo_{b}"])
                else:
                    d = run_dir(ROOT / "results/91_holdout2", f"h2m_{al}_{b}")
                members[al] = [str(d / "ckpt" / f"holdout_{i}_seed{s}.pt.final") for s in range(3)]
                for p in members[al]:
                    assert Path(p).exists(), p
            combo[b] = {"spec": spec, "members": members, "dev_name": pick}
            expect[b] = json.load(open(ROOT / "results/91_holdout2" / f"combo_{cname.replace(':', '_').replace('+', '-')}_{b}" / f"holdout_{i}_ens.json"))[b]
        cj = scratch / f"combo_{i}.json"; cj.write_text(json.dumps(combo, indent=1))
        out = scratch / f"sub_{i}"; zp = scratch / f"sub_{i}.zip"
        subprocess.run([PY, str(ROOT / "scripts/build_submission.py"), "--out", str(out), "--zip", str(zp), "--combo-json", str(cj)], check=True, cwd=ROOT, capture_output=True)
        ext = scratch / f"ext_{i}"; subprocess.run(["rm", "-rf", str(ext)]); ext.mkdir()
        subprocess.run(["unzip", "-q", str(zp), "-d", str(ext)], check=True)
        rep = subprocess.run([PY, "-c", REPLAY, str(ROOT), str(ext), str(i)], capture_output=True, text=True, cwd=scratch)
        if rep.returncode != 0:
            print(rep.stdout, rep.stderr); sys.exit(rep.returncode)
        got = json.loads(rep.stdout.strip().splitlines()[-1])
        blk = {}
        for b in ("lossless", "lossy"):
            diff = got[b]["total"] - expect[b]
            blk[b] = {"packaged": round(got[b]["total"], 2), "holdout2": round(expect[b], 2), "diff": round(diff, 4), "max_day_s": round(got[b]["max_day_s"], 3), "match": abs(diff) <= 0.01}
            res["ok"] &= blk[b]["match"]
            print(f"block {i} {b}: packaged {got[b]['total']:,.2f} vs 91_holdout2 {expect[b]:,.2f} diff {diff:+.4f} max_day {got[b]['max_day_s']:.3f}s {'OK' if blk[b]['match'] else 'MISMATCH'}")
        res["blocks"][str(i)] = blk
    (ROOT / "results/94_e2e_check2.json").write_text(json.dumps(res, indent=1))
    print("E2E", "OK" if res["ok"] else "MISMATCH")
    sys.exit(0 if res["ok"] else 2)


if __name__ == "__main__":
    main()
