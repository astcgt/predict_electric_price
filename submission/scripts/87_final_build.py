"""Turn the hold-out pick (results/holdout_summary.json, rule 000 appendix C) into the final submission build.

For each battery the pick is one hold-out row name, e.g. "combo_best_single_lossless/ens", "s2b_tl_spo_a0/ens",
"s1_tf_03_bias025_online/ens", "s1_tf_03_blend05/ens" or "s1_tf_03/ens". Members come from the full-data retrains in
results/90_full/<name>_<hash>/ckpt/full_seed{0,1,2}.pt.final (train on all 366 days; no selection involved).
Writes results/final_build.json (what was built and why) and calls scripts/build_submission.py; then run
scripts/verify_submission.py --zip submission_ready.zip.
usage: python scripts/87_final_build.py [--dry]
"""
from __future__ import annotations
import argparse, glob, json, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
FULL = {"s1_tf_03": "tf_03", "s2b_tl_spo_a0": "tl_spo_a0", "s2b_tl_spo_a0.5": "tl_spo_a0.5"}     # hold-out name -> 90_full name
LOGICAL = {"tf03": "tf_03", "tlspo_lossless": "tl_spo_a0", "tlspo_lossy": "tl_spo_a0.5"}       # combo logical member -> 90_full name
SEEDS = (0, 1, 2)


def full_members(name90):
    hits = glob.glob(str(ROOT / "results/90_full" / f"{name90}_*" / "ckpt"))
    assert len(hits) == 1, (name90, hits)
    paths = [f"{hits[0]}/full_seed{s}.pt.final" for s in SEEDS]
    assert all(Path(p).exists() for p in paths), paths
    return [str(Path(p).relative_to(ROOT)) for p in paths]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
    hs = json.load(open(ROOT / "results/holdout_summary.json"))
    sel = json.load(open(ROOT / "results/84_quant_combo/selection.json"))
    cmd = ["/opt/tljh/user/bin/python3", str(ROOT / "scripts/build_submission.py"), "--out", "submission", "--zip", "submission_ready.zip"]
    combo, record, wrappers = {}, {}, {}
    for b in ("lossless", "lossy"):
        pick = hs[b]["pick"]["final"]
        base = pick.split("/")[0]
        record[b] = {"pick": pick, "reason": hs[b]["pick"]["reason"], "D": hs[b]["pick"]["D"]}
        if base.startswith("combo_"):
            role = base[len("combo_"):-len(b) - 1]
            ent = sel["holdout_candidates"][b][role]
            spec = json.loads(json.dumps(ent["spec"]))
            def rec(x):
                if isinstance(x, dict):
                    if x.get("type") == "stack" and x.get("W") == "PER_BATTERY":
                        x["W"] = sel["stack_all_dev"][b]["W"]
                    for v in x.values():
                        rec(v)
                elif isinstance(x, list):
                    for v in x:
                        rec(v)
            rec(spec)
            needed = set()
            def walk(x):
                if isinstance(x, dict):
                    if x.get("type") == "member":
                        needed.add(x["name"] if x["name"] != "tlspo" else f"tlspo_{b}")
                    for v in x.values():
                        walk(v)
                elif isinstance(x, list):
                    for v in x:
                        walk(v)
            walk(spec)
            members = {("tlspo" if k.startswith("tlspo") else k): full_members(LOGICAL[k]) for k in needed}
            combo[b] = {"spec": spec, "members": members, "dev_name": ent["dev_name"]}
            record[b]["members"] = members
        else:
            core = base
            for suf, key, val in (("_bias025_online", "bias", 0.25), ("_blend05", "blend", 0.5)):
                if base.endswith(suf):
                    core = base[:-len(suf)]; wrappers[b] = (key, val)
            if core not in FULL:
                sys.exit(f"{b}: pick {pick} has no full-data retrain yet (add it to results/90_full and FULL)")
            cmd += [f"--members-{b}", *full_members(FULL[core])]
            record[b]["members"] = full_members(FULL[core])
    if wrappers:
        # wrappers are manifest-wide in build_submission; only allowed when both batteries agree (else build a combo spec instead)
        vals = set(wrappers.values())
        if len(vals) != 1 or len(wrappers) != 2 and any(b not in combo for b in ("lossless", "lossy") if b not in wrappers):
            sys.exit(f"wrapper picks differ between batteries ({wrappers}); express the wrapped pick as a combo spec instead")
        key, val = vals.pop()
        cmd += ["--bias-shrink", str(val)] if key == "bias" else ["--mean7-blend", str(val)]
    if combo:
        cj = ROOT / "results/final_combo.json"; cj.write_text(json.dumps(combo, indent=1)); cmd += ["--combo-json", str(cj)]
    record["command"] = cmd
    (ROOT / "results/final_build.json").write_text(json.dumps(record, indent=1))
    print(json.dumps(record, indent=1))
    if not a.dry:
        subprocess.run(cmd, check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
