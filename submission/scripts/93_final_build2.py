"""Second-look hold-out pick (results/91_holdout2/holdout2.json, rule 000 appendix C) -> final submission build (phase 2).

Each battery's pick is a combination name from 90h_combo / 90r3_refine (static weighted spec stored in
results/91_holdout2/entrants.json). Logical members map through results/90h_combo/table.json["members"] to the full-data retrains in
results/90_full/<name>_<hash>/ckpt/full_seed{0,1,2}.pt.final (all 366 days, 3 seeds; no selection involved); anchors
(daytype / mean7) need no model. Writes results/final_combo2.json + results/final_build2.json and calls
scripts/build_submission.py; then run scripts/verify_submission.py --zip submission_ready.zip and scripts/94_e2e_check2.py.
usage: python scripts/93_final_build2.py [--dry]
"""
from __future__ import annotations
import argparse, glob, json, subprocess, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
SEEDS = (0, 1, 2)
B = ("lossless", "lossy")


def full_members(name90):
    hits = glob.glob(str(ROOT / "results/90_full" / f"{name90}_*" / "ckpt"))
    assert len(hits) == 1, (name90, hits)
    paths = [f"{hits[0]}/full_seed{s}.pt.final" for s in SEEDS]
    assert all(Path(p).exists() for p in paths), paths
    return [str(Path(p).relative_to(ROOT)) for p in paths]


def member_aliases(spec, acc=None):
    acc = set() if acc is None else acc
    if isinstance(spec, dict):
        if spec.get("type") == "member":
            acc.add(spec["name"])
        for v in spec.values():
            member_aliases(v, acc)
    elif isinstance(spec, list):
        for v in spec:
            member_aliases(v, acc)
    return acc


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
    H = json.load(open(ROOT / "results/91_holdout2/holdout2.json"))["batteries"]
    E = json.load(open(ROOT / "results/91_holdout2/entrants.json"))["entrants"]
    mem = json.load(open(ROOT / "results/90h_combo/table.json"))["members"]      # full member table (BASE tf03/tlspo + R1 bests)
    combo, record = {}, {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "source": "results/91_holdout2/holdout2.json (second look, rule 000-C)"}
    for b in B:
        pick = H[b]["pick"]
        ent = next(e for e in E[b] if e["name"] == pick)
        assert ent["kind"] == "combo" and not ent["fitted"], (b, pick, ent.get("kind"), ent.get("fitted"))
        spec = json.loads(json.dumps(ent["spec"]))
        members = {}
        for alias in sorted(member_aliases(spec)):
            name90 = mem[alias][b].split("/", 1)[1]            # e.g. 90c_hpsearch/dfl_44 -> dfl_44 ; 21_s2b/tl_spo_a0.5 -> tl_spo_a0.5
            members[alias] = full_members(name90)
        combo[b] = {"spec": spec, "members": members, "dev_name": pick}
        row = next(r for r in H[b]["rows"] if r["entrant"] == pick)
        record[b] = {"pick": pick, "rule": H[b]["rule"], "D": H[b]["D"], "members": members,
                     "member_sources": {al: mem[al][b] for al in members},
                     "holdout_total": row["total"], "vs_tf03": row["vs_tf03"], "vs_mean7": row["vs_mean7"],
                     "dev_total_ens": row["dev_total"]}
    cj = ROOT / "results/final_combo2.json"; cj.write_text(json.dumps(combo, indent=1))
    cmd = ["/opt/tljh/user/bin/python3", str(ROOT / "scripts/build_submission.py"), "--out", "submission", "--zip", "submission_ready.zip", "--combo-json", str(cj)]
    record["command"] = cmd
    (ROOT / "results/final_build2.json").write_text(json.dumps(record, indent=1))
    print(json.dumps({b: {k: record[b][k] for k in ("pick", "rule", "member_sources", "holdout_total")} for b in B}, indent=1, ensure_ascii=False))
    if not a.dry:
        subprocess.run(cmd, check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
