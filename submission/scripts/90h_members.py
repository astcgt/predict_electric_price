"""090-H: write results/90h_combo/members.json = the round-1 best of each family (C hp-search, D1 MoE, E inputs/embedding,
G1/G2 losses) per battery, by raw seed-mean dev total (prereg 090: 'C 最佳, D1 最佳, E 最佳, G1/G2 最佳'). Member identity is
thus chosen on the full dev set; only the combination weights are scored nested (recorded as a caveat in the audit).
F3 (CMA-ES adjustment) is not promoted to a member: it was below the incumbent on the nested evaluation (deviation recorded)."""
import glob, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
FAM = {"cbest": "90c_hpsearch", "d1best": "90d_moe", "ebest": "90e_embed", "gbest": "90g_lit"}
out, log = {}, {}
for alias, exp in FAM.items():
    rows = []
    for f in glob.glob(str(ROOT / "results" / exp / "*" / "summary.json")):
        s = json.load(open(f)); t = s["totals"]
        if t["lossless"]["seed_mean"] is None or len([k for k in s["folds"] if k.endswith("/1")]) < 10:
            continue
        rows.append((s["name"], t["lossless"]["seed_mean"], t["lossy"]["seed_mean"]))
    best = {"lossless": max(rows, key=lambda r: r[1]), "lossy": max(rows, key=lambda r: r[2])}
    out[alias] = {b: f"{exp}/{best[b][0]}" for b in best}
    log[alias] = {"n_complete": len(rows), **{b: {"name": best[b][0], "seed_mean": round(best[b][1 if b == 'lossless' else 2])} for b in best}}
p = ROOT / "results/90h_combo/members.json"; p.write_text(json.dumps(out, indent=1))
(ROOT / "results/90h_combo/members_selection.json").write_text(json.dumps(log, indent=1))
print(json.dumps(log, indent=1))
