"""Numbers for the 080 conclusion audit, computed from results/84_quant_combo/combo.json (nothing hand-typed).
Per battery: gains of the selected variants and of each group's best/worst vs the best single member (ctrl:tlspo),
vs tf_03 and vs mean7 (per-fold, sums, folds>0, paired t, postflight shape), the preregistered predictions P1-P8,
diagnostics (margin throughput, trailing counts, regime counts) and the hold-out candidates.
Output: results/84_quant_combo/audit_stats.json
"""
from __future__ import annotations
import json, os, re, subprocess, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/84_quant_combo"
B = ("lossless", "lossy")
c = json.load(open(OUT / "combo.json"))
res, tot, tab, sel = c["per_fold"], c["totals"], c["table"], c["selection"]
NF = 10


def pf(name, b):
    return np.array([res[f"{name}|{b}|dev_fold_{i}"]["total"] for i in range(NF)])


def shape(vals):
    tmp = Path(os.environ.get("TMPDIR", "/tmp")) / f"shape84_{os.getpid()}.json"
    tmp.write_text(json.dumps({"vals": [round(float(v), 1) for v in vals]}))
    out = subprocess.run(["postflight", "shape", "--json", str(tmp), "--key", "vals"], capture_output=True, text=True).stdout
    tmp.unlink(missing_ok=True)
    m = re.search(r"最大間隔 ÷ 主群 sd = ([\d.]+)｜臨界值.*?次）= ([\d.]+)", out)
    m2 = re.search(r"主群 sd = ([\d.]+)", out); m3 = re.search(r"多峰判定：(\S)", out)
    return {"ratio": float(m.group(1)) if m else None, "crit": float(m.group(2)) if m else None,
            "main_sd": float(m2.group(1)) if m2 else None, "verdict": m3.group(1) if m3 else None}


def cmp(name, ref, b, with_shape=False):
    g = pf(name, b) - pf(ref, b)
    sd = float(g.std(ddof=1))
    d = {"vs": ref, "per_fold": [round(float(x)) for x in g], "sum": round(float(g.sum())),
         "pct": round(100 * float(g.sum()) / float(pf(ref, b).sum()), 3), "folds_positive": int((g > 0).sum()),
         "sd": round(sd, 1), "max_gap": round(float(np.diff(np.sort(g)).max()), 1),
         "paired_t": round(float(g.mean() / (sd / np.sqrt(NF))), 2) if sd > 0 else None}
    if with_shape:
        d["shape"] = shape(g)
    return d


def thr(name, b):
    return round(float(np.mean([res[f"{name}|{b}|dev_fold_{i}"]["throughput_mwh_per_day"] for i in range(NF)])), 2)


def counts(name, b):
    out = {}
    for i in range(NF):
        for k, v in res[f"{name}|{b}|dev_fold_{i}"].get("counts", {}).items():
            out[k] = out.get(k, 0.0) + v
    return {k: round(v / 2, 1) for k, v in out.items()}      # the batched MAE pass doubles every count


names = sorted({k.rsplit("|", 2)[0] for k in res})
stats = {"source": "results/84_quant_combo/combo.json", "gates": c["gates"], "n_variants": len(names),
         "n_days_dev": int(sum(res[f"ctrl:mean7|lossless|dev_fold_{i}"]["n_days"] for i in range(NF))),
         "seed_scale_reference": {"S1_wide_010": 508, "21_s2b_2x_median": {"lossless": 68, "lossy": 112},
                                  "note": "combos are deterministic wrappers of fixed ensembles; the member experiments' seed scales are the yardstick"},
         "totals": {}, "per_battery": {}}
for b in B:
    tb = {k[:-len(b) - 1]: round(v) for k, v in tot.items() if k.endswith("|" + b)}
    stats["totals"][b] = tb
    best_single = sel["per_battery"][b]["best_single"]
    groups = {}
    for g in ("q1a", "q1b", "q1c", "q2", "q3", "q4", "q5", "q6", "q7"):
        ns = sorted([n for n in tb if n.startswith(g + ":")], key=lambda n: -tb[n])
        if ns:
            groups[g] = {"best": ns[0], "best_total": tb[ns[0]], "best_vs_tlspo": tb[ns[0]] - tb["ctrl:tlspo"],
                         "worst": ns[-1], "worst_total": tb[ns[-1]], "worst_vs_tlspo": tb[ns[-1]] - tb["ctrl:tlspo"], "n": len(ns)}
    P = {}
    P["P1_eq4_vs_best_single_tlspo"] = cmp("q1a:eq4", "ctrl:tlspo", b)
    P["P1_stack_vs_eq4"] = cmp("q1c:stack", "q1a:eq4", b)
    P["P2_dec_s1s2_vs_eq2"] = cmp("q2:dec_s1s2", "q1a:eq2", b)
    P["P2_dec_s1s2s3_vs_dec_s1s2"] = cmp("q2:dec_s1s2s3", "q2:dec_s1s2", b)
    P["P2_dec_s1s2s4_vs_dec_s1s2"] = cmp("q2:dec_s1s2s4", "q2:dec_s1s2", b)
    P["P2_dec_s1s2s5_vs_dec_s1s2"] = cmp("q2:dec_s1s2s5", "q2:dec_s1s2", b)
    P["P3_margin_vs_m0"] = {base: {f"m{m}": tb[f"q3:{base}_m{m}"] - tb[f"q3:{base}_m0"] for m in (1, 2, 5, 10)} for base in ("tf03", "tlspo")}
    P["P4_kmargin_vs_m0"] = {base: {f"k{k}": tb[f"q3:{base}_k{k}"] - tb[f"q3:{base}_m0"] for k in (0.25, 0.5, 1.0)} for base in ("tf03", "tlspo")}
    P["P5_trail_softmax_vs_blend05"] = cmp("q4:trail_softmax", "ctrl:blend05_m7_tf03", b)
    P["P5_trail_argmax_vs_blend05"] = cmp("q4:trail_argmax", "ctrl:blend05_m7_tf03", b)
    P["P6_vol_tf03_vs_tf03"] = cmp("q5:vol_tf03", "ctrl:tf03", b)
    P["P6_vol_tf03_vs_blend05"] = cmp("q5:vol_tf03", "ctrl:blend05_m7_tf03", b)
    P["P7_ewma_vs_mean7"] = {f"h{h}": tb[f"q6:ewma_h{h}"] - tb["ctrl:mean7"] for h in (1, 2, 3, 5)}
    P["P7_daytype_vs_mean7"] = tb["q6:daytype"] - tb["ctrl:mean7"]
    P["P7_blend_ewma_vs_blend05"] = {f"h{h}": tb[f"q6:blend_ewma_h{h}_tf03"] - tb["ctrl:blend05_m7_tf03"] for h in (1, 2, 3, 5)}
    P["P7_blend_daytype_vs_blend05"] = cmp("q6:blend_daytype_tf03", "ctrl:blend05_m7_tf03", b)
    P["P8_q7_vs_best_single_tlspo"] = cmp(f"q7:final_{b}", "ctrl:tlspo", b, with_shape=True)
    P["P8_q7_vs_tf03"] = cmp(f"q7:final_{b}", "ctrl:tf03", b)
    P["P8_q7_vs_mean7"] = cmp(f"q7:final_{b}", "ctrl:mean7", b)
    diag = {"throughput_mwh_per_day": {n: thr(n, b) for n in ("ctrl:tlspo", "q3:tlspo_m1", "q3:tlspo_m2", "q3:tlspo_m5", "q3:tlspo_m10", "q3:tlspo_k0.25", "q3:tlspo_k1.0")},
            "trail_argmax_counts": counts("q4:trail_argmax", b), "trail_softmax_weight_mass": counts("q4:trail_softmax", b),
            "vol_regime_days": counts("q5:vol_tf03", b),
            "stack_lambda_all_dev": sel["stack_all_dev"][b]["lambda"], "stack_mean_weights_all_dev": [round(float(x), 3) for x in np.mean(sel["stack_all_dev"][b]["W"], 0)],
            "mae_tlspo": round(float(np.mean([res[f"ctrl:tlspo|{b}|dev_fold_{i}"]["mae"] for i in range(NF)])), 2),
            "mae_tf03": round(float(np.mean([res[f"ctrl:tf03|{b}|dev_fold_{i}"]["mae"] for i in range(NF)])), 2),
            "max_day_s": round(max(res[k]["max_day_s"] for k in res if k.split("|")[1] == b), 3)}
    stats["per_battery"][b] = {"best_single": best_single, "best_single_total": tb[best_single], "best_single_vs_tlspo": cmp(best_single, "ctrl:tlspo", b, with_shape=True),
                               "best_single_vs_tf03": cmp(best_single, "ctrl:tf03", b), "best_single_vs_mean7": cmp(best_single, "ctrl:mean7", b),
                               "eq4_vs_tlspo": cmp("q1a:eq4", "ctrl:tlspo", b), "tlspo_vs_tf03": cmp("ctrl:tlspo", "ctrl:tf03", b),
                               "F_star": sel["per_battery"][b]["F_star"], "M_star": sel["per_battery"][b]["M_star"],
                               "margin_gains_mean_over_bases": {k: round(v) for k, v in sel["per_battery"][b]["margin_gains_mean_over_bases"].items()},
                               "groups": groups, "predictions": P, "diagnostics": diag,
                               "holdout_candidates": {r: {"dev_name": e["dev_name"], "dev_total": round(e["dev_total"])} for r, e in sel["holdout_candidates"][b].items()}}
(OUT / "audit_stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False))
for b in B:
    s = stats["per_battery"][b]
    print(f"[{b}] best single {s['best_single']} {s['best_single_total']} vs tlspo {s['best_single_vs_tlspo']['sum']:+} (folds>0 {s['best_single_vs_tlspo']['folds_positive']}/10, t={s['best_single_vs_tlspo']['paired_t']}, shape {s['best_single_vs_tlspo']['shape']['verdict']} {s['best_single_vs_tlspo']['shape']['ratio']} vs {s['best_single_vs_tlspo']['shape']['crit']}) "
          f"vs tf03 {s['best_single_vs_tf03']['sum']:+} vs mean7 {s['best_single_vs_mean7']['sum']:+}; eq4 vs tlspo {s['eq4_vs_tlspo']['sum']:+}")
    print("   per-fold vs tlspo:", s["best_single_vs_tlspo"]["per_fold"])
    for g, v in s["groups"].items():
        print(f"   {g}: best {v['best']} {v['best_vs_tlspo']:+}  worst {v['worst']} {v['worst_vs_tlspo']:+}")
    print("   P:", json.dumps({k: (v["sum"] if isinstance(v, dict) and "sum" in v else v) for k, v in s["predictions"].items()}, ensure_ascii=False))
    print("   diag:", json.dumps(s["diagnostics"], ensure_ascii=False))
print("->", OUT / "audit_stats.json")
