"""Derived numbers quoted in the 200 conclusion audit (ratios, prediction outcomes, member MAE changes); reads results/200_frame/{raw_diag,raw_chain,
raw_infer,table,shape_check}.json and writes results/200_frame/summary.json. usage: python scripts/200_summary.py
"""
from __future__ import annotations
import json
from pathlib import Path
D = Path(__file__).resolve().parents[1] / "results/200_frame"
Y = {"dev": {"lossless": 110.8, "lossy": 100.0}, "fwd": {"lossless": 260.0, "lossy": 211.0}}


def main():
    g = json.load(open(D / "raw_diag.json")); c = json.load(open(D / "raw_chain.json")); r = json.load(open(D / "raw_infer.json")); t = json.load(open(D / "table.json")); s = json.load(open(D / "shape_check.json"))
    a1, a2, a3 = g["A1"], g["A2"], g["A3"]; S = {}
    S["A1"] = {"K_a": a1["K_a"], "K_b": a1["K_b"], "kept_median": a1["kept_variance_median"], "highpass_rms_over_curve_sd": a1["highpass_rms_mw"] / a1["curve_sd_mw"],
               "kept_pct_K_a": round(100 * a1["kept_variance_median"][str(a1["K_a"])], 1), "kept_pct_K_b": round(100 * a1["kept_variance_median"][str(a1["K_b"])], 2),
               "r2_gain_highpass_free_coefficient": a1["cv_r2_gain_highpass"], "r2_gain_raw_over_lowpass_tied_coefficient": a1["cv_r2_price_shape_on_raw"] - a1["cv_r2_price_shape_on_lowpass"]}
    S["A2"] = {"rmse_ratio_to_persistence": a2["rmse_ratio_to_persistence"], "best_non_persistence": min((k for k in a2["rmse_mw"] if k not in ("persistence", "mix_persistence_weekdiff")), key=lambda k: a2["rmse_mw"][k]),
               "transition_ratio_weekly_difference": a2["rmse_mw_daytype_transitions"]["weekly_difference"] / a2["rmse_mw_daytype_transitions"]["persistence"],
               "same_daytype_ratio_weekly_difference": a2["rmse_mw_same_daytype"]["weekly_difference"] / a2["rmse_mw_same_daytype"]["persistence"],
               "posthoc_cells": ["mix_persistence_weekdiff", "rmse_mw_daytype_transitions", "rmse_mw_same_daytype"]}
    S["A3"] = {k: a3[k] for k in ("error_rms_mw", "error_mean_mw", "r2_mean7_error", "r2_mean7_error_smooth_k2", "r2_yesterday_error", "cv_r2_gain_true_error", "cv_r2_price_on_forecast", "cv_r2_price_on_realised")}
    S["B"] = {}
    for k, v in t["dev"].items():
        S["B"][k] = {"delta": round(v["delta"], 1), "Y_A": round(v["Y_A"], 1), "ratio_to_Y_A": abs(v["delta"]) / v["Y_A"], "verdict": v["verdict"], "pos": v["pos"], "without_worst_fold": round(v["delta_without_worst_fold"], 1),
                     "multimodal": bool(s[f"B:{k}"].get("multimodal"))}
    S["B_counts"] = {x: sum(v["verdict"] == x for v in t["dev"].values()) for x in ("高於對照", "值得補種子", "無差異", "低於對照")}
    S["B_max_delta"] = max(v["delta"] for v in t["dev"].values()); S["B_single_max_delta"] = max(v["delta"] for v in t["single"].values()); S["B_single_min_delta"] = min(v["delta"] for v in t["single"].values())
    mm = t["member_mae"]; S["member_mae_change_pct"] = {k: 100.0 * (v / mm[k.split("|")[0] + "|ctl"] - 1.0) for k, v in mm.items() if not k.endswith("|ctl")}
    S["C"] = {b: {"delta": c["summary"][b]["delta"], "best_perfect_load_delta": c["summary"][b]["best_perfect_load_delta"], "below_Y": c["summary"][b]["below_Y"], "GC_pass": c["summary"][b]["GC_pass"]} for b in c["summary"]}
    S["C"]["stop_rule_fired"] = c["stop_rule_fired"]
    S["D"] = {}
    for kind in ("dev", "fwd"):
        for b in ("lossless", "lossy"):
            rs = sorted([x for x in r if x["kind"] == kind and x["battery"] == b], key=lambda x: x["fold"])
            for k in rs[0]["cells"]:
                if k == "W0":
                    continue
                pf = [x["cells"][k] - x["cells"]["W0"] for x in rs]; d = sum(pf); y = Y[kind][b]
                S["D"][f"{kind}|{b}|{k}"] = {"delta": round(d, 1), "Y": y, "ratio_to_Y": abs(d) / y, "pos": sum(p > 0 for p in pf), "n": len(pf), "verdict": "低於對照" if d <= -y else "無差異" if abs(d) < y else "值得補種子"}
    S["D_G0_max_abs"] = max(abs(x["G0_ctrl_minus_stored"]) for x in r)
    S["trained_vs_inference_only_lowpass"] = {b: {"lpa_trained": round(t["dev"][f"{b}|lpa"]["delta"], 1), "lpa_inference_only": S["D"][f"dev|{b}|lp_ka{a1['K_a']}"]["delta"],
                                                  "lpb_trained": round(t["dev"][f"{b}|lpb"]["delta"], 1), "lpb_inference_only": S["D"][f"dev|{b}|lp_kb{a1['K_b']}"]["delta"]} for b in ("lossless", "lossy")}
    S["gates"] = {"GF": g["gates"]["GF"], "GI": t["gates"]["GI"], "GC": {b: c["summary"][b]["GC_pass"] for b in c["summary"]}, "G0_D_max_abs": S["D_G0_max_abs"],
                  "G2": {b: t["gates"][f"G2|{b}"] for b in ("lossless", "lossy")}, "ctl_minus_stored": {b: t["gates"][f"ctl_minus_stored|{b}"] for b in ("lossless", "lossy")}}
    S["predictions"] = {"P1": bool(a1["K_a"] <= 3 and a1["cv_r2_gain_highpass"] < 0.01), "P2": bool(S["B_counts"]["高於對照"] == 0),
                        "P3": bool(all(t["dev"][f"{b}|{v}"]["verdict"] == "無差異" for b in ("lossless", "lossy") for v in ("lpa", "lpb"))),
                        "P4": bool(all(abs(t["dev"][f"{b}|{v}"]["delta"]) <= t["dev"][f"{b}|{v}"]["Y_A"] for b in ("lossless", "lossy") for v in ("shape2", "shape5"))),
                        "P5": bool(c["stop_rule_fired"]), "P6": bool(min(a2["rmse_ratio_to_persistence"][k] for k in a2["rmse_mw"] if k.startswith(("weekly", "fourier"))) <= 0.9),
                        "P7": bool(a3["r2_mean7_error"] >= 0.1 and a3["cv_r2_gain_true_error"] < 0.01), "P8": bool(all(v["delta"] < v["Y"] for v in S["D"].values()))}
    (D / "summary.json").write_text(json.dumps(S, indent=1, ensure_ascii=False)); print(json.dumps({k: S[k] for k in ("A1", "B_counts", "predictions", "trained_vs_inference_only_lowpass", "gates")}, ensure_ascii=False)[:2500])
    print({k: round(v, 1) for k, v in S["member_mae_change_pct"].items()}); print({k: (v["delta"], v["verdict"]) for k, v in S["D"].items()})


if __name__ == "__main__":
    main()
