"""130 gate G3 (prereg results/130_INFO_ABLATION_PREREGISTRATION.md): unit tests of the information-time wrapper, run on CPU before
any GPU job is scheduled. (a) the default feature path is unchanged against the committed HEAD version of bess/features.py for all
trading days and the four shipped member configs; (b) InfoMarket(lag 0, target) reproduces Market.obs; (c) lag / fc semantics;
(d) perturbing the target day's realized price changes no input in any cell (no leakage); plus y7 / fca / dt checks.
Writes results/130_info/g3_wrapper_tests.json; exits 1 if any test fails (then nothing is scheduled).
usage: python scripts/130_wrapper_tests.py
"""
from __future__ import annotations
import dataclasses, json, subprocess, sys, types
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
from bess.data import load_market
from bess import features as F_new
from lib130 import InfoMarket
OUT = ROOT / "results/130_info/g3_wrapper_tests.json"
MEMBER_CFGS = {"dfl_44": {"hist_days": 2}, "e5fourier_dfl": {"hist_days": 2}, "tl_spo_a0.5": {"hist_days": 2},
               "e1full_mse": {"hist_days": 2, "today_channels": ["m7", "s7", "med7", "y1", "fca", "dt"]}}
CELLS = {"ctrl": (0, "target"), "nofc": (0, "none"), "lag1": (1, "decision"), "lag1_fc": (1, "target")}


def head_features():
    src = subprocess.run(["git", "show", "HEAD:bess/features.py"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    mod = types.ModuleType("features_head")
    exec(compile(src.replace("from .data import us_holiday", "from bess.data import us_holiday"), "features_head.py", "exec"), mod.__dict__)
    return mod


def main():
    m = load_market(); N = m.n_days; P, FC = m.price, m.fc
    norm = F_new.fit_norm(m, np.arange(N))
    F_old = head_features()
    res = {}
    bad = 0
    for c in MEMBER_CFGS.values():
        for i in range(N):
            o = m.obs(i, 2.5, 3)
            a = F_old.obs_to_inputs(o, c["hist_days"], norm, today_channels=c.get("today_channels"))
            b = F_new.obs_to_inputs(o, c["hist_days"], norm, today_channels=c.get("today_channels"))
            bad += sum(not np.array_equal(a[k], b[k]) for k in a)
    res["a_default_path_identical_to_HEAD"] = bad == 0
    im0 = InfoMarket(m, 0, "target")
    res["b_lag0_target_equals_market_obs"] = all(
        all(np.array_equal(np.asarray(im0.obs(i, 1.0, 2)[k]), np.asarray(m.obs(i, 1.0, 2)[k])) for k in m.obs(i, 1.0, 2))
        and im0.obs(i, 1.0, 2)["hist_offset"] == 0 for i in range(N))
    im1, im1f, imn = InfoMarket(m, 1, "decision"), InfoMarket(m, 1, "target"), InfoMarket(m, 0, "none")
    ok = True
    for i in range(1, N):
        k = i + 7
        o1, o1f, on = im1.obs(i, 0.0, 1), im1f.obs(i, 0.0, 1), imn.obs(i, 0.0, 1)
        ok &= np.array_equal(o1["past_realized_da_prices"][:, 0], P[k - 2]) and np.array_equal(o1["net_load_forecast"].ravel(), FC[k - 1])
        ok &= np.array_equal(o1f["past_realized_da_prices"][:, 0], P[k - 2]) and np.array_equal(o1f["net_load_forecast"].ravel(), FC[k])
        ok &= np.allclose(on["net_load_forecast"].ravel(), FC[k - 7:k].mean(0)) and np.array_equal(on["past_realized_da_prices"][:, 0], P[k - 1])
        ok &= (o1["month"], o1["day"], o1["weekday"]) == (int(m.month[k]), int(m.dom[k]), int(m.dow[k])) and o1["hist_offset"] == 1
    im1.obs(0, 0.0, 1)
    res["c_lag_fc_semantics"] = bool(ok)
    res["c_lag1_fallback_days"] = sorted(im1.fallback_days)
    leak = 0
    chans = ["m7", "s7", "med7", "y1", "fca", "dt", "y7"]
    for lag, fc in CELLS.values():
        for i in (1, 100, 200, N - 1):
            k = i + 7
            m2 = dataclasses.replace(m, price=m.price.copy()); m2.price[k] += 1000.0
            a = F_new.obs_to_inputs(InfoMarket(m, lag, fc).obs(i, 0.0, 1), 2, norm, today_channels=chans)
            b = F_new.obs_to_inputs(InfoMarket(m2, lag, fc).obs(i, 0.0, 1), 2, norm, today_channels=chans)
            leak += sum(not np.array_equal(a[q], b[q]) for q in a)
    res["d_no_target_price_leakage"] = leak == 0
    x = F_new.obs_to_inputs(imn.obs(50, 0.0, 1), 2, norm, today_channels=["fca"])
    res["nofc_fca_channel_zero"] = float(np.abs(x["today"][:, 1]).max()) < 1e-9
    x = F_new.obs_to_inputs(m.obs(50, 0.0, 1), 2, norm, today_channels=["y7"])
    res["y7_is_price_7_days_ago"] = bool(np.allclose(x["today"][:, 1] * norm["price_std"] + norm["price_mean"], P[50]))
    o1 = im1.obs(60, 0.0, 1)
    pp = (np.asarray(o1["past_realized_da_prices"]) - norm["price_mean"]) / norm["price_std"]
    wk = [int(m.dow[66 - j]) for j in range(1, 8)]; same = [j for j in range(7) if (wk[j] in (1, 7)) == (int(m.dow[67]) in (1, 7))]
    res["dt_labels_follow_hist_offset"] = bool(np.allclose(F_new.today_extra(o1, norm, ["dt"])[:, 0], pp[:, same].mean(1)))
    res["pass"] = all(v for k, v in res.items() if isinstance(v, bool))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
