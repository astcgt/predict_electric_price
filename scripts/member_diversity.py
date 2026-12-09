"""Member diversity on the 282 dev days (docs/FINAL_MODELS.zh.md section 6.0).

Out-of-fold day-0 forecasts of each shipped member (mean of the seed-0 and seed-1 dev models, as in the dev ensemble scores)
and the day-type anchor. Reports MAE, daily-level bias and spread, within-day shape error, top/bottom-hour hit rates and the
pairwise correlation of hourly errors, plus a level test on e5fourier_dfl: dev rollout revenue with its forecast as is, shifted
up by its mean level bias, and re-levelled each day to the true daily mean (hindsight, diagnostic only). CPU, a few minutes.
Writes docs/img/member_diversity.json.
usage: python scripts/member_diversity.py
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import bess.combo as C  # noqa: E402
sys.path.insert(0, str(ROOT / "scripts"))
from lib150 import rollout  # noqa: E402
from bess.data import cv_folds, load_market  # noqa: E402

DIRS = {"dfl_44": "results/90c_hpsearch/dfl_44_ae0973a6", "e5fourier_dfl": "results/90e_embed/e5fourier_dfl_12b17f22",
        "e1full_mse": "results/90e_embed/e1full_mse_adb57842", "tl_spo_a0.5": "results/21_s2b/tl_spo_a0.5_c7c842a6"}


def main():
    mk, folds = load_market(), cv_folds()
    days = np.concatenate([te for _, te in folds])
    Y = np.stack([mk.price[int(d) + 7] for d in days])
    P = {k: np.concatenate([np.mean([np.load(ROOT / v / f"dev_fold_{i}_seed{s}_pred.npy") for s in (0, 1)], 0)
                            for i in range(len(folds))]) for k, v in DIRS.items()}
    P["daytype"] = C.daytype_fn([mk.obs(int(d), 5.0, 0) for d in days])[:, 0, :, 0]
    names = list(P)
    Yd = Y - Y.mean(1, keepdims=True)
    out = {"n_days": int(len(days)), "members": {}, "error_corr": {}}
    for k in names:
        lv = P[k].mean(1) - Y.mean(1)
        out["members"][k] = {"mae": float(np.abs(P[k] - Y).mean()), "level_bias": float(lv.mean()), "level_sd": float(lv.std()),
                             "shape_mae": float(np.abs(P[k] - P[k].mean(1, keepdims=True) - Yd).mean()),
                             "top_hit": float((P[k].argmax(1) == Y.argmax(1)).mean()),
                             "bottom_hit": float((P[k].argmin(1) == Y.argmin(1)).mean())}
    E = {k: (P[k] - Y).ravel() for k in names}
    for a in names:
        out["error_corr"][a] = {b: float(np.corrcoef(E[a], E[b])[0, 1]) for b in names}
    e5 = {int(d): P["e5fourier_dfl"][j] for j, d in enumerate(days)}
    bias = out["members"]["e5fourier_dfl"]["level_bias"]

    def day_of(o):
        return int([x for x in np.where((mk.month == o["month"]) & (mk.dom == o["day"]))[0] if x >= 7][0]) - 7
    variants = {"as_is": lambda o: e5[day_of(o)], "shift_by_mean_bias": lambda o: e5[day_of(o)] - bias,
                "true_daily_level_hindsight": lambda o: e5[day_of(o)] - e5[day_of(o)].mean() + mk.price[day_of(o) + 7].mean()}
    out["e5_level_test"] = {f"{n}|{b}": float(sum(rollout(mk, te, b, f)[0] for _, te in folds))
                            for n, f in variants.items() for b in ("lossless", "lossy")}
    (ROOT / "docs/img").mkdir(parents=True, exist_ok=True)
    (ROOT / "docs/img/member_diversity.json").write_text(json.dumps(out, indent=1))
    for k, v in out["members"].items():
        print(k, {a: round(b, 3) for a, b in v.items()})
    for k, v in out["e5_level_test"].items():
        print(k, round(v, 2))


if __name__ == "__main__":
    main()
