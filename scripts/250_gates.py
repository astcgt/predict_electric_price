"""250 (prereg results/250_LOSSLESS_FINETUNE_SHOT_PREREGISTRATION.md): replays behind the packaging gates of the in-run fine-tuning package.
Each mode runs in its own process on one battery (lossless), from a full battery, over the 366 trading days of the course data:
  replay   the package directory itself (its own bess.deploy state machine): schedules, per-day time of the whole schedule() call, update time,
           number of updates / guard skips / time-guard skips / failed updates / fallbacks to the raw forecast, weight drift every 28 days
  harness  the research-side rollout of the same wrapper class on the shipped members (package replay must match it, <= 0.01 USD a day)
  reset    package: days 0..N-1, then days 0..N-1 again in the same process (a new run: state must reset) -> second pass == first pass, bit for bit
  summary  collects the records into results/250_shot/gates.json
usage: python scripts/250_gates.py replay --pkg candidates/ft4lossless --tag a [--transform x0.7] [--days 366]
"""
from __future__ import annotations
import argparse, dataclasses, json, os, re, site, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "results/250_shot"; B = "lossless"; BUDGET_S = 2400.0          # 40 minutes per Gradescope run
_us = site.getusersitepackages()
if _us not in sys.path:
    sys.path.append(_us)


def market_of(load_market, transform):
    mk = load_market(ROOT / "data")
    return dataclasses.replace(mk, price=0.7 * mk.price) if transform == "x0.7" else mk


def drift_of(w):
    """Relative L2 distance of the tuned weights from the shipped ones, per member (alias order, member order)."""
    import torch
    out = []
    for a, mem in w.members.items():
        for (m, _, _), sd in zip(mem, w.pristine[a]):
            num = sum(float(((p.detach() - sd[k]) ** 2).sum()) for k, p in m.named_parameters()); den = sum(float((sd[k] ** 2).sum()) for k, _ in m.named_parameters())
            out.append((num / den) ** 0.5)
    return out


def mode_replay(a):
    pkg = (ROOT / a.pkg).resolve(); sys.path.insert(0, str(pkg))
    import torch
    import bess.deploy as dep
    from bess.data import load_market
    from bess.evaluator import run_rollout
    assert Path(dep.__file__).resolve().parent.parent == pkg, dep.__file__
    mk = market_of(load_market, a.transform); days = np.arange(min(a.days, mk.n_days)); dep._ONLINE.clear(); dep._ONLINE_FALLBACKS.clear()
    drift = {}; n = {"k": 0}

    def sched(**o):
        r = dep.schedule(B, **o); n["k"] += 1
        w = dep._ONLINE.get(B, {}).get("w")
        if w is not None and hasattr(w, "pristine") and (n["k"] % 28 == 0 or n["k"] == len(days)):
            drift[n["k"]] = drift_of(w)
        return r
    t0 = time.time(); r = run_rollout(sched, mk, days, B); wall = time.time() - t0; w = dep._ONLINE.get(B, {}).get("w")
    rec = {"mode": "replay", "pkg": a.pkg, "tag": a.tag, "transform": a.transform, "days": int(len(days)), "total": float(r["total_revenue"]), "runtime_s": float(r["runtime_s"]), "wall_s": wall,
           "max_day_s": float(r["max_day_s"]), "share_of_budget": float(r["runtime_s"] / BUDGET_S), "fallbacks": dict(dep._ONLINE_FALLBACKS), "torch_threads": torch.get_num_threads(),
           "wrapper": None if w is None or not hasattr(w, "n_updates") else {"n_updates": w.n_updates, "n_skipped": w.n_skipped, "n_time_skips": w.n_time_skips, "n_failed": w.n_failed, "dead": w.dead, "update_s": w.update_s, "buffer_len": len(w.buffer)},
           "drift": {str(k): v for k, v in drift.items()}, "strict": bool(os.environ.get("BESS_ONLINE_STRICT")), "online": dep._manifest()[0].get(f"online_{B}")}
    OUT.mkdir(parents=True, exist_ok=True); np.savez_compressed(OUT / f"replay_{a.tag}.npz", acts=r["actions"], daily=r["daily_revenue"])
    (OUT / f"replay_{a.tag}.json").write_text(json.dumps(rec, indent=1)); print(json.dumps({k: v for k, v in rec.items() if k != "drift"}), flush=True)


def mode_harness(a):
    sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
    import torch
    torch.set_num_threads(1)
    from bess.data import load_market
    from bess.evaluator import run_rollout
    from bess.models import build_model
    from bess.online import HourBiasPlus, SpoFineTuneBlend
    from lib150 import blend_fns, day0, schedule
    pkg = ROOT / a.pkg; man = json.load(open(pkg / "saved_models/manifest.json")); spec = man[f"online_{B}"]; ent = man["combo"][B]; members = {}
    for alias, paths in ent["members"].items():
        mem = []
        for p in paths:
            st = torch.load(pkg / p, map_location="cpu", weights_only=False); m = build_model(st["cfg"]); m.load_state_dict(st["state"]); m.eval(); mem.append((m, st["norm"], st["cfg"]))
        members[alias] = mem
    make_blend = lambda mem: (lambda o, fn=blend_fns(ent["spec"], mem, B, cached=False)[0]: day0(fn, o))
    inner = HourBiasPlus(spec["inner"]["shrink"], spec["inner"]["m"], clip=spec["inner"].get("clip"))
    w = SpoFineTuneBlend(members, make_blend, B, inner=inner, lr=spec["lr"], steps=spec["steps"], guard=spec["guard"], buffer=spec["buffer"], freeze_after=spec.get("freeze_after"), seed=spec.get("seed", 0),
                         minibatch=spec.get("minibatch"), every=spec.get("every", 1), tune=spec.get("tune"))
    static = make_blend(members); mk = market_of(load_market, a.transform); days = np.arange(min(a.days, mk.n_days))
    r = run_rollout(lambda **o: schedule(w(o, static(o)), float(o["initial_energy"]), B), mk, days, B)
    rec = {"mode": "harness", "pkg": a.pkg, "tag": a.tag, "transform": a.transform, "days": int(len(days)), "total": float(r["total_revenue"]), "n_updates": w.n_updates, "n_failed": w.n_failed}
    np.savez_compressed(OUT / f"harness_{a.tag}.npz", acts=r["actions"], daily=r["daily_revenue"]); (OUT / f"harness_{a.tag}.json").write_text(json.dumps(rec, indent=1)); print(json.dumps(rec), flush=True)


def mode_reset(a):
    pkg = (ROOT / a.pkg).resolve(); sys.path.insert(0, str(pkg))
    import bess.deploy as dep
    from bess.data import load_market
    from bess.evaluator import run_rollout
    mk = market_of(load_market, a.transform); days = np.arange(a.days); dep._ONLINE.clear(); dep._ONLINE_FALLBACKS.clear()
    sched = lambda **o: dep.schedule(B, **o)
    r1 = run_rollout(sched, mk, days, B); r2 = run_rollout(sched, mk, days, B)
    o = mk.obs(int(days[-1]), 2.5, 0); x1 = dep.schedule(B, **o); x2 = dep.schedule(B, **o)         # the same day called twice: replay from the snapshot
    rec = {"mode": "reset", "pkg": a.pkg, "days": int(len(days)), "second_run_bit_identical": bool(np.array_equal(r1["actions"], r2["actions"])), "repeated_call_bit_identical": bool(np.array_equal(x1, x2)),
           "fallbacks": dict(dep._ONLINE_FALLBACKS), "total": float(r1["total_revenue"])}
    (OUT / f"reset_{a.tag}.json").write_text(json.dumps(rec, indent=1)); print(json.dumps(rec), flush=True)


def mode_summary(a):
    """Packaging gates of the preregistration as restated in amendment 1. Timing is read from replay a (pinned to 4 CPUs)."""
    J = lambda n: json.load(open(OUT / f"{n}.json")); Z = lambda n: np.load(OUT / f"{n}.npz")
    ra, rb, rx, ro, rr, ha = J("replay_a"), J("replay_b"), J("replay_x07"), J("replay_off"), J("reset_r60"), J("harness_a")
    pk = json.load(open(ROOT / f"{a.pkg}.json")); ref = np.load(ROOT / "candidates/w1lossless_schedules.npz")["lossless_acts"]
    aa, ab, ao, ah = Z("replay_a"), Z("replay_b"), Z("replay_off"), Z("harness_a")
    reps = {"a": ra, "b": rb, "x07": rx}
    g = {"g1_updates_off_equals_lossless_final": bool(np.array_equal(ao["acts"], ref)),
         "g2_two_replays_bit_identical": bool(np.array_equal(aa["acts"], ab["acts"])),
         "g3_total_s": ra["runtime_s"], "g3_max_day_s": ra["max_day_s"], "g3_pass": bool(ra["runtime_s"] <= 600.0 and ra["max_day_s"] <= 5.0),
         "g3_share_of_40_min": ra["runtime_s"] / BUDGET_S, "g3_update_s": ra["wrapper"]["update_s"], "g3_other_replays_total_s": {k: v["runtime_s"] for k, v in reps.items()},
         "g4_time_skips": {k: v["wrapper"]["n_time_skips"] for k, v in reps.items()},
         "g5_fallbacks": {**{k: v["fallbacks"] for k, v in reps.items()}, "off": ro["fallbacks"], "reset": rr["fallbacks"]}, "g5_failed_updates": {k: v["wrapper"]["n_failed"] for k, v in reps.items()},
         "g5_strict": {k: v["strict"] for k, v in reps.items()},
         "g6_g3_max_abs_daily_diff": pk["g3"][B]["max_abs_daily_diff"], "g6_harness_vs_replay_max_abs_daily": float(np.abs(ah["daily"] - aa["daily"]).max()),
         "g6_harness_bit_identical": bool(np.array_equal(ah["acts"], aa["acts"])),
         "g7_check96_rc": pk["check96"]["rc"], "g8_second_run_bit_identical": rr["second_run_bit_identical"], "g8_repeated_call_bit_identical": rr["repeated_call_bit_identical"]}
    g["g4_pass"] = all(v == 0 for v in g["g4_time_skips"].values()); g["g5_pass"] = all(not v for v in g["g5_fallbacks"].values()) and all(v == 0 for v in g["g5_failed_updates"].values()) and all(g["g5_strict"].values())
    g["g6_pass"] = bool(g["g6_g3_max_abs_daily_diff"] <= 0.01 and g["g6_harness_vs_replay_max_abs_daily"] <= 0.01)
    ok = bool(g["g1_updates_off_equals_lossless_final"] and g["g2_two_replays_bit_identical"] and g["g3_pass"] and g["g4_pass"] and g["g5_pass"] and g["g6_pass"] and g["g7_check96_rc"] == 0
              and g["g8_second_run_bit_identical"] and g["g8_repeated_call_bit_identical"])
    d = Z("replay_a")["daily"]; w1 = np.load(OUT / "replay_off.npz")["daily"]; diff = d - w1
    desc = {"in_sample_total": ra["total"], "in_sample_total_updates_off": ro["total"], "in_sample_days_differ": int((np.abs(aa["acts"] - ao["acts"]).max(1) > 1e-9).sum()),
            "in_sample_daily_diff_min_max": [float(diff.min()), float(diff.max())], "x07_total": rx["total"], "drift_final": {k: v["drift"][str(v["days"])] for k, v in reps.items()},
            "updates": {k: v["wrapper"] for k, v in reps.items()}}
    out = {"pass": ok, "gates": g, "replay_a": ra, "descriptive": desc, "package": {"name": pk["name"], "zip": pk["zip"], "zip_bytes": pk["zip_bytes"], "g3": pk["g3"], "check96": {**pk["check96"], "peak_rss_mb": float(re.search(r'"peak_rss_mb": ([0-9.]+)', pk["check96"]["tail"]).group(1))}}}
    (OUT / "gates.json").write_text(json.dumps(out, indent=1)); print(json.dumps({"pass": ok, **g}, indent=1)); print(json.dumps(desc)[:1500])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=("replay", "harness", "reset", "summary")); ap.add_argument("--pkg", required=True); ap.add_argument("--tag", default="")
    ap.add_argument("--transform", default="identity", choices=("identity", "x0.7")); ap.add_argument("--days", type=int, default=366); a = ap.parse_args()
    {"replay": mode_replay, "harness": mode_harness, "reset": mode_reset, "summary": mode_summary}[a.mode](a)


if __name__ == "__main__":
    main()
