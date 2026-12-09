"""Assemble the evaluator-ready submission folder + zip from a manifest of trained member files.

usage: python scripts/build_submission.py --members results/.../ckpt/full_seed0.pt.final ... --kind forecast --out submission
       [--combo-json <file>]  080: {"lossless"|"lossy": {"spec": <frozen bess.combo spec>, "members": {"tf03": [paths], ...}}};
       the battery entries given there are scheduled by the combo (bess.deploy builds it with bess.combo.build)
"""
import argparse, json, shutil, zipfile, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
MODULES = sorted(p.name for p in (ROOT / "bess").glob("*.py"))     # the whole package: the included scripts import rl.py / supply.py too
SKIP_SCRIPTS = {"team_brief_pdf.py"}        # team-brief PDF renderer (fpdf, markdown_it): report tooling, not data/training/selection code
# small selection records, so the model-selection chain (scripts/93_final_build2.py) and the member configs ship with the code
RECORDS = ["results/final_combo2.json", "results/final_build2.json", "results/91_holdout2/holdout2.json",
           "results/91_holdout2/entrants.json", "results/90h_combo/table.json", "results/90_full/configs/final_members.json",
           "results/90_full/configs/final_members2_dfl_44.json", "results/90_full/configs/final_members2_e1full_mse.json",
           "results/90_full/configs/final_members2_e5fourier_dfl.json"]
ENTRY = '''"""Official evaluator entrypoint ({fn}). Delegates to bess.deploy (CPU, offline, no hidden files)."""
import sys
from pathlib import Path
_here = str(Path(__file__).resolve().parent)
if _here not in sys.path:
    sys.path.insert(0, _here)
from bess.deploy import schedule as _schedule


def {fn}(month, day, weekday, initial_energy, days_remaining, net_load_forecast,
             past_net_load_forecasts, past_realized_net_load, past_realized_da_prices):
    return _schedule("{battery}", month, day, weekday, initial_energy, days_remaining, net_load_forecast,
                     past_net_load_forecasts, past_realized_net_load, past_realized_da_prices)
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--members", nargs="*", default=[], help="members shared by both batteries")
    ap.add_argument("--members-lossless", nargs="*", default=[])
    ap.add_argument("--members-lossy", nargs="*", default=[])
    ap.add_argument("--bias-shrink", type=float, default=0.0, help="online_bias_shrink (070 O2); 0 = off")
    ap.add_argument("--mean7-blend", type=float, default=0.0, help="mean7_blend weight (070 O3); 0 = off")
    ap.add_argument("--kind", default="forecast")
    ap.add_argument("--out", default="submission")
    ap.add_argument("--time-limit", type=float, default=10.0)
    ap.add_argument("--horizon-used", type=int, default=1)
    ap.add_argument("--terminal-value", type=float, default=0.0)
    ap.add_argument("--zip", default="submission_ready.zip")
    ap.add_argument("--combo-json", default=None, help="080 combo specs + logical member paths per battery")
    a = ap.parse_args()
    out = ROOT / a.out
    if out.exists():
        shutil.rmtree(out)
    (out / "bess").mkdir(parents=True)
    (out / "saved_models").mkdir()
    (out / "scripts").mkdir()
    for m in MODULES:
        shutil.copy(ROOT / "bess" / m, out / "bess" / m)
    for s in sorted((ROOT / "scripts").glob("*.py")):
        if s.name not in SKIP_SCRIPTS:
            shutil.copy(s, out / "scripts" / s.name)
    for r in RECORDS:
        (out / r).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / r, out / r)
    combo = json.load(open(a.combo_json)) if a.combo_json else {}
    for b in ("lossless", "lossy"):
        if b not in combo and not (a.members or getattr(a, f"members_{b}")):
            ap.error(f"{b}: give --members / --members-{b}, or a combo entry in --combo-json")
    copied = {}
    def copy(m):
        if m not in copied:
            dst = f"saved_models/member_{len(copied):02d}.pt"
            shutil.copy(m, out / dst); copied[m] = dst
        return copied[m]
    man = {"kind": a.kind, "members": [copy(m) for m in a.members], "time_limit_s": a.time_limit, "horizon_used": a.horizon_used,
           "terminal_value": a.terminal_value, "online_bias_shrink": a.bias_shrink, "mean7_blend": a.mean7_blend,
           "built": time.strftime("%Y-%m-%d %H:%M:%S"), "sources": {"shared": a.members, "lossless": a.members_lossless, "lossy": a.members_lossy}}
    for b, lst in (("lossless", a.members_lossless), ("lossy", a.members_lossy)):
        if lst:
            man[f"members_{b}"] = [copy(m) for m in lst]
    if combo:
        man["combo"] = {b: {"spec": ent["spec"], "members": {k: [copy(m) for m in v] for k, v in ent["members"].items()},
                            "sources": ent["members"], "dev_name": ent.get("dev_name")} for b, ent in combo.items()}
    (out / "saved_models" / "manifest.json").write_text(json.dumps(man, indent=1))
    for fn, bat in (("schedule_lossless", "lossless"), ("schedule_lossy", "lossy")):
        (out / f"{fn}.py").write_text(ENTRY.format(fn=fn, battery=bat))
    for srcs, dst in ((("requirements.txt",), "requirements.txt"), (("requirements-experiments.txt",), "requirements-experiments.txt"),
                      (("submission_README.md", "README.md"), "README.md"), (("submission_README.zh.md", "README.zh.md"), "README.zh.md")):
        # repository checkout: submission_README*.md; inside an extracted package the READMEs already carry their final names.
        # All four are required: if none of the candidates exists, shutil.copy raises (no silent skip).
        src = next((ROOT / c for c in srcs if (ROOT / c).exists()), ROOT / srcs[0])
        shutil.copy(src, out / dst)
    (out / "data").mkdir(exist_ok=True)
    (out / "data" / "README.txt").write_text("Place the course's training_data.csv and initial_history.csv here to retrain or replay "
                                             "(not needed for inference).\n")
    zpath = ROOT / a.zip
    if zpath.exists():
        zpath.unlink()
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in out.rglob("*"):
            if f.is_file() and "__pycache__" not in f.parts and f.suffix != ".pyc":
                z.write(f, f.relative_to(out))
    print("built", out, "->", zpath, f"{zpath.stat().st_size/1e6:.2f} MB")


if __name__ == "__main__":
    main()
