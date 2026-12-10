"""Final upload zips, one per battery: the phase-190 upload-list pick for each track (hour-bias online correction W1, shrink 0.25,
m 5) with the file set trimmed to what the evaluator runs and what the handout requires (scheduler code, data-processing, training
and selection code, learned models, README). Runtime files (entry points, bess/, saved_models/) stay byte-identical to the source
zip; only report / figure / audit-text generators and one-off diagnostics are removed, the online-selection scripts are added and the
README is updated to describe the online correction. The source zips and the shipped package are not touched.
usage: python scripts/build_final_zips.py [--lossless candidates/w1lossless.zip] [--lossy candidates/w1lossy.zip] [--out candidates/submit]
"""
from __future__ import annotations
import argparse, hashlib, json, shutil, tempfile, zipfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

DELETE = ["README.zh.md"] + [f"scripts/{n}.py" for n in (
    # report, figure and audit-text generators (write documents, select nothing)
    "00_audit_text", "30_audit_text", "70_audit_text", "84_audit_appendix", "84_audit_stats", "audit_stats", "audit_s3_gate",
    "92_phase2_figures", "101_phase3_figures", "102_team_figures", "make_report", "report_tables",
    # one-off descriptive diagnostics and implementation gates (no candidate, no selection step reads their output)
    "06_diagnostics", "110_c3_leverage", "110_caruana_insample", "110_elasticity", "110_m_diag", "120_r2_diag", "90b_ceiling",
    "check_zero_init", "90_repro_gate", "110_supply_tests", "100_terminal_check",
    # superseded phase-1 build / check, and a check that needs the course starter kit (not shipped)
    "87_final_build", "88_e2e_check", "89b_starter_env_check")]
# the scripts that screened, scored, ranked and packaged the online correction (phases 150, 170, 190)
ADD = [f"scripts/{n}.py" for n in ("lib150", "150_online", "150_score", "lib170", "170_online", "170_score", "190_score", "150_package")]
RUNTIME_PREFIXES = ("schedule_lossless.py", "schedule_lossy.py", "bess/", "saved_models/")
ODDS = {"lossless": {"mean": 151, "sd": 76, "p": 0.98, "pos": 9}, "lossy": {"mean": 64, "sd": 73, "p": 0.81, "pos": 7}}
REPLAY = {"lossless": ("120,575.44", "120,595.75"), "lossy": ("108,455.04", "108,550.16")}
# identity-scale deltas vs the uncorrected blend (results/150_online/table.json): dev 10 folds / forward 7 folds, with the noise rulers
NOISE = {"lossless": ("+10", "110.8", "+175", "260"), "lossy": ("−80", "100", "+17", "211")}


def sub1(text, old, new):
    assert text.count(old) == 1, old[:60]
    return text.replace(old, new)


def readme(text, b, name):
    other = "lossy" if b == "lossless" else "lossless"; o = ODDS[b]; rp = REPLAY[b]; nz = NOISE[b]
    text = sub1(text, "**English** | [中文](README.zh.md)\n\n", "")
    text = sub1(text, "**Team / leaderboard name: The Grateful Grid**\n",
                "**Team / leaderboard name: The Grateful Grid**\n\n"
                f"**This package (`{name}`) is the upload for the {b} track.** It is the shipped method plus one in-run online correction "
                f"on the {b} battery (§2a). The {other} scheduler in this package is the shipped one, unchanged.\n")
    text = sub1(text, "combines them with the frozen weights in `saved_models/manifest.json` (see §7).",
                "combines them with the frozen weights in `saved_models/manifest.json` (see §7). "
                f"For the {b} battery the combined forecast then passes through the online hour-bias correction (§2a).")
    text = sub1(text, "Models are loaded once and cached; nothing else carries over between calls.",
                f"Models are loaded once and cached. For the {b} battery the hour-bias state of §2a also carries over between the "
                "consecutive days of one run; nothing else carries over between calls.")
    sec = f"""## 2a. Online hour-bias correction ({b} battery only)

The handout allows it: "During an evaluation run, your algorithm may update its models using information supplied by the evaluator."
The correction uses only the realized prices the evaluator supplies as inputs.

- **Rule.** p′ = p̂ − 0.25 × r. Here p̂ is today's combined 24-hour forecast before correction, and r is the per-hour mean of (p̂ − y) over the last m = 5 days of this run whose price is already revealed. y is the realized price of that day, read the next day from column 1 of `past_realized_da_prices`. On the first day of a run there is no revealed day yet, so p′ = p̂.
- **Code.** `bess/online.py: HourBias` (with `OnlineBase`), called from `bess/deploy.py: _online_apply`. The setting is in `saved_models/manifest.json`: `"online_{b}": {{"type": "hour_bias", "shrink": 0.25, "m": 5}}`.
- **Run boundaries.** The state resets when a call is not the next calendar day with `days_remaining` one smaller, so a new run starts clean. A repeated call for the same day replays from a snapshot taken before the first one, so repeated calls give the same schedule. If the correction itself fails, the raw forecast is used and the state is cleared; it never returns zeros.
- **How it was chosen.** Several online wrappers were screened on the 10 dev folds and the 7 forward-chained folds (phase 150) and on multi-block forward runs (phase 170). The final ranking (phase 190) pooled one value per 28-day block (n = 10), scaled to the test length and price spread. For this track it gives mean +{o['mean']} USD, sd {o['sd']}, P(gain > 0) = {o['p']}, positive in {o['pos']} of 10 blocks. This ranking is a rule for choosing what to upload, not a proven effect. Against the uncorrected blend the correction changes the dev total by {nz[0]} USD (noise ruler {nz[1]}) and the forward total by {nz[2]} USD (ruler {nz[3]}); both are within noise.
- **Local full-year replay** (in-sample, 366 days from a full battery): {rp[0]} USD with the correction, {rp[1]} USD for the shipped package. Both numbers are in-sample: the models were trained on these days.

"""
    text = sub1(text, "## 3. Battery model\n", sec + "## 3. Battery model\n")
    text = sub1(text, "requirements.txt, requirements-experiments.txt, README.md, README.zh.md",
                "requirements.txt, requirements-experiments.txt, README.md")
    text = sub1(text, "python scripts/build_submission.py --out submission --zip submission_ready.zip --combo-json results/final_combo2.json\n```\n",
                "python scripts/build_submission.py --out submission --zip submission_ready.zip --combo-json results/final_combo2.json\n"
                "# online correction (phases 150, 170, 190): screen, score and rank the wrappers, then build this package\n"
                "python scripts/150_online.py --kind both && python scripts/150_score.py      # dev + forward folds (lib150.py)\n"
                "python scripts/170_online.py --kind all && python scripts/170_score.py       # multi-block forward runs (lib170.py)\n"
                "python scripts/190_score.py                                                  # pooled upload-list rule (needs the phase-190 run records)\n"
                f"python scripts/150_package.py --name {name} --online-{b} '{{\"type\":\"hour_bias\",\"shrink\":0.25,\"m\":5}}' --check --g3\n"
                "```\n\n"
                "The online-selection scripts, like the hold-out scripts, run from the repository checkout: they read the full `results/` records."
                + (" In this package `scripts/lib170.py` also imports a wrapper class (`StrategyHedge`) that is only in the repository's later "
                   "`bess/online.py`; the runtime `bess/online.py` here is kept exactly as tested." if b == "lossless" else "") + "\n")
    text = sub1(text, "trained with SPO+ through the lossy proxy battery.",          # its config sets no dfl_eta, so the SPO+ proxy is the lossless battery
                "trained with SPO+ (through the lossless proxy battery) mixed with 0.5 MSE.")
    text = sub1(text, "- `dev_name`: the name of the selected combination.\n",
                "- `dev_name`: the name of the selected combination.\n"
                f"- `online_{b}` (this package): the in-run correction of §2a, `{{\"type\": \"hour_bias\", \"shrink\": 0.25, \"m\": 5}}`.\n"
                "- `candidate`: the package name, build time and what was changed relative to the shipped package.\n")
    text = sub1(text, "Every neural member is a 3-seed ensemble retrained on all 366 days.",
                f"**Online correction ({b}, this package).** The {b} forecast is corrected in-run by the per-hour bias of the last 5 revealed days, shrunk by 0.25 (§2a).\n\n"
                "Every neural member is a 3-seed ensemble retrained on all 366 days.")
    return text


def build(src, b, out):
    name = Path(src).stem
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "pkg"
        with zipfile.ZipFile(src) as z:
            z.extractall(d)
        before = sorted(str(p.relative_to(d)) for p in d.rglob("*") if p.is_file())
        for rel in DELETE:
            assert (d / rel).is_file(), rel
            (d / rel).unlink()
        for rel in ADD:
            assert not (d / rel).exists(), rel
            shutil.copy2(ROOT / rel, d / rel)
        (d / "README.md").write_text(readme((d / "README.md").read_text(encoding="utf-8"), b, name), encoding="utf-8")
        after = sorted(str(p.relative_to(d)) for p in d.rglob("*") if p.is_file())
        assert not any("__pycache__" in f or f.endswith((".csv", ".pyc")) for f in after)
        dst = Path(out) / f"{b}_final.zip"; dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            dst.unlink()
        with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for rel in after:
                z.write(d / rel, arcname=rel)
        with zipfile.ZipFile(src) as zs, zipfile.ZipFile(dst) as zd:       # runtime files byte-identical to the source zip
            same = {n: zs.read(n) == zd.read(n) for n in zs.namelist() if n.startswith(RUNTIME_PREFIXES)}
            assert all(same.values()) and set(same) == {n for n in zd.namelist() if n.startswith(RUNTIME_PREFIXES)}
    rec = {"battery": b, "source": str(src), "source_sha256": hashlib.sha256(Path(src).read_bytes()).hexdigest(), "zip": str(dst),
           "sha256": hashlib.sha256(dst.read_bytes()).hexdigest(), "bytes": dst.stat().st_size, "files_before": len(before),
           "files_after": len(after), "deleted": DELETE, "added": ADD, "runtime_files_identical": len(same)}
    print(json.dumps({k: v for k, v in rec.items() if k not in ("deleted", "added")}))
    return rec


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--lossless", default=str(ROOT / "candidates/w1lossless.zip"))
    ap.add_argument("--lossy", default=str(ROOT / "candidates/w1lossy.zip")); ap.add_argument("--out", default=str(ROOT / "candidates/submit")); a = ap.parse_args()
    recs = [build(a.lossless, "lossless", a.out), build(a.lossy, "lossy", a.out)]
    (Path(a.out) / "build_record.json").write_text(json.dumps(recs, indent=1))


if __name__ == "__main__":
    main()
