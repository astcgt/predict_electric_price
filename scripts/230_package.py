"""230 (prereg results/230_LOSSY_LAST_UPLOAD_PREREGISTRATION.md): the trimmed upload zip of the clipped hour-bias candidate. Same file trimming
and README base as scripts/build_final_zips.py (imported, not modified); the README's online-correction section is extended by the clip and
scripts/230_last.py (the paired comparison that chose it) is added. Runtime files stay byte-identical to candidates/w1cliplossy.zip. Writes
candidates/submit/lossy_final2.zip and candidates/submit/build_record_lossy_final2.json; existing files in candidates/submit are not touched.
usage: python scripts/230_package.py
"""
from __future__ import annotations
import hashlib, importlib.util, json, shutil, tempfile, zipfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "candidates/w1cliplossy.zip"; DST = ROOT / "candidates/submit/lossy_final2.zip"; B = "lossy"
spec = importlib.util.spec_from_file_location("bfz", ROOT / "scripts/build_final_zips.py"); bfz = importlib.util.module_from_spec(spec); spec.loader.exec_module(bfz)
ADD = list(bfz.ADD) + ["scripts/230_last.py"]


def readme(text, clip, replay, table):
    c = f"{clip:.2f}"; k = table["candidates"]["K2:CLIP"]; s = bfz.sub1
    text = bfz.readme(text, B, "w1cliplossy")
    text = s(text, "y is the realized price of that day, read the next day from column 1 of `past_realized_da_prices`.",
             "y is the realized price of that day, read the next day from column 1 of `past_realized_da_prices`. "
             f"Before averaging, each day's residual (p̂ − y) is clipped hour by hour to ±{c} USD/MWh, so one extreme-price day cannot drag the correction for the following five days.")
    text = s(text, "`bess/online.py: HourBias` (with `OnlineBase`)", "`bess/online.py: HourBiasPlus` (a subclass of `HourBias`, with `OnlineBase`)")
    text = s(text, f'`"online_{B}": {{"type": "hour_bias", "shrink": 0.25, "m": 5}}`.\n- **Run boundaries.**', f'`"online_{B}": {{"type": "hour_bias", "shrink": 0.25, "m": 5, "clip": {clip!r}}}`.\n- **Run boundaries.**')
    text = s(text, "both are within noise.\n",
             "both are within noise.\n"
             f"- **The clip.** The clip level {c} USD/MWh is the 0.95 quantile of the absolute out-of-fold residual of the {B} blend on the 282 development days. "
             "It was compared with the unclipped correction on the same dev folds, forward folds and multi-block runs (`scripts/230_last.py`), one value per 28-day block: "
             f"it changes the schedule on about 5% of the days, the dev total by {k['dev_identity']:+.0f} USD and the forward total by {k['fwd_identity']:+.0f} USD, positive in {k['pos']} of 10 blocks and zero or slightly negative in the rest. "
             "These differences are within noise; the clip is a choice between two near-identical settings, not a proven effect.\n")
    text = s(text, f"{bfz.REPLAY[B][0]} USD with the correction", f"{replay:,.2f} USD with the correction")
    text = s(text, f"--online-{B} '{{\"type\":\"hour_bias\",\"shrink\":0.25,\"m\":5}}' --check --g3\n",
             f"--online-{B} '{{\"type\":\"hour_bias\",\"shrink\":0.25,\"m\":5,\"clip\":{clip!r}}}' --check --g3\n"
             "python scripts/230_last.py --stage run && python scripts/230_last.py --stage score   # clipped vs unclipped correction (needs the phase-190 run records)\n")
    text = s(text, f'the in-run correction of §2a, `{{"type": "hour_bias", "shrink": 0.25, "m": 5}}`.', f'the in-run correction of §2a, `{{"type": "hour_bias", "shrink": 0.25, "m": 5, "clip": {clip!r}}}`.')
    text = s(text, "per-hour bias of the last 5 revealed days, shrunk by 0.25 (§2a).", f"per-hour bias of the last 5 revealed days (residuals clipped at ±{c} USD/MWh), shrunk by 0.25 (§2a).")
    return text


def main():
    rec0 = json.load(open(ROOT / "candidates/w1cliplossy.json")); clip = float(rec0["online"]["online_lossy"]["clip"]); replay = float(rec0["g3"]["lossy"]["package_total"])
    table = json.load(open(ROOT / "results/230_last/table.json")); assert abs(table["clip"] - clip) == 0.0 and not DST.exists(), "never overwrite an existing upload zip"
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "pkg"
        with zipfile.ZipFile(SRC) as z:
            z.extractall(d)
        before = sorted(str(p.relative_to(d)) for p in d.rglob("*") if p.is_file())
        for rel in bfz.DELETE:
            assert (d / rel).is_file(), rel
            (d / rel).unlink()
        for rel in ADD:
            assert not (d / rel).exists(), rel
            shutil.copy2(ROOT / rel, d / rel)
        (d / "README.md").write_text(readme((d / "README.md").read_text(encoding="utf-8"), clip, replay, table), encoding="utf-8")
        after = sorted(str(p.relative_to(d)) for p in d.rglob("*") if p.is_file())
        assert not any("__pycache__" in f or f.endswith((".csv", ".pyc")) for f in after)
        with zipfile.ZipFile(DST, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for rel in after:
                z.write(d / rel, arcname=rel)
    with zipfile.ZipFile(SRC) as zs, zipfile.ZipFile(DST) as zd:           # runtime files byte-identical to the source zip
        same = {n: zs.read(n) == zd.read(n) for n in zs.namelist() if n.startswith(bfz.RUNTIME_PREFIXES)}
        assert all(same.values()) and set(same) == {n for n in zd.namelist() if n.startswith(bfz.RUNTIME_PREFIXES)}
    rec = {"battery": B, "source": str(SRC.relative_to(ROOT)), "source_sha256": hashlib.sha256(SRC.read_bytes()).hexdigest(), "zip": str(DST.relative_to(ROOT)), "sha256": hashlib.sha256(DST.read_bytes()).hexdigest(),
           "bytes": DST.stat().st_size, "files_before": len(before), "files_after": len(after), "added": ADD, "runtime_files_identical": len(same), "clip": clip, "replay_2024_in_sample": replay}
    (DST.parent / "build_record_lossy_final2.json").write_text(json.dumps(rec, indent=1)); print(json.dumps(rec))


if __name__ == "__main__":
    main()
