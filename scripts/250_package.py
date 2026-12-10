"""250 (prereg results/250_LOSSLESS_FINETUNE_SHOT_PREREGISTRATION.md): the trimmed upload zip of the in-run fine-tuning package (lossless track).
Same file trimming and README base as scripts/build_final_zips.py (imported, not modified); the README's section 2a is rewritten for the in-run
fine-tuning, the runtime table is replaced by the measured replay of this package, and the scripts behind it are added. Runtime files stay
byte-identical to candidates/ft4lossless.zip. Writes candidates/submit/lossless_final2.zip and candidates/submit/build_record_lossless_final2.json;
existing files in candidates/submit are not touched.
usage: python scripts/250_package.py
"""
from __future__ import annotations
import hashlib, importlib.util, json, re, shutil, tempfile, zipfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
NAME = "ft4lossless"; SRC = ROOT / f"candidates/{NAME}.zip"; DST = ROOT / "candidates/submit/lossless_final2.zip"; B = "lossless"
spec = importlib.util.spec_from_file_location("bfz", ROOT / "scripts/build_final_zips.py"); bfz = importlib.util.module_from_spec(spec); spec.loader.exec_module(bfz)
ADD = list(bfz.ADD) + [f"scripts/{n}.py" for n in ("lib180", "lib190", "240_last", "250_explore", "250_gates", "250_package")]


def readme(text, man, G, E1, E2, T240):
    s = bfz.sub1; on = man[f"online_{B}"]; clip = on["inner"]["clip"]; c = f"{clip:.2f}"; rp = G["replay_a"]; spec_json = json.dumps(on)
    ins_gap = float(bfz.REPLAY[B][0].replace(',', '')) - rp['total']
    runs = E2["runs"]["x0.7"]; k5 = T240["candidates"]["K5:FT4+W1+CLIP"]; H = E2["chains"]["x0.7"]["H"]["M25"]; bar = E2["bar_per_block_x0.7"]
    fmt = lambda x: f"{x:+,.0f}".replace("-", "\u2212")
    text = bfz.readme(text, B, NAME)
    text = s(text, f"It is the shipped method plus one in-run online correction on the {B} battery (§2a).",
             f"It is the shipped method plus two in-run steps on the {B} battery (§2a): fine-tuning of the forecaster networks on the days revealed so far in the run, and an hour-bias correction of the combined forecast.")
    text = s(text, f"For the {B} battery the combined forecast then passes through the online hour-bias correction (§2a).",
             f"For the {B} battery the networks are first fine-tuned on the days revealed so far in the run, and the combined forecast then passes through the online hour-bias correction (§2a).")
    text = s(text, f"For the {B} battery the hour-bias state of §2a also carries over between the consecutive days of one run; nothing else carries over between calls.",
             f"For the {B} battery the state of §2a also carries over between the consecutive days of one run: the fine-tuned copies of the networks, their optimizer state, "
             "a replay buffer of at most 100 revealed days and the hour-bias residuals. Nothing else carries over between calls.")
    a, b = text.index("## 2a. "), text.index("## 3. Battery model\n")
    sec = f"""## 2a. In-run fine-tuning and hour-bias correction ({B} battery only)

The handout allows it: "During an evaluation run, your algorithm may update its models using information supplied by the evaluator."
Both steps use only the nine inputs the evaluator supplies. The realized price of a day is read the next day from column 1 of `past_realized_da_prices`.

- **Fine-tuning.** The package keeps private copies of the six {B} forecaster networks. Each day, the day revealed since the last call (its nine inputs, its realized price and its actual starting SoC) joins a replay buffer of the last {on['buffer']} revealed days. A day whose peak |price| is more than {on['guard']:g} times the median daily peak of the six days before it is not added. Then every network takes {on['steps']} AdamW steps (learning rate {on['lr']:g}, weight decay 1e-4, gradient norm clipped at 1) on the SPO+ loss, the decision-focused loss also used in training. Each step uses {on['minibatch']} buffer days: the buffer is shuffled once a day and the steps take non-overlapping slices of the shuffle (all buffer days while there are fewer than {on['minibatch']}). Today's forecast is the frozen-weight combination of §7, computed on the tuned networks.
- **Hour-bias rule.** p′ = p̂ − 0.25 × r. Here p̂ is today's combined forecast from the tuned networks, and r is the per-hour mean of (p̂ − y) over the last m = 5 revealed days of this run, where each day's residual is first clipped hour by hour to ±{c} USD/MWh. On the first day of a run there is no revealed day yet, so p′ = p̂.
- **Code.** `bess/online.py: SpoFineTuneBlend` (fine-tuning) with `HourBiasPlus` (correction) as its inner step, built in `bess/deploy.py: _make_online` and called from `_online_apply`. The setting is in `saved_models/manifest.json`: `"online_{B}": {spec_json}`.
- **Run boundaries and determinism.** The state resets when a call is not the next calendar day with `days_remaining` one smaller: the shipped weights, fresh optimizers and the seeded random stream (dropout and shuffles) are restored, so a new run starts clean. A repeated call for the same day replays from a snapshot taken before the first one, so repeated calls give the same schedule. The update steps run on one thread. Two full local replays gave bit-identical schedules.
- **Runtime guard.** The package measures its own update time. On a day when the cumulative update time already exceeds {on['time_guard'][0]:g} × {on['time_guard'][1]:,.0f} s × (days seen ÷ days in the run), the update is skipped; forecasting and the correction continue. Updates therefore cannot use more than about {on['time_guard'][0] * on['time_guard'][1] / 60:.0f} of the 40 minutes on any machine. In the local replay the guard never triggered (§4).
- **Failure handling.** If an update step fails, the shipped weights are restored and tuning stops for the rest of the run; the hour-bias correction continues. If the whole in-run step fails, the uncorrected forecast is used and the state is cleared. It never returns zeros.
- **What the evidence shows and does not show.** This upload seeks upside; it is not a proven improvement. Compared with the hour-bias correction alone (the previous upload), on the same days and solver:
  - On the 10 dev folds, where the networks had seen the neighbouring weeks of the tested block, full-batch fine-tuning at this learning rate **lowered** revenue ({fmt(k5['dev_identity'])} USD over 282 days), and on the 7 forward folds it was {fmt(k5['fwd_identity'])} USD over 198 days (`scripts/240_last.py`).
  - On five 84-day runs whose networks were trained only on other blocks, at 0.7 × the training-data price spread, the packaged rule gained {runs['M25']['mean']:+.1f} USD per 28-day block (9 distinct blocks, positive in {runs['M25']['pos']} of 9; the full-batch rule {runs['FT100']['mean']:+.1f}). Chained past 84 days, up to 196 run days, the blocks after day 84 gained {H['mean']:+.1f} USD per block (4 distinct blocks). The gain grows with how long ago the networks' training data ended (`scripts/250_explore.py`).
  - Passing the leading team needs about {bar:+.1f} USD per block at that spread. Whether the test period resembles the stale runs or the dev folds is unknown; pooled over both, the expected change is near zero. Runs longer than 196 days were not tested.
- **Local full-year replay** (in-sample, 366 days from a full battery): {rp['total']:,.2f} USD with this package, {bfz.REPLAY[B][0]} USD with the hour-bias correction alone, {bfz.REPLAY[B][1]} USD for the shipped package. All three are in-sample: the networks were trained on these days, and here they are also fine-tuned on them, so this number only shows that the run completes and is stable. It is {ins_gap:,.0f} USD below the correction alone, the same direction as on the dev folds, where the networks had also seen the tuned days. {G['descriptive']['in_sample_days_differ']} of the 366 days get a different schedule.

"""
    text = text[:a] + sec + text[b:]
    text = s(text, " In this package `scripts/lib170.py` also imports a wrapper class (`StrategyHedge`) that is only in the repository's later `bess/online.py`; the runtime `bess/online.py` here is kept exactly as tested.", "")
    text = s(text, "The code needs no GPU and runs PyTorch with 2 threads.", "The code needs no GPU and runs PyTorch with 2 threads (the fine-tuning steps of §2a run on 1 thread).")
    m = re.search(r"\| Whole run \| [0-9.]+ s \| ([0-9.]+ s) \|\n\| Slowest day \| [0-9.]+ s \| ([0-9.]+ s) \|\n\| Mean per day \| [0-9.]+ s \| ([0-9.]+ s) \|\n", text); assert m
    text = text.replace(m.group(0), f"| Whole run | {rp['runtime_s']:.0f} s | {m.group(1)} |\n| Slowest day | {rp['max_day_s']:.1f} s | {m.group(2)} |\n| Mean per day | {rp['runtime_s'] / rp['days']:.2f} s | {m.group(3)} |\n")
    text = s(text, "- Peak memory: 0.5 GB.\n", f"- Peak memory: 0.5 GB for the shipped package; {G['package']['check96']['peak_rss_mb'] / 1024:.1f} GB for this package (the independent check of the whole package, both batteries).\n")
    text = s(text, "- CUDA was never initialized.\n",
             "- CUDA was never initialized.\n"
             f"- The {B} column is this package with in-run fine-tuning (`scripts/250_gates.py replay`, pinned to 4 CPUs): {rp['wrapper']['update_s']:.0f} s of the {rp['runtime_s']:.0f} s are update steps, "
             f"{rp['runtime_s'] / 2400:.0%} of the 40-minute limit on the local machine. The runtime guard of §2a keeps the update time below {on['time_guard'][0] * on['time_guard'][1] / 60:.0f} minutes on a slower machine. "
             "**Run the Validator portal first and read the runtime it reports before using a Tester submission.**\n")
    text = s(text, f"- `online_{B}` (this package): the in-run correction of §2a, `{{\"type\": \"hour_bias\", \"shrink\": 0.25, \"m\": 5}}`.", f"- `online_{B}` (this package): the in-run steps of §2a, `{spec_json}`.")
    text = s(text, f"python scripts/150_package.py --name {NAME} --online-{B} '{{\"type\":\"hour_bias\",\"shrink\":0.25,\"m\":5}}' --check --g3\n",
             f"python scripts/150_package.py --name {NAME} --online-{B} '{json.dumps(on, separators=(',', ':'))}' --check --g3\n"
             "# in-run fine-tuning (phases 240, 250): paired comparison with the hour-bias correction, exploration, packaging replays, this zip\n"
             "python scripts/240_last.py --stage run && python scripts/240_last.py --stage score && python scripts/240_last.py --stage runs07\n"
             "python scripts/250_explore.py --stage run && python scripts/250_explore.py --stage analyze && python scripts/250_explore.py --stage run2 && python scripts/250_explore.py --stage analyze2\n"
             f"python scripts/250_gates.py replay --pkg candidates/{NAME} --tag a && python scripts/250_package.py\n")
    text = s(text, f"**Online correction ({B}, this package).** The {B} forecast is corrected in-run by the per-hour bias of the last 5 revealed days, shrunk by 0.25 (§2a).",
             f"**In-run steps ({B}, this package).** The {B} networks are fine-tuned in-run on the revealed days with the SPO+ loss, and the combined forecast is corrected by the per-hour bias of the last 5 revealed days (residuals clipped at ±{c} USD/MWh), shrunk by 0.25 (§2a).")
    return text


def main():
    assert not DST.exists(), "never overwrite an existing upload zip"
    G = json.load(open(ROOT / "results/250_shot/gates.json")); assert G["pass"], "packaging gates must pass first"
    E1 = json.load(open(ROOT / "results/250_shot/explore_summary.json")); E2 = json.load(open(ROOT / "results/250_shot/explore_summary2.json")); T240 = json.load(open(ROOT / "results/240_last/table.json"))
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "pkg"
        with zipfile.ZipFile(SRC) as z:
            z.extractall(d)
        man = json.load(open(d / "saved_models/manifest.json")); assert man[f"online_{B}"] == G["replay_a"]["online"]
        before = sorted(str(p.relative_to(d)) for p in d.rglob("*") if p.is_file())
        for rel in bfz.DELETE:
            assert (d / rel).is_file(), rel
            (d / rel).unlink()
        for rel in ADD:
            assert not (d / rel).exists(), rel
            shutil.copy2(ROOT / rel, d / rel)
        (d / "README.md").write_text(readme((d / "README.md").read_text(encoding="utf-8"), man, G, E1, E2, T240), encoding="utf-8")
        after = sorted(str(p.relative_to(d)) for p in d.rglob("*") if p.is_file())
        assert not any("__pycache__" in f or f.endswith((".csv", ".pyc")) for f in after)
        with zipfile.ZipFile(DST, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for rel in after:
                z.write(d / rel, arcname=rel)
    with zipfile.ZipFile(SRC) as zs, zipfile.ZipFile(DST) as zd:           # runtime files byte-identical to the source zip
        same = {n: zs.read(n) == zd.read(n) for n in zs.namelist() if n.startswith(bfz.RUNTIME_PREFIXES)}
        assert all(same.values()) and set(same) == {n for n in zd.namelist() if n.startswith(bfz.RUNTIME_PREFIXES)}
    rec = {"battery": B, "source": str(SRC.relative_to(ROOT)), "source_sha256": hashlib.sha256(SRC.read_bytes()).hexdigest(), "zip": str(DST.relative_to(ROOT)), "sha256": hashlib.sha256(DST.read_bytes()).hexdigest(),
           "bytes": DST.stat().st_size, "files_before": len(before), "files_after": len(after), "added": ADD, "runtime_files_identical": len(same), "online": man[f"online_{B}"], "replay_in_sample": G["replay_a"]["total"]}
    (DST.parent / "build_record_lossless_final2.json").write_text(json.dumps(rec, indent=1)); print(json.dumps(rec))


if __name__ == "__main__":
    main()
