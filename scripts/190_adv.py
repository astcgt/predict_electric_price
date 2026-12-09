"""190A (prereg results/190A_ADVERSARIAL_PREREGISTRATION.md): adversarial training variants of the four shipped member configs.
  ctl  same code path, nothing added (paired control)
  da   domain-adversarial: block discriminator on the mean hour token feeding model.out, gradient reversal weight lambda (ramped)
  ga   GAN augmentation: conditional WGAN-GP (yesterday + calendar -> today's net-load forecast and price), batch samples replaced with prob p
  at   FGSM adversarial training on today's net-load forecast, eps in normalised units
Stages: gan (GPU; one generator per fold x seed + realism readouts), train (GPU; one member), gate (GPU; inert variants on one fold), eval (CPU).
Nothing under bess/ is modified; checkpoints land in results/190_adv/<member>__<variant>_<hash>/ckpt/<fold>_seed<s>.pt.final.
usage: python scripts/190_adv.py --stage gan|train|gate|eval [--member dfl_44] [--seeds 0,1] [--procs 12]
"""
from __future__ import annotations
import argparse, glob, json, math, os, re, site, sys, time
_us = site.getusersitepackages()                      # python -I drops the user site-packages where torch lives
if _us not in sys.path:
    sys.path.append(_us)
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
MEMBERS = ("dfl_44", "e5fourier_dfl", "e1full_mse", "tl_spo_a0.5")
VARIANTS = {"ctl": {"kind": "ctl"}, "da_l0.1": {"kind": "da", "lam": 0.1}, "da_l1": {"kind": "da", "lam": 1.0},
            "at_e0.1": {"kind": "at", "eps": 0.1}, "ga_p0.25": {"kind": "ga", "p": 0.25}, "ga_p0.5": {"kind": "ga", "p": 0.5}}
GATE_VARIANTS = {"ctl_rep": {"kind": "ctl", "rep": 1}, "da_l0": {"kind": "da", "lam": 0.0}, "ga_p0": {"kind": "ga", "p": 0.0}, "at_e0": {"kind": "at", "eps": 0.0}}
OUT = ROOT / "results/190_adv"; GAN = OUT / "gan"; FRAME = ROOT / "results/190_frame"
REV_TRAIN, REV_TEST = (3, 4, 5, 6, 7, 8, 9), (0, 1, 2)
SMOKE = False
GAN_CFG = {"z": 16, "hidden": 128, "n_critic": 5, "gp": 10.0, "lr": 1e-4, "betas": (0.5, 0.9), "steps": 3000, "batch": 64}


def member_cfg(name):
    hits = [p for p in glob.glob(str(ROOT / "results/100_forward" / f"{name}_*" / "config.json")) if re.search(rf"/{re.escape(name)}_[0-9a-f]{{8}}/config\.json$", p)]
    assert len(hits) == 1, (name, hits)
    return json.load(open(hits[0]))


def all_folds():
    from bess.data import cv_folds, split
    sp = split(); devb = sp["dev_blocks"]; hold = set(np.concatenate(sp["holdout_blocks"]).tolist())
    out = [(np.asarray(tr), np.asarray(te), f"dev_fold_{i}") for i, (tr, te) in enumerate(cv_folds())]
    out.append((np.concatenate([np.asarray(devb[k]) for k in REV_TRAIN]), np.concatenate([np.asarray(devb[k]) for k in REV_TEST]), "rev"))
    for tr, te, _ in out:
        assert not (set(tr.tolist()) | set(te.tolist())) & hold, "GH: hold-out days must not appear"
        assert not set(tr.tolist()) & set(te.tolist())
    return out, devb


# ----------------------------------------------------------------------------- GAN (conditional WGAN-GP)
def gan_tensors(market, days, norm):
    """cond (n, 72 + cal) = yesterday's [forecast, load, price] + calendar vector; target (n, 48) = today's forecast + today's price (normalised)."""
    from bess.features import build_dataset
    X = build_dataset(market, days, 2, norm)
    cond = np.concatenate([X["hist"][:, 0].reshape(len(days), -1), X["cal"]], 1).astype(np.float32)
    tgt = np.concatenate([X["today"][:, :, 0], X["y"][:, 0]], 1).astype(np.float32)
    return cond, tgt


def make_G(cd, torch):
    nn = torch.nn; h = GAN_CFG["hidden"]
    return nn.Sequential(nn.Linear(GAN_CFG["z"] + cd, h), nn.LeakyReLU(0.2), nn.Linear(h, h), nn.LeakyReLU(0.2), nn.Linear(h, 48))


def train_gan(cond, tgt, seed, dev):
    import torch
    nn = torch.nn; h = GAN_CFG["hidden"]; torch.manual_seed(seed * 31 + 11)
    c = torch.as_tensor(cond, device=dev); x = torch.as_tensor(tgt, device=dev); n, cd = c.shape
    G = make_G(cd, torch).to(dev)
    D = nn.Sequential(nn.Linear(cd + 48, h), nn.LeakyReLU(0.2), nn.Linear(h, h), nn.LeakyReLU(0.2), nn.Linear(h, 1)).to(dev)
    og = torch.optim.Adam(G.parameters(), lr=GAN_CFG["lr"], betas=GAN_CFG["betas"]); od = torch.optim.Adam(D.parameters(), lr=GAN_CFG["lr"], betas=GAN_CFG["betas"])
    bs = min(GAN_CFG["batch"], n); hist = []
    for step in range(GAN_CFG["steps"]):
        for _ in range(GAN_CFG["n_critic"]):
            i = torch.randint(0, n, (bs,), device=dev); cb, xb = c[i], x[i]
            with torch.no_grad():
                fk = G(torch.cat([torch.randn(bs, GAN_CFG["z"], device=dev), cb], 1))
            e = torch.rand(bs, 1, device=dev); xh = (e * xb + (1 - e) * fk).requires_grad_(True)
            gr, = torch.autograd.grad(D(torch.cat([cb, xh], 1)).sum(), xh, create_graph=True)
            ld = D(torch.cat([cb, fk], 1)).mean() - D(torch.cat([cb, xb], 1)).mean() + GAN_CFG["gp"] * ((gr.norm(dim=1) - 1) ** 2).mean()
            od.zero_grad(set_to_none=True); ld.backward(); od.step()
        i = torch.randint(0, n, (bs,), device=dev); cb = c[i]
        lg = -D(torch.cat([cb, G(torch.cat([torch.randn(bs, GAN_CFG["z"], device=dev), cb], 1))], 1)).mean()
        og.zero_grad(set_to_none=True); lg.backward(); og.step()
        if step % 250 == 0 or step == GAN_CFG["steps"] - 1:
            hist.append((step, float(ld), float(lg)))
    assert all(math.isfinite(v) for _, a, b in hist for v in (a, b)), "non-finite GAN loss"
    return G.eval(), hist


def sample_G(G, cond, seed, dev):
    import torch
    g = torch.Generator(device="cpu"); g.manual_seed(seed)
    c = torch.as_tensor(cond, device=dev)
    with torch.no_grad():
        return G(torch.cat([torch.randn(len(c), GAN_CFG["z"], generator=g).to(dev), c], 1)).cpu().numpy()


def clf_feats(x):
    p = x[:, 24:]
    return np.c_[x, p.max(1) - p.min(1), p.mean(1)]


def cv_auc(a, b, seed=0):
    """AUC of a standardised logistic regression separating rows of a (label 1) from rows of b (label 0), 4-fold stratified CV."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X = np.r_[clf_feats(a), clf_feats(b)]; y = np.r_[np.ones(len(a)), np.zeros(len(b))]; s = np.zeros(len(y))
    for tr, te in StratifiedKFold(4, shuffle=True, random_state=seed).split(X, y):
        s[te] = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return float(roc_auc_score(y, s))


def nn_dist(a, ref):
    return np.sqrt(((a[:, None, :] - ref[None, :, :]) ** 2).sum(-1)).min(1)


def stage_gan(seeds, device):
    import torch
    from bess.data import load_market
    from bess.features import fit_norm
    dev = torch.device(device); mk = load_market(); folds, _ = all_folds(); GAN.mkdir(parents=True, exist_ok=True); real = {}
    for tr, te, fname in folds:
        norm = fit_norm(mk, tr); ctr, xtr = gan_tensors(mk, tr, norm)
        for s in seeds:
            t0 = time.time(); G, hist = train_gan(ctr, xtr, s, dev)
            tmp = GAN / f"{fname}_seed{s}.pt.tmp"; torch.save({"state": G.state_dict(), "cd": ctr.shape[1], "hist": hist, "cfg": GAN_CFG}, tmp); os.replace(tmp, GAN / f"{fname}_seed{s}.pt")
            print(f"[gan] {fname} seed{s} critic {hist[-1][1]:+.3f} gen {hist[-1][2]:+.3f} ({time.time() - t0:.0f}s)", flush=True)
            if s == seeds[0] and fname.startswith("dev_fold"):
                cte, xte = gan_tensors(mk, te, norm); rng = np.random.default_rng(190)
                fk_te = sample_G(G, cte, 1000 + s, dev); fk_tr = sample_G(G, ctr, 2000 + s, dev); sub = rng.choice(len(xtr), len(xte), replace=False)
                sp = lambda x: x[:, 24:].max(1) - x[:, 24:].min(1)
                real[fname] = {"auc_fake": cv_auc(xte, fk_te), "auc_season": cv_auc(xte, xtr[sub]), "auc_train": cv_auc(xtr, fk_tr),
                               "nn_fake_to_train_median": float(np.median(nn_dist(fk_te, xtr))), "nn_heldout_to_train_median": float(np.median(nn_dist(xte, xtr))),
                               "nn_trainfake_to_train_median": float(np.median(nn_dist(fk_tr, xtr))),
                               "spread_real_mean_sd": [float(sp(xte).mean()), float(sp(xte).std())], "spread_fake_mean_sd": [float(sp(fk_te).mean()), float(sp(fk_te).std())],
                               "spread_trainreal_mean_sd": [float(sp(xtr).mean()), float(sp(xtr).std())], "spread_trainfake_mean_sd": [float(sp(fk_tr).mean()), float(sp(fk_tr).std())],
                               "profile_rmse_fake_vs_real": float(np.sqrt(((fk_te.mean(0) - xte.mean(0)) ** 2).mean())),
                               "profile_rmse_trainreal_vs_real": float(np.sqrt(((xtr.mean(0) - xte.mean(0)) ** 2).mean()))}
                print(f"[gan] {fname} realism " + " ".join(f"{k}={v:.3f}" for k, v in real[fname].items() if isinstance(v, float)), flush=True)
    (GAN / "realism.json").write_text(json.dumps(real, indent=1)); (GAN / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))


# ----------------------------------------------------------------------------- loss wrappers
def make_adv_loss(adv, cfg, base, market, train_days, seed, dev, devb, fname, diag):
    """Returns loss_fn(model, xb, yb, mb, idx, cfg, X) for bess.train.train_forecaster. base = the member's own DFL loss or None (point loss)."""
    import torch
    from bess.train import point_loss
    kind = adv["kind"]; tc = list(cfg.get("today_channels") or []); fca = 1 + tc.index("fca") if "fca" in tc else None

    def task(model, xb, yb, mb, idx, cfg_, X):
        return point_loss(model(xb), yb, mb, cfg_) if base is None else base(model, xb, yb, mb, idx, cfg_, X)

    def shift_today(today, delta):                          # delta (B,24) added to the forecast channel (and fca, which is forecast minus a history term)
        t = today.clone(); t[:, :, 0] = t[:, :, 0] + delta
        if fca is not None:
            t[:, :, fca] = t[:, :, fca] + delta
        return t

    if kind == "ctl":
        return task
    if kind == "at":
        eps = float(adv["eps"])
        if eps == 0.0:
            return task

        def loss_at(model, xb, yb, mb, idx, cfg_, X):
            today = xb["today"].clone().requires_grad_(True)
            lc = task(model, {**xb, "today": today}, yb, mb, idx, cfg_, X)
            g, = torch.autograd.grad(lc, today, retain_graph=True)
            adv_today = shift_today(xb["today"], eps * torch.sign(g[:, :, 0])).detach()
            return 0.5 * lc + 0.5 * task(model, {**xb, "today": adv_today}, yb, mb, idx, cfg_, X)
        return loss_at
    if kind == "ga":
        p = float(adv["p"])
        if p == 0.0:
            return task
        path = GAN / f"{fname}_seed{seed}.pt"; t0 = time.time()
        while not path.exists():                            # the gan stage runs as its own job; fail loudly rather than train without it
            if time.time() - t0 > 3 * 3600:
                raise FileNotFoundError(path)
            time.sleep(20)
        ck = torch.load(path, map_location="cpu", weights_only=False); st = torch.get_rng_state()
        G = make_G(ck["cd"], torch); G.load_state_dict(ck["state"]); G = G.to(dev).eval(); torch.set_rng_state(st)
        for q in G.parameters():
            q.requires_grad_(False)
        gen = torch.Generator(device="cpu"); gen.manual_seed(seed * 104729 + 7)

        def loss_ga(model, xb, yb, mb, idx, cfg_, X):
            B = len(yb); cond = torch.cat([xb["hist"][:, 0].reshape(B, -1), xb["cal"]], 1)
            fake = G(torch.cat([torch.randn(B, GAN_CFG["z"], generator=gen).to(dev), cond], 1))
            m = (torch.rand(B, generator=gen) < p).to(dev).float()[:, None]
            today = shift_today(xb["today"], m * (fake[:, :24] - xb["today"][:, :, 0])); y2 = yb.clone(); y2[:, 0] = m * fake[:, 24:] + (1 - m) * yb[:, 0]
            diag["ga_frac"] = diag.get("ga_frac", 0.0) * 0.99 + 0.01 * float(m.mean())
            return task(model, {**xb, "today": today}, y2, mb, idx, cfg_, X)
        return loss_ga
    assert kind == "da", kind
    lam = float(adv["lam"]); blk = {}
    for k, days in enumerate(devb):
        for d in np.asarray(days):
            blk[int(d)] = k
    ids = sorted({blk[int(d)] for d in train_days}); dom_np = np.asarray([ids.index(blk[int(d)]) for d in train_days])
    dom = torch.as_tensor(dom_np, device=dev); nd = len(ids)
    N = len(train_days); bs = min(cfg.get("batch", 32), N); total = cfg.get("epochs", 200) * math.ceil(N / bs)
    S = {"step": 0, "D": None, "opt": None, "hook": None, "box": {}, "acc": []}

    def loss_da(model, xb, yb, mb, idx, cfg_, X):
        if S["D"] is None:
            st = torch.get_rng_state(); d = model.out.in_features                 # building D must not move the model's random stream
            g = torch.Generator(device="cpu"); g.manual_seed(seed * 7907 + 3)
            D = torch.nn.Sequential(torch.nn.Linear(d, 64), torch.nn.ReLU(), torch.nn.Linear(64, nd))
            with torch.no_grad():
                for q in D.parameters():
                    q.copy_(torch.randn(q.shape, generator=g) * (0.5 / math.sqrt(q.shape[-1])) if q.dim() > 1 else torch.zeros(q.shape))
            torch.set_rng_state(st); S["D"] = D.to(dev); S["opt"] = torch.optim.Adam(S["D"].parameters(), lr=1e-3)
            S["hook"] = model.out.register_forward_hook(lambda mod, inp, out: S["box"].__setitem__("z", inp[0]))
        lt = task(model, xb, yb, mb, idx, cfg_, X)
        z = S["box"]["z"]; f = z.reshape(len(yb), -1, z.shape[-1]).mean(1); t = dom[idx]
        ld = torch.nn.functional.cross_entropy(S["D"](f.detach()), t)
        S["opt"].zero_grad(set_to_none=True); ld.backward(); S["opt"].step()
        lam_t = lam * min(1.0, S["step"] / (0.3 * total)); S["step"] += 1
        if S["step"] > total - math.ceil(N / bs):
            with torch.no_grad():
                S["acc"].append(float((S["D"](f.detach()).argmax(1) == t).float().mean()))
            diag["da_disc_acc_last_epoch"] = float(np.mean(S["acc"])); diag["da_chance"] = 1.0 / nd
        if lam_t == 0.0:
            return lt
        return lt - lam_t * torch.nn.functional.cross_entropy(S["D"](f), t)
    return loss_da


def make_runner(member, vname, adv, seeds, device, folds, devb):
    import torch
    from bess.cv import Runner
    from bess.dfl import make_dfl_loss
    from bess.features import fit_norm
    from bess.train import predict_obs, train_forecaster

    class AdvRunner(Runner):
        def fit(self, train_days, seed, ckpt, fname):
            cfg = self.cfg; dev = torch.device(self.device); diag = {}
            base = make_dfl_loss({**cfg, "seed": seed}, fit_norm(self.market, train_days), dev) if str(cfg.get("loss", "")).startswith("dfl:") else None
            loss_fn = make_adv_loss(cfg["adv"], cfg, base, self.market, train_days, seed, dev, devb, fname, diag)
            model, norm, info = train_forecaster(cfg, self.market, train_days, self.device, seed, None, loss_fn=loss_fn)   # ckpt=None: no resume (D/G state is not checkpointed)
            for h in list(model.out._forward_hooks):
                del model.out._forward_hooks[h]
            Path(ckpt).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state": model.state_dict(), "norm": norm, "cfg": cfg}, str(ckpt) + ".final")
            (self.dir / f"{fname}_seed{seed}_diag.json").write_text(json.dumps({**diag, "train_time_s": info["train_time_s"], "final_loss": info["train_loss"][-1]}))
            return (lambda obs: predict_obs(model, norm, cfg, obs)), info

    cfg = {**member_cfg(member), "name": f"{member}__{vname}", "adv": adv}
    if SMOKE:
        cfg["epochs"] = 3
    r = AdvRunner(OUT.name, cfg, seeds, device, mode="dev")
    r.folds = folds
    return r


def stage_train(member, seeds, device, variants, folds_sel=None, tag="train"):
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    folds, devb = all_folds()
    if folds_sel:
        folds = [f for f in folds if f[2] in folds_sel]
    if SMOKE:
        folds = [(tr, te[:3], f) for tr, te, f in folds]
    t0 = time.time()
    for vname, adv in variants.items():
        r = make_runner(member, vname, adv, seeds, device, folds, devb); r.run()
        print(f"[190_adv/{member}] {vname} done ({time.time() - t0:.0f}s)", flush=True)
    (OUT / f"DONE_{tag}_{member}").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))


# ----------------------------------------------------------------------------- CPU evaluation
_G = {}


def _dirs(v):
    return {"cbest": {"lossless": f"190_adv/dfl_44__{v}", "lossy": f"190_adv/dfl_44__{v}"},
            "ebest": {"lossless": f"190_adv/e5fourier_dfl__{v}", "lossy": f"190_adv/e1full_mse__{v}"}, "tlspo": {"lossy": f"190_adv/tl_spo_a0.5__{v}"}}


def eval_cell(task):
    import torch
    torch.set_num_threads(1)
    import bess.combo as C
    from bess.data import load_market
    from lib150 import DEV_DIRS, blend_fns, day0, incumbent_specs, oracle_daily, rdir, rollout
    from lib190 import SETS_DIRS
    v, fname, b, seeds = task
    if "mk" not in _G:
        _G["mk"] = load_market(); _G["folds"] = {f: te for _, te, f in all_folds()[0]}; _G["specs"] = {x: incumbent_specs()[x]["spec"] for x in ("lossless", "lossy")}
    mk = _G["mk"]; days = _G["folds"][fname]; spec = _G["specs"][b]; t0 = time.time()
    dirs = (DEV_DIRS if fname != "rev" else SETS_DIRS) if v == "stored" else _dirs(v)
    aliases = [p["name"] for p in spec["parts"] if p["type"] == "member"]
    members = {a: C.load_members(rdir(dirs[a][b]), fname, seeds) for a in aliases}
    fn = blend_fns(spec, members, b)[0]; tot, daily = rollout(mk, days, b, lambda o: day0(fn, o))
    out = {"variant": v, "fold": fname, "battery": b, "seeds": list(seeds), "total": float(tot), "daily": [float(x) for x in daily], "time_s": time.time() - t0}
    if v == "ctl" and len(seeds) == 2:
        out["oracle_daily"] = float(oracle_daily(mk, days, b))
    return out


def stage_eval(procs):
    from multiprocessing import Pool
    fnames = [f"dev_fold_{i}" for i in range(10)] + ["rev"]
    tasks = [(v, f, b, s) for v in VARIANTS for f in fnames for b in ("lossless", "lossy") for s in ((0, 1), (0,), (1,))]
    tasks += [("stored", f, b, (0, 1)) for f in fnames for b in ("lossless", "lossy")]
    with Pool(procs) as pool:
        res = pool.map(eval_cell, tasks, chunksize=1)
    gate = {}
    for v in GATE_VARIANTS:
        pick = lambda name: [q for q in glob.glob(str(OUT / f"e1full_mse__{name}_*" / "dev_fold_0_seed0_pred.npy")) if re.search(rf"/e1full_mse__{re.escape(name)}_[0-9a-f]{{8}}/", q)]
        d, c = pick(v), pick("ctl"); assert len(d) == 1 and len(c) == 1, (v, d, c)      # exact directory: "ctl_*" alone would also match ctl_rep
        gate[v] = float(np.abs(np.load(d[0]) - np.load(c[0])).max())
    diags = {}
    for p in glob.glob(str(OUT / "*__*" / "*_diag.json")):
        diags[f"{Path(p).parent.name}/{Path(p).name}"] = json.load(open(p))
    FRAME.mkdir(parents=True, exist_ok=True)
    (FRAME / "raw_adv.json").write_text(json.dumps({"cells": res, "gate_inert_max_abs": gate, "diag": diags,
                                                     "realism": json.load(open(GAN / "realism.json")) if (GAN / "realism.json").exists() else None}))
    print("written raw_adv.json", len(res), flush=True)


Y_DEV = {"lossless": 110.8, "lossy": 100.0}; GA0_TOL = Y_DEV; GA1_FLOOR = 1e-4


def verdict(d, y, same_sign):
    return ("高於對照" if same_sign else "值得補種子") if d > 2 * y else "值得補種子" if d > y else "低於對照" if d < -y else "無差異"


def stage_score():
    """Gates GA0 / GA1 / G2, dev and REV deltas against the paired control, GAN realism and discriminator diagnostics -> table_adv.json."""
    R = json.load(open(FRAME / "raw_adv.json")); main_t = json.load(open(FRAME / "table.json")); T = {"gates": {}, "dev": {}, "rev": {}, "realism": {}, "da_diag": {}}
    cell = {(c["variant"], c["fold"], c["battery"], tuple(c["seeds"])): c for c in R["cells"]}; dev = [f"dev_fold_{i}" for i in range(10)]
    g = R["gate_inert_max_abs"]; floor = max(g["ctl_rep"], GA1_FLOOR)
    T["gates"]["GA1"] = {"nondeterminism_floor": g["ctl_rep"], "inert_max_abs": {k: g[k] for k in ("da_l0", "ga_p0", "at_e0")}, "pass": {k: bool(g[k] <= floor) for k in ("da_l0", "ga_p0", "at_e0")}}
    for b in ("lossless", "lossy"):
        tot = lambda v, s, folds: sum(cell[(v, f, b, s)]["total"] for f in folds)
        ga0 = tot("ctl", (0, 1), dev) - tot("stored", (0, 1), dev)
        T["gates"][f"GA0|{b}"] = {"ctl_minus_stored_dev": ga0, "tol": GA0_TOL[b], "pass": bool(abs(ga0) <= GA0_TOL[b]), "ctl_minus_stored_rev": tot("ctl", (0, 1), ["rev"]) - tot("stored", (0, 1), ["rev"]),
                                  "per_fold": [cell[("ctl", f, b, (0, 1))]["total"] - cell[("stored", f, b, (0, 1))]["total"] for f in dev]}
        T["gates"][f"G2|{b}"] = bool(all(cell[(v, f, b, (0, 1))]["total"] <= cell[("ctl", f, b, (0, 1))]["oracle_daily"] + 1e-6 for v in VARIANTS for f in dev + ["rev"]))
        S = main_t["S"][f"REV|{b}"]
        for v in VARIANTS:
            if v == "ctl":
                continue
            d = {s: tot(v, s, dev) - tot("ctl", s, dev) for s in ((0, 1), (0,), (1,))}; ya = max(Y_DEV[b], abs(d[(0,)] - d[(1,)]))
            pf = [cell[(v, f, b, (0, 1))]["total"] - cell[("ctl", f, b, (0, 1))]["total"] for f in dev]
            T["dev"][f"{b}|{v}"] = {"delta": d[(0, 1)], "delta_seed0": d[(0,)], "delta_seed1": d[(1,)], "Y_A": ya, "verdict": verdict(d[(0, 1)], ya, d[(0,)] > 0 and d[(1,)] > 0),
                                    "per_fold": pf, "delta_without_fold0": float(sum(pf[1:])), "pos": int(sum(x > 0 for x in pf))}
            r = {s: tot(v, s, ["rev"]) - tot("ctl", s, ["rev"]) for s in ((0, 1), (0,), (1,))}; ys = max(S["Y_S"], abs(r[(0,)] - r[(1,)])); det = bool(S["C"] >= 2 * S["Y_S"])
            T["rev"][f"{b}|{v}"] = {"delta": r[(0, 1)], "delta_seed0": r[(0,)], "delta_seed1": r[(1,)], "Y": ys, "C_REV": S["C"], "shift_detectable": det,
                                    "verdict": verdict(r[(0, 1)], ys, r[(0,)] > 0 and r[(1,)] > 0) if det else "無法判定", "recovery": (r[(0, 1)] / S["C"]) if det else None}
    rl = R["realism"]; keys = [k for k in next(iter(rl.values())) if isinstance(next(iter(rl.values()))[k], float)]
    T["realism"] = {k: {"mean": float(np.mean([rl[f][k] for f in rl])), "per_fold": [rl[f][k] for f in sorted(rl)]} for k in keys}
    T["realism"]["auc_fake_minus_season"] = T["realism"]["auc_fake"]["mean"] - T["realism"]["auc_season"]["mean"]
    T["realism"]["nn_ratio_fake_over_heldout"] = T["realism"]["nn_fake_to_train_median"]["mean"] / T["realism"]["nn_heldout_to_train_median"]["mean"]
    for k in ("spread_real_mean_sd", "spread_fake_mean_sd", "spread_trainreal_mean_sd", "spread_trainfake_mean_sd"):
        T["realism"][k] = [float(x) for x in np.mean([rl[f][k] for f in rl], 0)]
    acc = {}
    for k, v in R["diag"].items():
        if "da_disc_acc_last_epoch" in v:
            acc.setdefault(k.split("/")[0].rsplit("_", 1)[0], []).append((v["da_disc_acc_last_epoch"], v["da_chance"]))
    T["da_diag"] = {k: {"disc_acc_mean": float(np.mean([a for a, _ in v])), "chance_mean": float(np.mean([c for _, c in v])), "n": len(v)} for k, v in sorted(acc.items())}
    (FRAME / "table_adv.json").write_text(json.dumps(T, indent=1, ensure_ascii=False))
    print("gates", json.dumps(T["gates"])[:900])
    for k, v in T["dev"].items():
        r = T["rev"][k]; print(f"{k:22s} dev {v['delta']:+6.0f} (s0 {v['delta_seed0']:+5.0f} s1 {v['delta_seed1']:+5.0f} Y_A {v['Y_A']:.0f}) {v['verdict']} pos {v['pos']}/10 no-fold0 {v['delta_without_fold0']:+5.0f} | REV {r['delta']:+5.0f} (s0 {r['delta_seed0']:+4.0f} s1 {r['delta_seed1']:+4.0f}) {r['verdict']}")
    print("realism", {k: (round(v["mean"], 3) if isinstance(v, dict) else v) for k, v in T["realism"].items()})
    print("da", T["da_diag"])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--stage", required=True, choices=("gan", "train", "gate", "eval", "score"))
    ap.add_argument("--member", choices=MEMBERS); ap.add_argument("--seeds", default="0,1"); ap.add_argument("--device", default="cuda"); ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--smoke", action="store_true"); a = ap.parse_args(); seeds = [int(s) for s in a.seeds.split(",")]
    if a.smoke:                                             # tiny end-to-end pass in a scratch experiment directory; never used for results
        global OUT, GAN, SMOKE
        OUT = ROOT / "results/190_adv_smoke"; GAN = OUT / "gan"; GAN_CFG["steps"] = 30; SMOKE = True
    if a.stage == "gan":
        stage_gan(seeds, a.device)
    elif a.stage == "train":
        stage_train(a.member, seeds, a.device, VARIANTS, folds_sel=("dev_fold_0",) if a.smoke else None)
    elif a.stage == "gate":
        stage_train("e1full_mse", [0], a.device, GATE_VARIANTS, folds_sel=("dev_fold_0",), tag="gate")
    elif a.stage == "eval":
        stage_eval(a.procs)
    else:
        stage_score()


if __name__ == "__main__":
    main()
