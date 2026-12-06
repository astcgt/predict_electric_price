"""Forecasting architectures: MLP, token Transformer with pluggable heads, N-BEATSx-lite."""
from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as F

from .features import CAL_DIM


def mlp(in_dim, hidden, layers, out_dim, dropout=0.0, act=nn.GELU):
    mods, d = [], in_dim
    for _ in range(layers):
        mods += [nn.Linear(d, hidden), act(), nn.Dropout(dropout)]
        d = hidden
    mods.append(nn.Linear(d, out_dim))
    return nn.Sequential(*mods)


def flat_dim(hist_days, include_state=False):
    return 24 + hist_days * 72 + CAL_DIM + 50 + (2 if include_state else 0)


def flatten_batch(x, include_state=False):
    parts = [x["today"].flatten(1), x["hist"].flatten(1), x["cal"], x["extra"]]
    if include_state:
        parts += [x["soc"], x["days_remaining"]]
    return torch.cat(parts, 1)


class MLPForecaster(nn.Module):
    def __init__(self, hist_days, hidden=256, layers=2, dropout=0.1, horizon=1, n_out=1,
                 include_state=False):
        super().__init__()
        self.include_state = include_state
        self.horizon, self.n_out = horizon, n_out
        self.net = mlp(flat_dim(hist_days, include_state), hidden, layers, horizon * 24 * n_out, dropout)

    def forward(self, x):
        return self.net(flatten_batch(x, self.include_state)).view(-1, self.horizon, 24, self.n_out)


class NBeatsXLite(nn.Module):
    """Residual MLP stack (N-BEATS style generic blocks) on the flattened inputs."""
    def __init__(self, hist_days, hidden=256, blocks=3, layers=2, dropout=0.1, horizon=1, n_out=1,
                 include_state=False):
        super().__init__()
        self.include_state = include_state
        self.horizon, self.n_out = horizon, n_out
        d = flat_dim(hist_days, include_state)
        self.blocks = nn.ModuleList()
        for _ in range(blocks):
            trunk = mlp(d, hidden, layers, hidden, dropout)
            self.blocks.append(nn.ModuleDict({"trunk": trunk, "back": nn.Linear(hidden, d),
                                              "fore": nn.Linear(hidden, horizon * 24 * n_out)}))

    def forward(self, x):
        r = flatten_batch(x, self.include_state)
        out = 0
        for b in self.blocks:
            h = F.gelu(b["trunk"](r))
            r = r - b["back"](h)
            out = out + b["fore"](h)
        return out.view(-1, self.horizon, 24, self.n_out)


class MoEFFN(nn.Module):
    """090-D1: sparsely gated mixture-of-experts feed-forward (top-k softmax gate, Switch-style load-balance aux loss)."""
    def __init__(self, d, ff, n_experts=4, top_k=2, dropout=0.0):
        super().__init__()
        self.gate = nn.Linear(d, n_experts)
        self.experts = nn.ModuleList([nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff, d)) for _ in range(n_experts)])
        self.top_k = top_k
        self.aux = None

    def forward(self, x):
        B, T, d = x.shape
        xf = x.reshape(-1, d)
        probs = self.gate(xf).softmax(-1)                                     # (N,E)
        topv, topi = probs.topk(self.top_k, -1)
        topv = topv / topv.sum(-1, keepdim=True)
        out = torch.zeros_like(xf)
        for e, expert in enumerate(self.experts):
            m = topi == e                                                     # (N,k)
            rows = m.any(-1).nonzero(as_tuple=True)[0]
            if len(rows):
                w = (topv * m).sum(-1)[rows][:, None]
                out[rows] = out[rows] + w * expert(xf[rows])
        E = len(self.experts)
        frac = torch.zeros(E, device=x.device).index_add_(0, topi[:, 0], torch.ones(len(topi), device=x.device)) / len(topi)
        self.aux = E * (frac * probs.mean(0)).sum()
        return out.reshape(B, T, d)


class PreNormBlock(nn.Module):
    def __init__(self, d, nhead, ffn, dropout):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, nhead, dropout=dropout, batch_first=True)
        self.ffn, self.drop = ffn, nn.Dropout(dropout)

    def forward(self, x):
        h = self.n1(x)
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.drop(a)
        return x + self.drop(self.ffn(self.n2(x)))


class TokenTransformer(nn.Module):
    """Hour tokens for today (forecast + optional per-hour baseline channels) and for k history days (fc, load, price).

    head: 'today_linear' (teammate's), 'decoder' (learned hour queries, cross-attention),
          'flat_mlp' (flatten all encoder tokens -> MLP).
    090 options (all off by default, so older checkpoints load and reproduce): n_today (input channels of the today
    token), cal_emb (learned month/weekday/holiday embeddings added to every token), revin (per-sample standardisation
    of the price history, stats fed to the context token, output de-standardised), patch (p-hour patch tokens,
    today_linear head only), fourier_hour (sin/cos hour features added to hour tokens), ff='moe' (MoEFFN).
    """
    def __init__(self, hist_days, d_model=64, nhead=4, layers=2, dec_layers=1, dropout=0.1,
                 head="decoder", horizon=1, n_out=1, include_state=False, ff_mult=2, n_today=1, cal_emb=False,
                 revin=False, patch=1, fourier_hour=False, ff="dense", n_experts=4, top_k=2, revin_kind=None):
        super().__init__()
        self.register_buffer("revin_kind", torch.as_tensor(revin_kind if revin_kind is not None else [0] * n_today, dtype=torch.long), persistent=False)
        self.k, self.d, self.head_type = hist_days, d_model, head
        self.horizon, self.n_out, self.include_state = horizon, n_out, include_state
        self.n_today, self.cal_emb_on, self.revin, self.patch, self.fourier_on = n_today, cal_emb, revin, patch, fourier_hour
        assert 24 % patch == 0 and (patch == 1 or head == "today_linear")
        self.T = 24 // patch
        self.hist_proj = nn.Linear(3 * patch, d_model)
        self.today_proj = nn.Linear(n_today * patch, d_model)
        ctx_dim = CAL_DIM + 50 + (2 if include_state else 0) + (2 if revin else 0)
        self.ctx_proj = nn.Linear(ctx_dim, d_model)
        self.hour_emb = nn.Parameter(torch.randn(self.T, d_model) * 0.02)
        self.day_emb = nn.Parameter(torch.randn(hist_days + 1, d_model) * 0.02)   # 0 = today
        self.type_emb = nn.Parameter(torch.zeros(2, d_model))
        if cal_emb:
            self.month_emb, self.dow_emb, self.hol_emb = nn.Embedding(12, d_model), nn.Embedding(7, d_model), nn.Embedding(2, d_model)
            for e in (self.month_emb, self.dow_emb, self.hol_emb):
                nn.init.normal_(e.weight, std=0.02)
        if fourier_hour:
            h = (torch.arange(self.T, dtype=torch.float32) + 0.5) * patch / 24.0 * 2 * math.pi
            self.register_buffer("fourier", torch.stack([torch.sin(h), torch.cos(h), torch.sin(2 * h), torch.cos(2 * h)], 1), persistent=False)
            self.fourier_proj = nn.Linear(4, d_model)
        if ff == "moe":
            self.encoder = nn.Sequential(*[PreNormBlock(d_model, nhead, MoEFFN(d_model, ff_mult * d_model, n_experts, top_k, dropout), dropout)
                                           for _ in range(layers)], nn.LayerNorm(d_model))
        else:
            enc = nn.TransformerEncoderLayer(d_model, nhead, ff_mult * d_model, dropout, batch_first=True,
                                             norm_first=True, activation="gelu")
            self.encoder = nn.TransformerEncoder(enc, layers, norm=nn.LayerNorm(d_model), enable_nested_tensor=False)
        n_tok = self.T * (hist_days + 1) + 1
        if head == "today_linear":
            self.out = nn.Linear(d_model, patch * horizon * n_out)
        elif head == "decoder":
            self.query = nn.Parameter(torch.randn(horizon * 24, d_model) * 0.02)
            dec = nn.TransformerDecoderLayer(d_model, nhead, ff_mult * d_model, dropout, batch_first=True,
                                             norm_first=True, activation="gelu")
            self.decoder = nn.TransformerDecoder(dec, dec_layers, norm=nn.LayerNorm(d_model))
            self.out = nn.Linear(d_model, n_out)
        elif head == "flat_mlp":
            self.out = mlp(n_tok * d_model, 4 * d_model, 1, horizon * 24 * n_out, dropout)
        else:
            raise ValueError(head)

    def moe_aux_loss(self):
        aux = [m.aux for m in self.modules() if isinstance(m, MoEFFN) and m.aux is not None]
        return sum(aux) / len(aux) if aux else None

    def forward(self, x):
        B = x["today"].shape[0]
        today_in, hist_in = x["today"], x["hist"]                                                  # (B,24,n_today), (B,k,24,3)
        parts = [x["cal"], x["extra"]] + ([x["soc"], x["days_remaining"]] if self.include_state else [])
        if self.revin:
            ph = hist_in[..., 2]
            mu = ph.mean((1, 2), keepdim=True); sd = ph.std((1, 2), keepdim=True) + 1e-3
            hist_in = torch.cat([hist_in[..., :2], ((ph - mu) / sd)[..., None]], -1)
            if today_in.shape[-1] > 1:                                   # price-like baseline channels share the stats
                m3, s3 = mu.reshape(B, 1, 1), sd.reshape(B, 1, 1)
                rk = self.revin_kind                                     # (n_today,) 0 = leave, 1 = shift+scale, 2 = scale only
                today_in = torch.where(rk == 1, (today_in - m3) / s3, torch.where(rk == 2, today_in / s3, today_in))
            parts = parts + [mu.reshape(B, 1), sd.reshape(B, 1)]
        p = self.patch
        today = self.today_proj(today_in.reshape(B, self.T, p * self.n_today)) + self.hour_emb + self.day_emb[0] + self.type_emb[0]
        hist = self.hist_proj(hist_in.reshape(B, self.k, self.T, p * 3))
        hist = hist + self.hour_emb[None, None] + self.day_emb[1:, None, :] + self.type_emb[1]
        if self.fourier_on:
            fe = self.fourier_proj(self.fourier)
            today = today + fe; hist = hist + fe[None, None]
        ctx = self.ctx_proj(torch.cat(parts, 1)).unsqueeze(1)                                      # (B,1,d)
        tokens = torch.cat([ctx, today, hist.flatten(1, 2)], 1)
        if self.cal_emb_on:
            ci = x["cal_idx"]
            tokens = tokens + (self.month_emb(ci[:, 0]) + self.dow_emb(ci[:, 1]) + self.hol_emb(ci[:, 2]))[:, None, :]
        h = self.encoder(tokens)
        if self.head_type == "today_linear":
            out = self.out(h[:, 1:1 + self.T]).reshape(B, 24, self.horizon, self.n_out)      # patch outputs unfold to hours
            out = out.permute(0, 2, 1, 3)
        elif self.head_type == "decoder":
            q = self.query.unsqueeze(0).expand(B, -1, -1)
            z = self.decoder(q, h)
            out = self.out(z).view(B, self.horizon, 24, self.n_out)
        else:
            out = self.out(h.flatten(1)).view(B, self.horizon, 24, self.n_out)
        if self.revin:
            out = out * sd.reshape(B, 1, 1, 1) + mu.reshape(B, 1, 1, 1)
        return out


def zero_init_output(model):
    """Zero the final linear layer so the network starts as the identity on the target shift
    (with target_mode=resid_mean7 this means 'start from the mean7 forecast')."""
    last = None
    for mod in model.modules():
        if isinstance(mod, nn.Linear):
            last = mod
    if isinstance(model, TokenTransformer):
        last = model.out if isinstance(model.out, nn.Linear) else model.out[-1]
    elif isinstance(model, NBeatsXLite):
        for b in model.blocks:
            nn.init.zeros_(b["fore"].weight); nn.init.zeros_(b["fore"].bias)
        return model
    nn.init.zeros_(last.weight); nn.init.zeros_(last.bias)
    return model


def build_model(cfg, include_state=False):
    kind = cfg["model"]
    m = _build(cfg, include_state)
    if cfg.get("zero_init"):
        zero_init_output(m)
    return m


def _build(cfg, include_state=False):
    kind = cfg["model"]
    H, n_out = cfg.get("horizon", 1), cfg.get("n_out", 1)
    k = cfg["hist_days"]
    if kind == "mlp":
        return MLPForecaster(k, cfg.get("hidden", 256), cfg.get("layers", 2), cfg.get("dropout", 0.1), H, n_out, include_state)
    if kind == "nbeats":
        return NBeatsXLite(k, cfg.get("hidden", 256), cfg.get("blocks", 3), cfg.get("layers", 2), cfg.get("dropout", 0.1), H, n_out, include_state)
    if kind == "transformer":
        return TokenTransformer(k, cfg.get("d_model", 64), cfg.get("nhead", 4), cfg.get("layers", 2),
                                cfg.get("dec_layers", 1), cfg.get("dropout", 0.1), cfg.get("head", "decoder"),
                                H, n_out, include_state, cfg.get("ff_mult", 2),
                                n_today=1 + len(cfg.get("today_channels") or []), cal_emb=bool(cfg.get("cal_emb", False)),
                                revin=bool(cfg.get("revin", False)), patch=int(cfg.get("patch", 1)), fourier_hour=bool(cfg.get("fourier_hour", False)),
                                ff=cfg.get("ff", "dense"), n_experts=int(cfg.get("n_experts", 4)), top_k=int(cfg.get("top_k", 2)),
                                revin_kind=[0] + [{"m7": 1, "med7": 1, "y1": 1, "dt": 1, "s7": 2}.get(ch, 0) for ch in (cfg.get("today_channels") or [])])
    raise ValueError(kind)
