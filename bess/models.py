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


class TokenTransformer(nn.Module):
    """Hour tokens for today (forecast only) and for k history days (fc, load, price).

    head: 'today_linear' (teammate's), 'decoder' (learned hour queries, cross-attention),
          'flat_mlp' (flatten all encoder tokens -> MLP).
    """
    def __init__(self, hist_days, d_model=64, nhead=4, layers=2, dec_layers=1, dropout=0.1,
                 head="decoder", horizon=1, n_out=1, include_state=False, ff_mult=2):
        super().__init__()
        self.k, self.d, self.head_type = hist_days, d_model, head
        self.horizon, self.n_out, self.include_state = horizon, n_out, include_state
        self.hist_proj = nn.Linear(3, d_model)
        self.today_proj = nn.Linear(1, d_model)
        ctx_dim = CAL_DIM + 50 + (2 if include_state else 0)
        self.ctx_proj = nn.Linear(ctx_dim, d_model)
        self.hour_emb = nn.Parameter(torch.randn(24, d_model) * 0.02)
        self.day_emb = nn.Parameter(torch.randn(hist_days + 1, d_model) * 0.02)   # 0 = today
        self.type_emb = nn.Parameter(torch.zeros(2, d_model))
        enc = nn.TransformerEncoderLayer(d_model, nhead, ff_mult * d_model, dropout, batch_first=True,
                                         norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(enc, layers, norm=nn.LayerNorm(d_model), enable_nested_tensor=False)
        n_tok = 24 * (hist_days + 1) + 1
        if head == "today_linear":
            self.out = nn.Linear(d_model, horizon * n_out)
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

    def forward(self, x):
        B = x["today"].shape[0]
        today = self.today_proj(x["today"]) + self.hour_emb + self.day_emb[0] + self.type_emb[0]   # (B,24,d)
        hist = self.hist_proj(x["hist"])                                                           # (B,k,24,d)
        hist = hist + self.hour_emb[None, None] + self.day_emb[1:, None, :] + self.type_emb[1]
        parts = [x["cal"], x["extra"]] + ([x["soc"], x["days_remaining"]] if self.include_state else [])
        ctx = self.ctx_proj(torch.cat(parts, 1)).unsqueeze(1)                                      # (B,1,d)
        tokens = torch.cat([ctx, today, hist.flatten(1, 2)], 1)
        h = self.encoder(tokens)
        if self.head_type == "today_linear":
            out = self.out(h[:, 1:25])                           # (B,24,H*n_out)
            return out.view(B, 24, self.horizon, self.n_out).permute(0, 2, 1, 3)
        if self.head_type == "decoder":
            q = self.query.unsqueeze(0).expand(B, -1, -1)
            z = self.decoder(q, h)
            return self.out(z).view(B, self.horizon, 24, self.n_out)
        return self.out(h.flatten(1)).view(B, self.horizon, 24, self.n_out)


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
                                H, n_out, include_state, cfg.get("ff_mult", 2))
    raise ValueError(kind)
