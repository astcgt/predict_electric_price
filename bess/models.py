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


# --------------------------------------------------------------------------- 090-I: "time series as image" CNN families
def _ctx(x, include_state):
    parts = [x["cal"], x["extra"]] + ([x["soc"], x["days_remaining"]] if include_state else [])
    return torch.cat(parts, 1)


class HistGridCNN(nn.Module):
    """2D CNN on the history grid 'image': rows = days (yesterday .. k days ago, then today), cols = 24 hours, channels =
    [net-load forecast, realised net load, price, is_today]. Today's row carries only the forecast (load/price = 0, mask = 1).
    Two 3x3 conv layers, then a (k+1)x1 conv collapses the day axis -> per-hour features -> linear head (+ context)."""
    def __init__(self, hist_days, ch=32, dropout=0.1, horizon=1, n_out=1, include_state=False):
        super().__init__()
        self.k, self.include_state, self.horizon, self.n_out = hist_days, include_state, horizon, n_out
        self.conv = nn.Sequential(nn.Conv2d(4, ch, 3, padding=1), nn.GELU(), nn.Conv2d(ch, 2 * ch, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(2 * ch, 2 * ch, (hist_days + 1, 1)), nn.GELU())           # -> (B,2ch,1,24)
        self.ctx = nn.Linear(CAL_DIM + 50 + (2 if include_state else 0), 2 * ch)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Conv1d(2 * ch, 2 * ch, 3, padding=1), nn.GELU(), nn.Conv1d(2 * ch, horizon * n_out, 1))

    def forward(self, x):
        B = x["today"].shape[0]
        hist = x["hist"]                                                                   # (B,k,24,3)
        today = torch.cat([x["today"][:, :, :1], torch.zeros(B, 24, 2, device=hist.device)], -1)[:, None]   # (B,1,24,3)
        img = torch.cat([hist, today], 1)                                                  # (B,k+1,24,3)
        mask = torch.zeros(B, self.k + 1, 24, 1, device=hist.device); mask[:, -1] = 1.0
        img = torch.cat([img, mask], -1).permute(0, 3, 1, 2)                               # (B,4,k+1,24)
        h = self.conv(img).squeeze(2)                                                      # (B,2ch,24)
        h = h + self.ctx(_ctx(x, self.include_state))[:, :, None]
        return self.head(h).permute(0, 2, 1).reshape(B, self.horizon, 24, self.n_out)


def gasf(series):
    """Gramian Angular Summation Field (Wang & Oates 2015). series (B,L) -> (B,L,L): cos(phi_i + phi_j), phi = arccos of the
    series min-max rescaled to [-1,1] within each window."""
    lo, hi = series.min(1, keepdim=True).values, series.max(1, keepdim=True).values
    z = (2 * (series - lo) / (hi - lo).clamp(min=1e-6) - 1).clamp(-1 + 1e-6, 1 - 1e-6)
    phi = torch.arccos(z)
    return torch.cos(phi[:, :, None] + phi[:, None, :])


class GAFCNN(nn.Module):
    """Time series -> images -> CNN: channel 0 = GASF of the last 24k hours of realised prices (chronological), channel 1 =
    GASF of the matching net-load forecasts, channel 2 = GASF of the series [forecasts of the last 24(k-1) h, today's 24 h
    forecast] (same length). Strided convs -> 4x4 pooled features + context -> 24 outputs."""
    def __init__(self, hist_days, ch=16, dropout=0.1, horizon=1, n_out=1, include_state=False):
        super().__init__()
        self.k, self.include_state, self.horizon, self.n_out = hist_days, include_state, horizon, n_out
        self.conv = nn.Sequential(nn.Conv2d(3, ch, 5, stride=2, padding=2), nn.GELU(), nn.Conv2d(ch, 2 * ch, 3, stride=2, padding=1), nn.GELU(),
                                  nn.Conv2d(2 * ch, 4 * ch, 3, stride=2, padding=1), nn.GELU(), nn.AdaptiveAvgPool2d(4))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(4 * ch * 16 + CAL_DIM + 50 + (2 if include_state else 0) + 48, 256), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(256, horizon * 24 * n_out))

    def forward(self, x):
        B = x["today"].shape[0]
        hist = x["hist"].flip(1)                                                           # chronological: k days ago .. yesterday
        price = hist[..., 2].reshape(B, -1); fc = hist[..., 0].reshape(B, -1)
        fc_today = torch.cat([hist[:, 1:, :, 0].reshape(B, -1), x["today"][:, :, 0]], 1)
        img = torch.stack([gasf(price), gasf(fc), gasf(fc_today)], 1)                      # (B,3,24k,24k)
        h = self.conv(img).flatten(1)
        # raw last-day price profile and today's forecast go straight to the head (the image loses absolute level)
        h = torch.cat([h, _ctx(x, self.include_state), x["hist"][:, 0, :, 2], x["today"][:, :, 0]], 1)
        return self.head(h).view(B, self.horizon, 24, self.n_out)


class TCN1D(nn.Module):
    """1D dilated convolution over the hourly sequence [24k past hours (fc, load, price, 0) ; 24 future hours (fc, 0, 0, 1)];
    the last 24 positions are read out as the forecast (control for the 2D 'image' models: convolution without the image)."""
    def __init__(self, hist_days, ch=64, layers=5, dropout=0.1, horizon=1, n_out=1, include_state=False):
        super().__init__()
        self.k, self.include_state, self.horizon, self.n_out = hist_days, include_state, horizon, n_out
        self.inp = nn.Conv1d(4, ch, 1)
        self.blocks = nn.ModuleList([nn.Sequential(nn.Conv1d(ch, ch, 3, padding=2 ** i, dilation=2 ** i), nn.GELU(), nn.Dropout(dropout)) for i in range(layers)])
        self.ctx = nn.Linear(CAL_DIM + 50 + (2 if include_state else 0), ch)
        self.out = nn.Conv1d(ch, horizon * n_out, 1)

    def forward(self, x):
        B = x["today"].shape[0]
        hist = x["hist"].flip(1).reshape(B, -1, 3)                                         # (B,24k,3) chronological
        past = torch.cat([hist, torch.zeros(B, hist.shape[1], 1, device=hist.device)], -1)
        fut = torch.cat([x["today"][:, :, :1], torch.zeros(B, 24, 2, device=hist.device), torch.ones(B, 24, 1, device=hist.device)], -1)
        seq = torch.cat([past, fut], 1).permute(0, 2, 1)                                   # (B,4,24k+24)
        h = self.inp(seq) + self.ctx(_ctx(x, self.include_state))[:, :, None]
        for blk in self.blocks:
            h = h + blk(h)
        return self.out(h[:, :, -24:]).permute(0, 2, 1).reshape(B, self.horizon, 24, self.n_out)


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


class Time2Vec(nn.Module):
    """140-B: Time2Vec (Kazemi et al. 2019): t -> [w0 t + b0, sin(w_i t + b_i)]_{i=1..d-1}, frequencies and phases learned."""
    def __init__(self, d):
        super().__init__()
        self.w = nn.Parameter(torch.randn(d) * 0.1)
        self.b = nn.Parameter(torch.zeros(d))

    def forward(self, t):                                                     # t (...,) float -> (..., d)
        z = t[..., None] * self.w + self.b
        return torch.cat([z[..., :1], torch.sin(z[..., 1:])], -1)


def _rotate_half(x):
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack([-x2, x1], -1).flatten(-2)


class DayRelBlock(nn.Module):
    """140-B pre-norm encoder block whose attention knows the DAY index of every token. mode 'rope': rotary position embedding
    (RoFormer) on q/k with the day index as position; mode 'relday': learned per-head bias b[head, day_q - day_k] (T5 style).
    Hours keep the absolute learned hour_emb added outside (patch tokens lost -1,100..-2,000 in 090-E4)."""
    def __init__(self, d, nhead, ff, dropout, mode, n_rel):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ffn = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(ff, d))
        self.drop, self.h, self.mode, self.n_rel, self.p_drop = nn.Dropout(dropout), nhead, mode, n_rel, dropout
        if mode == "relday":
            self.bias = nn.Parameter(torch.zeros(nhead, 2 * n_rel + 1))
        else:
            dh = d // nhead
            self.register_buffer("inv_freq", 1.0 / (10000 ** (torch.arange(0, dh, 2).float() / dh)), persistent=False)

    def forward(self, x, day):                                                # x (B,T,d), day (T,) long
        B, T, d = x.shape; H = self.h; dh = d // H
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, H, dh).permute(2, 0, 3, 1, 4)        # each (B,H,T,dh)
        if self.mode == "rope":
            ang = day.float()[:, None] * self.inv_freq[None, :]                               # (T,dh/2)
            cos, sin = ang.cos().repeat_interleave(2, -1), ang.sin().repeat_interleave(2, -1)
            q = q * cos + _rotate_half(q) * sin
            k = k * cos + _rotate_half(k) * sin
        att = (q @ k.transpose(-1, -2)) / math.sqrt(dh)
        if self.mode == "relday":
            rel = (day[:, None] - day[None, :]).clamp(-self.n_rel, self.n_rel) + self.n_rel     # (T,T)
            att = att + self.bias[:, rel]                                                         # (H,T,T) broadcast over B
        a = F.dropout(att.softmax(-1), self.p_drop, self.training) @ v
        x = x + self.drop(self.o(a.transpose(1, 2).reshape(B, T, d)))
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
                 revin=False, patch=1, fourier_hour=False, ff="dense", n_experts=4, top_k=2, revin_kind=None,
                 out_affine=False, peak_head=False, pos="learned"):
        super().__init__()
        # 140-B positional variants (default "learned" = original code path): noday (day_emb zeroed+frozen), t2v (Time2Vec hour/day
        # features replace hour_emb/day_emb), rope / relday (DayRelBlock encoder: day-relative attention, absolute hour_emb kept)
        self.pos = pos
        assert pos in ("learned", "noday", "t2v", "rope", "relday"), pos
        # 100-H3 per-hour affine output calibration (a_h, b_h in normalised units); 100-H4 peak/trough auxiliary head
        self.out_affine, self.peak_head_on = out_affine, peak_head
        if out_affine:
            self.out_a = nn.Parameter(torch.ones(24)); self.out_b = nn.Parameter(torch.zeros(24))
        if peak_head:
            self.peak = nn.Linear(d_model, 2)
        self.peak_logits = None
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
        if pos in ("noday", "t2v"):
            self.day_emb.data.zero_(); self.day_emb.requires_grad_(False)
        if pos == "t2v":
            self.hour_emb.data.zero_(); self.hour_emb.requires_grad_(False)
            self.t2v_hour, self.t2v_day = Time2Vec(d_model), Time2Vec(d_model)
        if cal_emb:
            self.month_emb, self.dow_emb, self.hol_emb = nn.Embedding(12, d_model), nn.Embedding(7, d_model), nn.Embedding(2, d_model)
            for e in (self.month_emb, self.dow_emb, self.hol_emb):
                nn.init.normal_(e.weight, std=0.02)
        if fourier_hour:
            h = (torch.arange(self.T, dtype=torch.float32) + 0.5) * patch / 24.0 * 2 * math.pi
            self.register_buffer("fourier", torch.stack([torch.sin(h), torch.cos(h), torch.sin(2 * h), torch.cos(2 * h)], 1), persistent=False)
            self.fourier_proj = nn.Linear(4, d_model)
        if pos in ("rope", "relday"):
            self.blocks = nn.ModuleList([DayRelBlock(d_model, nhead, ff_mult * d_model, dropout, pos, hist_days + 2) for _ in range(layers)])
            self.enc_norm = nn.LayerNorm(d_model)
        elif ff == "moe":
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
        if self.pos == "t2v":
            hh = torch.arange(self.T, device=today.device, dtype=torch.float32)
            dd = torch.arange(self.k + 1, device=today.device, dtype=torch.float32)
            th, td = self.t2v_hour(hh), self.t2v_day(dd)                                           # (T,d), (k+1,d)
            today = today + th + td[0]
            hist = hist + th[None, None] + td[1:, None, :]
        if self.fourier_on:
            fe = self.fourier_proj(self.fourier)
            today = today + fe; hist = hist + fe[None, None]
        ctx = self.ctx_proj(torch.cat(parts, 1)).unsqueeze(1)                                      # (B,1,d)
        tokens = torch.cat([ctx, today, hist.flatten(1, 2)], 1)
        if self.cal_emb_on:
            ci = x["cal_idx"]
            tokens = tokens + (self.month_emb(ci[:, 0]) + self.dow_emb(ci[:, 1]) + self.hol_emb(ci[:, 2]))[:, None, :]
        if self.pos in ("rope", "relday"):
            day = torch.cat([torch.full((1,), self.k + 1), torch.zeros(self.T), torch.arange(1, self.k + 1).repeat_interleave(self.T)]).long().to(tokens.device)
            h = tokens
            for blk in self.blocks:
                h = blk(h, day)
            h = self.enc_norm(h)
        else:
            h = self.encoder(tokens)
        if self.peak_head_on:
            assert self.T == 24, "peak head needs hour tokens (patch=1)"
            self.peak_logits = self.peak(h[:, 1:1 + self.T])                                   # (B,24,2): top-2 / bottom-2 hour logits
        if self.head_type == "today_linear":
            out = self.out(h[:, 1:1 + self.T]).reshape(B, 24, self.horizon, self.n_out)      # patch outputs unfold to hours
            out = out.permute(0, 2, 1, 3)
        elif self.head_type == "decoder":
            q = self.query.unsqueeze(0).expand(B, -1, -1)
            z = self.decoder(q, h)
            out = self.out(z).view(B, self.horizon, 24, self.n_out)
        else:
            out = self.out(h.flatten(1)).view(B, self.horizon, 24, self.n_out)
        if self.out_affine:
            out = out * self.out_a.view(1, 1, 24, 1) + self.out_b.view(1, 1, 24, 1)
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
    if kind == "cnn2d":
        return HistGridCNN(k, cfg.get("ch", 32), cfg.get("dropout", 0.1), H, n_out, include_state)
    if kind == "gaf":
        return GAFCNN(k, cfg.get("ch", 16), cfg.get("dropout", 0.1), H, n_out, include_state)
    if kind == "tcn":
        return TCN1D(k, cfg.get("ch", 64), cfg.get("layers", 5), cfg.get("dropout", 0.1), H, n_out, include_state)
    if kind == "transformer":
        return TokenTransformer(k, cfg.get("d_model", 64), cfg.get("nhead", 4), cfg.get("layers", 2),
                                cfg.get("dec_layers", 1), cfg.get("dropout", 0.1), cfg.get("head", "decoder"),
                                H, n_out, include_state, cfg.get("ff_mult", 2),
                                n_today=1 + len(cfg.get("today_channels") or []), cal_emb=bool(cfg.get("cal_emb", False)),
                                revin=bool(cfg.get("revin", False)), patch=int(cfg.get("patch", 1)), fourier_hour=bool(cfg.get("fourier_hour", False)),
                                ff=cfg.get("ff", "dense"), n_experts=int(cfg.get("n_experts", 4)), top_k=int(cfg.get("top_k", 2)),
                                revin_kind=[0] + [{"m7": 1, "med7": 1, "y1": 1, "y7": 1, "dt": 1, "sc": 1, "s7": 2}.get(ch, 0) for ch in (cfg.get("today_channels") or [])],
                                out_affine=bool(cfg.get("out_affine", False)), peak_head=bool(cfg.get("peak_head", False)),
                                pos=cfg.get("pos", "learned"))
    raise ValueError(kind)
