"""Truncated Fourier extrapolation of hourly prices (160, prereg results/160_FOURIER_COMBOS_PREREGISTRATION.md).
Fixed basis periods 24 h and 168 h, optional linear trend, ridge least squares on an L-day window, extrapolated 24 h ahead.
Degenerate equivalents on the 7-day observation window (used as plumbing gates): the full daily harmonic set (K_d = 11 plus the
Nyquist cosine) is the per-hour 7-day mean (mean7); the full weekly set (K_w = 83 plus Nyquist) interpolates all 168 points and
extrapolates to the price 7 days ago (lag7). Only truncation, the trend term and windows longer than 7 days are new."""
from __future__ import annotations
import numpy as np


def design(t, k_d, k_w, trend=False, nyq=False):
    t = np.asarray(t, float); cols = [np.ones_like(t)]
    if trend:
        cols.append(t / 168.0)
    for k in range(1, int(k_d) + 1):
        w = 2 * np.pi * k / 24.0; cols += [np.sin(w * t), np.cos(w * t)]
    for k in range(1, int(k_w) + 1):
        w = 2 * np.pi * k / 168.0; cols += [np.sin(w * t), np.cos(w * t)]
    if nyq:
        cols.append(np.cos(np.pi * t))
    return np.stack(cols, 1)


def extrapolate(hist, k_d=3, k_w=1, trend=False, lam=None, nyq=False):
    """hist (L, 24), oldest day first -> next-day (24,) forecast. lam None -> 1e-3 x number of points; the constant is not shrunk."""
    H = np.asarray(hist, float); n = H.shape[0] * 24
    X = design(np.arange(n), k_d, k_w, trend, nyq); y = H.reshape(-1)
    if lam is None:
        lam = 1e-3 * n
    if lam > 0:
        A = X.T @ X + lam * np.eye(X.shape[1]); A[0, 0] -= lam
        beta = np.linalg.solve(A, X.T @ y)
    else:
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
    return design(np.arange(n, n + 24), k_d, k_w, trend, nyq) @ beta


def hist_from_obs(o):
    """The seven revealed days of the observation, oldest first, (7, 24)."""
    return np.asarray(o["past_realized_da_prices"], float)[:, ::-1].T.copy()


def equivalence_gate(hist7):
    """GF: max abs deviation of the two degenerate fits from mean7 and lag7 on one 7-day window."""
    H = np.asarray(hist7, float); assert H.shape == (7, 24)
    m7 = extrapolate(H, k_d=11, k_w=0, trend=False, lam=0.0, nyq=True)
    l7 = extrapolate(H, k_d=0, k_w=83, trend=False, lam=0.0, nyq=True)
    return float(np.abs(m7 - H.mean(0)).max()), float(np.abs(l7 - H[0]).max())
