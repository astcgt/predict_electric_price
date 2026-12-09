"""Battery physics shared by every strategy: constants, bounds, validation, projection.

numpy versions are used at evaluation time; the torch versions are differentiable
(almost everywhere) and batched, for the direct-policy strategy and soft solvers.
"""
from __future__ import annotations

import numpy as np

S_MAX = 5.0
P_MIN = -2.5
P_MAX = 2.5
ETA_LOSSY = 0.95
ETA_LOSSLESS = 1.0
FEAS_TOL = 1e-7        # official numerical feasibility tolerance (SoC in [-1e-7, 5+1e-7], |p| <= 2.5+1e-7)


def eta_of(battery: str) -> float:
    if battery == "lossless":
        return ETA_LOSSLESS
    if battery == "lossy":
        return ETA_LOSSY
    raise ValueError(f"unknown battery {battery}")


def transition(s, p, eta):
    """Stored energy after exchanging p MWh with the grid (p>0 charge)."""
    p = np.asarray(p, dtype=float)
    return s + eta * np.maximum(p, 0.0) + np.minimum(p, 0.0) / eta


def bounds(s, eta):
    """Feasible action interval [lo, hi] from stored energy s."""
    lo = max(P_MIN, -eta * s)
    hi = min(P_MAX, (S_MAX - s) / eta)
    return lo, hi


def validate(actions, s0, eta, tol=1e-6):
    """Raise ValueError if the 24-h schedule violates any constraint; return energies."""
    a = np.asarray(actions, dtype=float).reshape(-1)
    if a.shape != (24,) or not np.isfinite(a).all():
        raise ValueError("schedule must be 24 finite numbers")
    if not np.isfinite(s0) or not -tol <= s0 <= S_MAX + tol:
        raise ValueError(f"initial energy {s0} outside [0,5]")
    s = float(s0)
    energies = [s]
    for t in range(24):
        lo, hi = bounds(s, eta)
        if a[t] < lo - tol or a[t] > hi + tol:
            raise ValueError(f"hour {t}: action {a[t]:.6f} outside [{lo:.6f},{hi:.6f}] at s={s:.6f}")
        s = float(transition(s, a[t], eta))
        if s < -tol or s > S_MAX + tol:
            raise ValueError(f"hour {t}: energy {s} outside [0,5]")
        energies.append(s)
    return np.asarray(energies)


def project(actions, s0, eta, margin=1e-6):
    """Sequentially clip a proposed schedule onto the feasible set (numpy)."""
    a = np.asarray(actions, dtype=float).reshape(24)
    s = float(np.clip(s0, 0.0, S_MAX))
    out = np.zeros(24)
    for t in range(24):
        lo = max(P_MIN, -eta * max(s - margin, 0.0))
        hi = min(P_MAX, max(S_MAX - margin - s, 0.0) / eta)
        lo, hi = min(lo, 0.0), max(hi, 0.0)
        p = float(np.clip(a[t], lo, hi))
        if not np.isfinite(p):
            p = 0.0
        out[t] = p
        s = float(transition(s, p, eta))
        s = float(np.clip(s, 0.0, S_MAX))
    return out


def revenue(actions, prices):
    return float(-(np.asarray(prices, dtype=float) * np.asarray(actions, dtype=float)).sum())


# ----------------------------------------------------------------------------- torch
def torch_project(a, s0, eta, margin=1e-4):
    """Differentiable sequential projection. a: (B,T) proposed actions, s0: (B,).

    Returns feasible actions (B,T) and energies (B,T+1). Gradients flow through
    clamps (zero where clipped) and through the state recursion.
    """
    import torch
    B, T = a.shape
    s = s0.clamp(0.0, S_MAX)
    acts, energies = [], [s]
    for t in range(T):
        lo = torch.maximum(torch.full_like(s, P_MIN), -eta * (s - margin).clamp(min=0.0))
        hi = torch.minimum(torch.full_like(s, P_MAX), (S_MAX - margin - s).clamp(min=0.0) / eta)
        p = torch.maximum(torch.minimum(a[:, t], hi), lo)
        s = s + eta * p.clamp(min=0.0) + p.clamp(max=0.0) / eta
        s = s.clamp(0.0, S_MAX)
        acts.append(p)
        energies.append(s)
    return torch.stack(acts, 1), torch.stack(energies, 1)
