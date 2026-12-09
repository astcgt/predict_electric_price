"""Exact daily / multi-day schedulers (LP, MILP, DP) and perfect-foresight oracles."""
from __future__ import annotations

import time
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import coo_matrix

from .battery import ETA_LOSSY, P_MAX, P_MIN, S_MAX, eta_of, validate


def _pwl_pieces(terminal_pwl):
    """(knots, values) of a concave piecewise-linear terminal value V(s) -> (slopes a_k, intercepts b_k) with V(s) = min_k a_k s + b_k.
    Values must be concave in s (non-increasing slopes); callers concavify first (100-T)."""
    k, v = (np.asarray(x, dtype=float).reshape(-1) for x in terminal_pwl)
    a = np.diff(v) / np.diff(k)
    assert np.all(np.diff(a) <= 1e-9), "terminal_pwl must be concave"
    return a, v[:-1] - a * k[:-1]


def solve_lp(prices, s0, terminal_value=0.0, time_limit=None, terminal_pwl=None):
    """Lossless LP over len(prices) hours. Maximise -sum(l*p) + v*s_end [+ V(s_end), V concave PWL given as (knots, values); 100-T].

    Returns dict(actions, energies, objective, revenue, status). With terminal_pwl None the problem is exactly the original one.
    """
    c = np.asarray(prices, dtype=float).reshape(-1)
    n = len(c)
    i = np.arange(n)
    rows = np.r_[i, i, i[1:]]
    cols = np.r_[i, n + i, n + i[:-1]]
    vals = np.r_[-np.ones(n), np.ones(n), -np.ones(n - 1)]
    A = coo_matrix((vals, (rows, cols)), shape=(n, 2 * n)).tocsc()
    b = np.zeros(n)
    b[0] = float(s0)
    obj = np.r_[c, np.zeros(n)]
    obj[-1] -= float(terminal_value)  # minimise: cost - v*s_end
    opts = {"presolve": True}
    if time_limit:
        opts["time_limit"] = float(time_limit)
    bounds = [(P_MIN, P_MAX)] * n + [(0.0, S_MAX)] * n
    A_ub = b_ub = None
    if terminal_pwl is not None:
        # extra variable v = V(s_end): minimise -v subject to v <= a_k s_end + b_k for every piece
        a_k, b_k = _pwl_pieces(terminal_pwl); K = len(a_k)
        A = coo_matrix((vals, (rows, cols)), shape=(n, 2 * n + 1)).tocsc()
        A_ub = coo_matrix((np.r_[np.ones(K), -a_k], (np.r_[np.arange(K), np.arange(K)], np.r_[np.full(K, 2 * n), np.full(K, 2 * n - 1)])),
                          shape=(K, 2 * n + 1)).tocsc()
        b_ub = b_k; obj = np.r_[obj, -1.0]; bounds = bounds + [(None, None)]
    r = linprog(obj, A_ub=A_ub, b_ub=b_ub, A_eq=A, b_eq=b, bounds=bounds, method="highs", options=opts)
    if r.x is None:
        return {"status": "failed", "actions": None}
    acts = r.x[:n]
    return {"status": "optimal" if r.status == 0 else "feasible", "actions": acts,
            "energies": np.r_[s0, r.x[n:2 * n]], "revenue": float(-(c * acts).sum()),
            "objective": float(-r.fun)}


def solve_milp(prices, s0, terminal_value=0.0, time_limit=20.0, eta=ETA_LOSSY, mip_gap=0.0, prices_charge=None, terminal_pwl=None):
    """Lossy MILP with exclusive charge/discharge mode (handles negative prices).

    prices_charge: optional (T,) buy prices (100-R1 robust box: sell at p-w, buy at p+w; None = same as prices, the original problem).
    terminal_pwl: optional concave PWL terminal value (knots, values) of the end state (100-T). Both None -> exactly the original problem.
    """
    c = np.asarray(prices, dtype=float).reshape(-1)
    cc = c if prices_charge is None else np.asarray(prices_charge, dtype=float).reshape(-1)
    n = len(c)
    i = np.arange(n)
    # variables: charge c[0:n], discharge d[n:2n], energy_after e[2n:3n], mode z[3n:4n]
    rows = np.r_[i, i, i, i[1:], n + i, n + i, 2 * n + i, 2 * n + i]
    cols = np.r_[i, n + i, 2 * n + i, 2 * n + i[:-1], i, 3 * n + i, n + i, 3 * n + i]
    vals = np.r_[-eta * np.ones(n), np.ones(n) / eta, np.ones(n), -np.ones(n - 1),
                 np.ones(n), -P_MAX * np.ones(n), np.ones(n), P_MAX * np.ones(n)]
    A = coo_matrix((vals, (rows, cols)), shape=(3 * n, 4 * n)).tocsc()
    rhs = np.zeros(n)
    rhs[0] = float(s0)
    cons = LinearConstraint(A, np.r_[rhs, np.full(2 * n, -np.inf)],
                            np.r_[rhs, np.zeros(n), np.full(n, P_MAX)])
    obj = np.r_[cc, -c, np.zeros(2 * n)]
    obj[3 * n - 1] -= float(terminal_value)
    integrality = np.r_[np.zeros(3 * n), np.ones(n)]
    lb, ub = np.zeros(4 * n), np.r_[np.full(2 * n, P_MAX), np.full(n, S_MAX), np.ones(n)]
    if terminal_pwl is not None:
        a_k, b_k = _pwl_pieces(terminal_pwl); K = len(a_k)
        A = coo_matrix((vals, (rows, cols)), shape=(3 * n, 4 * n + 1)).tocsc()
        A2 = coo_matrix((np.r_[np.ones(K), -a_k], (np.r_[np.arange(K), np.arange(K)], np.r_[np.full(K, 4 * n), np.full(K, 3 * n - 1)])),
                        shape=(K, 4 * n + 1)).tocsc()
        cons = [LinearConstraint(A, np.r_[rhs, np.full(2 * n, -np.inf)], np.r_[rhs, np.zeros(n), np.full(n, P_MAX)]),
                LinearConstraint(A2, np.full(K, -np.inf), b_k)]
        obj = np.r_[obj, -1.0]; integrality = np.r_[integrality, 0.0]; lb = np.r_[lb, -np.inf]; ub = np.r_[ub, np.inf]
    r = milp(c=obj, integrality=integrality, bounds=Bounds(lb, ub),
             constraints=cons, options={"time_limit": float(time_limit), "mip_rel_gap": mip_gap, "presolve": True})
    if r.x is None:
        return {"status": "failed", "actions": None}
    acts = r.x[:n] - r.x[n:2 * n]
    return {"status": "optimal" if r.status == 0 else "feasible", "actions": acts,
            "energies": np.r_[s0, r.x[2 * n:3 * n]], "revenue": float((c * r.x[n:2 * n]).sum() - (cc * r.x[:n]).sum()),
            "objective": float(-r.fun)}


def solve_exact(prices, s0, battery, terminal_value=0.0, time_limit=20.0):
    if battery == "lossless":
        return solve_lp(prices, s0, terminal_value, time_limit)
    return solve_milp(prices, s0, terminal_value, time_limit)


# ----------------------------------------------------------------------------- DP
class GridDP:
    """Dynamic program over a stored-energy grid; exact for lossless when the grid
    contains the vertex states, close to exact otherwise. Supports arbitrary
    terminal value vectors and multi-day horizons. Pure numpy."""

    def __init__(self, eta, step=0.025):
        self.eta = eta
        self.grid = np.round(np.arange(0.0, S_MAX + 1e-9, step), 10)
        self._build(self.grid)

    def _build(self, grid):
        G = len(grid)
        d = grid[None, :] - grid[:, None]          # s' - s  (from row, to col)
        act = np.where(d >= 0, d / self.eta, d * self.eta)
        self.valid = (act >= P_MIN - 1e-9) & (act <= P_MAX + 1e-9)
        self.act = np.where(self.valid, act, 0.0)

    def _first_step(self, s0):
        d = self.grid - s0
        act = np.where(d >= 0, d / self.eta, d * self.eta)
        valid = (act >= P_MIN - 1e-9) & (act <= P_MAX + 1e-9)
        return act, valid

    def _cost(self, c_dis, c_chg, t, act):
        """Hourly cost of action matrix `act` (+ = charge/buy at c_chg[t], - = discharge/sell at c_dis[t])."""
        if c_chg is None:
            return c_dis[t] * act
        return np.where(act > 0, c_chg[t] * act, c_dis[t] * act)

    def solve(self, prices, s0, terminal=None, prices_charge=None):
        """prices: (T,) sell/discharge prices; prices_charge: optional (T,) buy/charge prices (100-R1 robust box: sell at
        p_hat - w, buy at p_hat + w); terminal: optional value vector over the grid for the end state (100-T)."""
        c = np.asarray(prices, dtype=float).reshape(-1)
        cc = None if prices_charge is None else np.asarray(prices_charge, dtype=float).reshape(-1)
        n = len(c)
        G = len(self.grid)
        V = np.zeros(G) if terminal is None else np.asarray(terminal, dtype=float).copy()
        choice = np.zeros((n, G), dtype=np.int64)
        for t in range(n - 1, 0, -1):
            Q = -self._cost(c, cc, t, self.act) + V[None, :]
            Q[~self.valid] = -np.inf
            choice[t] = Q.argmax(1)
            V = Q.max(1)
        act0, valid0 = self._first_step(float(s0))
        Q0 = -self._cost(c, cc, 0, act0) + V
        Q0[~valid0] = -np.inf
        j = int(Q0.argmax())
        acts = [act0[j]]
        energies = [float(s0), self.grid[j]]
        for t in range(1, n):
            k = choice[t, j]
            acts.append(self.act[j, k])
            j = k
            energies.append(self.grid[j])
        acts = np.asarray(acts)
        return {"status": "optimal", "actions": acts, "energies": np.asarray(energies),
                "revenue": float(-(c * acts).sum()), "objective": float(Q0.max())}

    def values(self, prices, terminal=None):
        """Value V0(s) over the whole grid for a price vector (backward recursion only; 100-T terminal-value targets)."""
        c = np.asarray(prices, dtype=float).reshape(-1)
        G = len(self.grid)
        V = np.zeros(G) if terminal is None else np.asarray(terminal, dtype=float).copy()
        for t in range(len(c) - 1, -1, -1):
            Q = -c[t] * self.act + V[None, :]
            Q[~self.valid] = -np.inf
            V = Q.max(1)
        return V


def oracle_full(prices_2d, battery, s0=S_MAX, time_limit=600.0):
    """Perfect-foresight optimum over a consecutive block (D,24) with SoC carry."""
    flat = np.asarray(prices_2d, dtype=float).reshape(-1)
    if battery == "lossless":
        r = solve_lp(flat, s0)
    else:
        r = solve_milp(flat, s0, time_limit=time_limit)
        if r["status"] != "optimal":
            # fall back to a fine DP (near-exact) if the long MILP did not finish
            dp = GridDP(eta_of(battery), step=0.0125).solve(flat, s0)
            if r["actions"] is None or dp["revenue"] > r["revenue"]:
                r = dp
                r["status"] = "dp_fallback"
    return r


def oracle_lookahead(prices_2d, battery, lookahead_days=1, s0=S_MAX, time_limit=20.0):
    """Perfect-foresight but re-optimised daily with a limited lookahead (1 = myopic)."""
    P = np.asarray(prices_2d, dtype=float)
    D = P.shape[0]
    s = float(s0)
    acts = []
    for d in range(D):
        horizon = P[d:min(D, d + lookahead_days)].reshape(-1)
        r = solve_exact(horizon, s, battery, time_limit=time_limit)
        a = r["actions"][:24]
        validate(a, s, eta_of(battery))
        s = float(r["energies"][24])
        acts.append(a)
    acts = np.asarray(acts)
    return {"actions": acts, "revenue": float(-(P * acts).sum())}
