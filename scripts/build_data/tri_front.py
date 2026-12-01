"""Exact reference front of the three-objective rebalancing model without the cardinality and floor
constraints (long-only, sum w = 1): it bounds every portfolio of exactly K assets, as the UEF does in
the bi-objective model.

The relaxed problem is convex, so its Pareto front is traced by the epsilon-constraint method:
    min w' Sigma w   s.t.  mu' w >= r,  sum |w - w0| <= tau,  sum w = 1,  w >= 0,
over a grid of r in [mu' w0, max mu] and, for each r, tau between the smallest turnover that reaches r
(a linear programme) and the turnover of the unconstrained efficient portfolio of return r.
|w - w0| is linearised with auxiliary variables u >= w - w0, u >= w0 - w.

usage: python scripts/build_data/tri_front.py 1 6        -> data/port/tpf_1.txt, data/port/tpf_6.txt
"""
import os, sys
import numpy as np
from scipy.optimize import minimize, linprog

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))   # repository root
sys.path.insert(0, ROOT)
from epsgmoaha.problems import tri_portfolio as tp


def nondominated(F):
    F = np.asarray(F); keep = np.ones(len(F), bool)
    for i in range(len(F)):
        if not keep[i]: continue
        d = np.all(F <= F[i], 1) & np.any(F < F[i], 1)
        if d.any(): keep[i] = False
    return keep


def min_turnover(mu, w0, r):
    """LP: min sum u  s.t. u >= +-(w - w0), mu'w >= r, sum w = 1, w >= 0."""
    N = len(mu); I = np.eye(N)
    c = np.r_[np.zeros(N), np.ones(N)]
    A = np.block([[I, -I], [-I, -I], [-mu[None], np.zeros((1, N))]])
    b = np.r_[w0, -w0, -r]
    res = linprog(c, A_ub=A, b_ub=b, A_eq=np.r_[np.ones(N), np.zeros(N)][None], b_eq=[1.0],
                  bounds=[(0, None)] * (2 * N), method='highs')
    return res.fun, res.x[:N]


def min_var(mu, Sigma, w0, r, tau, z0):
    N = len(mu)
    obj = lambda z: z[:N] @ Sigma @ z[:N]
    jac = lambda z: np.r_[2 * Sigma @ z[:N], np.zeros(N)]
    cons = [{'type': 'eq', 'fun': lambda z: z[:N].sum() - 1, 'jac': lambda z: np.r_[np.ones(N), np.zeros(N)]},
            {'type': 'ineq', 'fun': lambda z: mu @ z[:N] - r, 'jac': lambda z: np.r_[mu, np.zeros(N)]},
            {'type': 'ineq', 'fun': lambda z: tau - z[N:].sum(), 'jac': lambda z: np.r_[np.zeros(N), -np.ones(N)]},
            {'type': 'ineq', 'fun': lambda z: z[N:] - (z[:N] - w0),
             'jac': lambda z: np.c_[-np.eye(N), np.eye(N)]},
            {'type': 'ineq', 'fun': lambda z: z[N:] + (z[:N] - w0),
             'jac': lambda z: np.c_[np.eye(N), np.eye(N)]}]
    res = minimize(obj, z0, jac=jac, constraints=cons, method='SLSQP',
                   bounds=[(0, 1)] * N + [(0, 2)] * N, options={'ftol': 1e-14, 'maxiter': 500})
    return res


def efficient_weights(mu, Sigma):
    """Corner portfolios of the long-only frontier (critical line algorithm); returns a function
    r -> efficient weights of expected return r (linear interpolation between corners)."""
    sys.path.insert(0, HERE)
    from cla import CLA
    N = len(mu)
    c = CLA(mu, Sigma, np.zeros(N), np.ones(N)); c.solve()
    Wc = np.array([np.asarray(w, float).ravel() for w in c.w]); Rc = Wc @ mu
    o = np.argsort(Rc); Wc, Rc = Wc[o], Rc[o]

    def at(r):
        j = np.clip(np.searchsorted(Rc, r), 1, len(Rc) - 1)
        a = (r - Rc[j - 1]) / (Rc[j] - Rc[j - 1]) if Rc[j] > Rc[j - 1] else 0.0
        w = (1 - a) * Wc[j - 1] + a * Wc[j]; w = np.maximum(w, 0); return w / w.sum()
    return at


def front(k, n_r=60, n_tau=40):
    mu, Sigma, w0 = tp.load(k); N = len(mu)
    eff = efficient_weights(mu, Sigma)
    r_lo, r_hi = mu @ w0, mu.max()
    pts, W = [], []
    for r in np.linspace(r_lo, r_hi, n_r):
        t_min, w_lp = min_turnover(mu, w0, r)
        w_eff = eff(r); t_max = np.abs(w_eff - w0).sum()     # exact efficient portfolio of return r
        if t_max <= t_min + 1e-9:
            cand = [w_eff]
        else:
            cand = [w_eff]
            z = np.r_[w_eff, np.abs(w_eff - w0)]
            for tau in np.linspace(t_max, t_min, n_tau)[1:]:   # tau decreasing, warm start
                best = None
                for z0 in (z, np.r_[w_lp, np.abs(w_lp - w0)]):
                    res = min_var(mu, Sigma, w0, r, tau, z0)
                    w = res.x[:N]
                    ok = abs(w.sum() - 1) < 1e-7 and mu @ w >= r - 1e-9 and np.abs(w - w0).sum() <= tau + 1e-7
                    if ok and (best is None or w @ Sigma @ w < best[0] @ Sigma @ best[0]): best = (w, res.x)
                if best is None: continue
                cand.append(best[0]); z = best[1]
        for w in cand:
            pts.append([w @ Sigma @ w, -mu @ w, np.abs(w - w0).sum()]); W.append(w)
    P = np.array(pts); keep = nondominated(P)
    return P[keep], np.array(W)[keep]


if __name__ == '__main__':
    for k in map(int, sys.argv[1:]):
        P, W = front(k)
        np.savetxt(os.path.join(ROOT, 'data', 'port', f'tpf_{k}.txt'), P, fmt='%.12e',
                   header='variance -return turnover')
        print(f'tpf_{k}: {len(P)} points; ranges', P.min(0), P.max(0))
