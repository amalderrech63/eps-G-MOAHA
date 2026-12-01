"""Three-objective cardinality-constrained portfolio rebalancing (added in the revision).

    min ( f1 = w' Sigma w ,  f2 = - mu' w ,  f3 = sum_i |w_i - w0_i| )

f3 is the turnover from the current portfolio w0. With proportional transaction costs at rate c,
the cost of rebalancing is c * f3; c does not change the Pareto set, so f3 is used directly.
w0 = long-only global minimum-variance portfolio of the instance (data/port/w0_<k>.txt), i.e. the
investor currently holds the least risky portfolio and considers moving to higher expected return.

Constraints and encoding are those of the bi-objective model (portfolio.py): exactly K = 10 assets,
0.01 <= w_i <= 1 for held assets, sum w = 1, same repair.
"""
import os
import numpy as np
from . import portfolio

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repository root


def w0_path(k):
    return os.path.join(ROOT, 'data', 'port', f'w0_{k}.txt')


def gmv(mu, Sigma):
    """Long-only global minimum-variance portfolio (last corner of the critical line algorithm)."""
    import sys
    sys.path.insert(0, os.path.join(ROOT, 'scripts', 'build_data'))
    from cla import CLA
    N = len(mu)
    c = CLA(mu, Sigma, np.zeros(N), np.ones(N)); c.solve()
    w = np.array(c.w[-1], float).ravel()
    w[w < 1e-12] = 0.0
    return w / w.sum()


def load(k):
    mu, Sigma = portfolio.load_orlib(os.path.join(ROOT, 'data', 'port', f'port{k}.txt'))
    p = w0_path(k)
    if os.path.exists(p):
        w0 = np.loadtxt(p)
    else:
        w0 = gmv(mu, Sigma); np.savetxt(p, w0, fmt='%.12f')
    return mu, Sigma, w0


def make_problem(mu, Sigma, w0, K=10, eps=0.01):
    N, lo, hi, _, repair = portfolio.make_problem(mu, Sigma, K, eps)

    def F(X):
        W = repair(X)
        return np.c_[np.einsum('ij,jk,ik->i', W, Sigma, W), -W @ mu, np.abs(W - w0).sum(1)]

    return N, lo, hi, F, repair
