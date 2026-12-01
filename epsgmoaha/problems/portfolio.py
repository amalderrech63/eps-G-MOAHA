"""Cardinality-constrained mean-variance portfolio (CCMV), Chang et al. (2000), OR-Library port1..port5.

min ( f1 = w' Sigma w ,  f2 = - mu' w )
s.t. sum w = 1, exactly K assets held, eps_i <= w_i <= delta_i for held assets (K=10, eps=0.01, delta=1).

Encoding: x in [0,1]^N (continuous genotype). Repair -> phenotype w:
  1) keep the K largest x_i (ties broken by index); if fewer than K are > 0, the
     largest-index-free assets with the largest x (incl. zeros) are taken, so |held| = K always;
  2) w_i = eps + (1 - K*eps) * x_i / sum_{held} x_i  (all-zero -> equal weights).
  With delta = 1 and K*eps < 1 this always satisfies the bounds and the budget.
"""
import numpy as np


def load_orlib(path):
    tok = open(path).read().split()
    N = int(tok[0]); v = list(map(float, tok[1:]))
    mu = np.array(v[0:2 * N:2]); sd = np.array(v[1:2 * N:2])
    R = np.eye(N); rest = v[2 * N:]
    for k in range(0, len(rest) - 2, 3):
        i, j, c = int(rest[k]) - 1, int(rest[k + 1]) - 1, rest[k + 2]
        R[i, j] = R[j, i] = c
    return mu, np.outer(sd, sd) * R


def load_uef(path):
    a = np.loadtxt(path)            # columns: mean return, variance
    return np.c_[a[:, 1], -a[:, 0]]  # objective space (variance, -return)


def make_problem(mu, Sigma, K=10, eps=0.01):
    N = len(mu)

    def repair(X):
        X = np.atleast_2d(X)
        idx = np.argsort(-X, axis=1, kind='stable')[:, :K]
        xs = np.take_along_axis(X, idx, 1)
        s = xs.sum(1, keepdims=True)
        frac = np.where(s > 0, xs / np.where(s > 0, s, 1), 1.0 / K)
        W = np.zeros_like(X)
        np.put_along_axis(W, idx, eps + (1 - K * eps) * frac, 1)
        return W

    def F(X):
        W = repair(X)
        return np.c_[np.einsum('ij,jk,ik->i', W, Sigma, W), -W @ mu]

    return N, np.zeros(N), np.ones(N), F, repair
