"""Performance indicators of Section 2.2 of the paper.

IGD : mean Euclidean distance from each reference point to the nearest obtained point (Zhang et al. 2008).
      UF and DTLZ: raw objective space. Engineering and portfolio problems: both sets normalized by the
      ideal and nadir points of the reference set.
HV  : objectives normalized by the ideal and nadir points of the reference set, reference point 1.1 in each
      objective; exact for two objectives, Monte Carlo with 200,000 fixed samples for three.
Sp  : spacing of Schott (1995) with Manhattan distances, on objectives normalized as for HV; NaN for fewer
      than two points.
"""
import numpy as np
from scipy.spatial.distance import cdist

_MC = np.random.default_rng(12345).random((200_000, 3))      # fixed samples: HV values are reproducible


def normalise(A, P):
    lo, hi = P.min(0), P.max(0); r = np.where(hi - lo > 0, hi - lo, 1)
    return (A - lo) / r, (P - lo) / r


def igd(A, P, normalised=False):
    if normalised: A, P = normalise(A, P)
    return cdist(P, A).min(1).mean()


def hv(A, P):
    A, _ = normalise(A, P); ref = 1.1; A = A[np.all(A < ref, 1)]
    if len(A) == 0: return 0.0
    if A.shape[1] == 2:
        A = A[np.argsort(A[:, 0])]; h, prev = 0.0, ref
        for a in A:
            if a[1] < prev: h += (ref - a[0]) * (prev - a[1]); prev = a[1]
        return h
    S = _MC * ref; dom = np.zeros(len(S), bool)
    for a in A: dom |= np.all(S >= a, 1)
    return dom.mean() * ref ** 3


def spacing(A, P):
    A, _ = normalise(A, P)
    if len(A) < 2: return np.nan
    D = cdist(A, A, 'cityblock'); np.fill_diagonal(D, np.inf)
    return np.std(D.min(1), ddof=1)


def nondominated(X):
    """Non-dominated rows of X (all objectives minimized)."""
    X = np.unique(X, axis=0); keep = np.ones(len(X), bool)
    for i in range(len(X)):
        if keep[i]:
            d = np.all(X[i] <= X, 1) & np.any(X[i] < X, 1); keep &= ~d
    return X[keep]
