"""Four bi-objective engineering design problems of Section 6.1 (the module used for the runs of the paper).

FBT  four-bar truss         Cheng and Li (1999); Coello and Pulido (2005); RE21 of Tanabe and Ishibuchi (2020)
WBD  welded beam            Ray and Liew (2002)
DBD  disk brake             Ray and Liew (2002); Osyczka and Kundu (1995)
SRD  speed reducer          Coello and Pulido (2005), with the eleven constraints of Golinski (1970)

All objectives are minimised. Constraints are written as g(x) <= 0 and handled in the same way for every
algorithm, outside the algorithms: an infeasible solution receives the objective vector
    F(x) + BIG * (1 + V(x)),   V(x) = sum of the normalised violations max(0, g_i(x)),
so that every feasible solution dominates every infeasible one and, between infeasible solutions, the smaller
total violation is preferred. Feasible objective values are below 1e5 for all four problems, so a front value
>= BIG / 10 identifies an infeasible solution in the saved results. Integer variables (number of friction
surfaces of the disk brake, number of teeth of the speed reducer) are rounded inside the evaluation.
"""
import numpy as np

BIG = 1e6
NAMES = ['FBT', 'WBD', 'DBD', 'SRD']


def _penalise(F, G):
    V = np.maximum(G, 0).sum(1)
    out = F.copy()
    bad = V > 0
    out[bad] += BIG * (1 + V[bad])[:, None]
    return out


def fbt(X):
    F_, E, L, s = 10.0, 2e5, 200.0, 10.0
    x1, x2, x3, x4 = X.T
    f1 = L * (2 * x1 + np.sqrt(2) * x2 + np.sqrt(x3) + x4)
    f2 = F_ * L / E * (2 / x1 + 2 * np.sqrt(2) / x2 - 2 * np.sqrt(2) / x3 + 2 / x4)
    return np.c_[f1, f2], np.zeros((len(X), 1))


def wbd(X):
    h, l, t, b = X.T
    P, L, E, G = 6000.0, 14.0, 30e6, 12e6
    f1 = 1.10471 * h ** 2 * l + 0.04811 * t * b * (14.0 + l)
    f2 = 4 * P * L ** 3 / (E * t ** 3 * b)
    tau1 = P / (np.sqrt(2) * h * l)
    R = np.sqrt(l ** 2 / 4 + ((h + t) / 2) ** 2)
    M = P * (L + l / 2)
    J = 2 * (np.sqrt(2) * h * l * (l ** 2 / 12 + ((h + t) / 2) ** 2))
    tau2 = M * R / J
    tau = np.sqrt(tau1 ** 2 + 2 * tau1 * tau2 * l / (2 * R) + tau2 ** 2)
    sigma = 6 * P * L / (b * t ** 2)
    Pc = 4.013 * E * np.sqrt(t ** 2 * b ** 6 / 36) / L ** 2 * (1 - t / (2 * L) * np.sqrt(E / (4 * G)))   # Ray and Liew (2002)
    G_ = np.c_[tau / 13600 - 1, sigma / 30000 - 1, (h - b) / 5, 1 - Pc / P]
    return np.c_[f1, f2], G_


def dbd(X):
    r, R, Fz, s = X[:, 0], X[:, 1], X[:, 2], np.round(X[:, 3])
    A2, A3 = R ** 2 - r ** 2, R ** 3 - r ** 3
    f1 = 4.9e-5 * A2 * (s - 1)
    f2 = 9.82e6 * A2 / (Fz * s * A3)
    G_ = np.c_[(20 - (R - r)) / 20,
               (2.5 * (s + 1) - 30) / 30,
               (Fz / (3.14 * A2) - 0.4) / 0.4,
               2.22e-3 * Fz * A3 / A2 ** 2 - 1,
               (900 - 2.66e-2 * Fz * s * A3 / A2) / 900]
    return np.c_[f1, f2], G_


def srd(X):
    x1, x2, x3, x4, x5, x6, x7 = X.T
    x3 = np.round(x3)
    f1 = (0.7854 * x1 * x2 ** 2 * (10 * x3 ** 2 / 3 + 14.933 * x3 - 43.0934)
          - 1.508 * x1 * (x6 ** 2 + x7 ** 2) + 7.477 * (x6 ** 3 + x7 ** 3) + 0.7854 * (x4 * x6 ** 2 + x5 * x7 ** 2))
    f2 = np.sqrt((745 * x4 / (x2 * x3)) ** 2 + 1.69e7) / (0.1 * x6 ** 3)
    G_ = np.c_[27 / (x1 * x2 ** 2 * x3) - 1,
               397.5 / (x1 * x2 ** 2 * x3 ** 2) - 1,
               1.93 * x4 ** 3 / (x2 * x3 * x6 ** 4) - 1,
               1.93 * x5 ** 3 / (x2 * x3 * x7 ** 4) - 1,
               np.sqrt((745 * x4 / (x2 * x3)) ** 2 + 16.9e6) / (110 * x6 ** 3) - 1,
               np.sqrt((745 * x5 / (x2 * x3)) ** 2 + 157.5e6) / (85 * x7 ** 3) - 1,
               x2 * x3 / 40 - 1,
               5 * x2 / x1 - 1,
               x1 / (12 * x2) - 1,
               (1.5 * x6 + 1.9) / x4 - 1,
               (1.1 * x7 + 1.9) / x5 - 1]
    return np.c_[f1, f2], G_


BOUNDS = {
    'FBT': ([1, np.sqrt(2), np.sqrt(2), 1], [3, 3, 3, 3]),
    'WBD': ([0.125, 0.1, 0.1, 0.125], [5, 10, 10, 5]),
    'DBD': ([55, 75, 1000, 2], [80, 110, 3000, 20]),
    'SRD': ([2.6, 0.7, 17, 7.3, 7.3, 2.9, 5.0], [3.6, 0.8, 28, 8.3, 8.3, 3.9, 5.5]),
}
RAW = {'FBT': fbt, 'WBD': wbd, 'DBD': dbd, 'SRD': srd}


def problem(name):
    """-> D, lo, hi, f (vectorised penalised objective function)."""
    lo, hi = (np.array(b, float) for b in BOUNDS[name])
    raw = RAW[name]

    def f(X):
        X = np.atleast_2d(X)
        F, G = raw(X)
        return _penalise(F, G)
    return len(lo), lo, hi, f


def feasible(A):
    """Rows of a saved front (penalised objective values) that are feasible."""
    A = np.atleast_2d(A)
    return A[np.all(A < BIG / 10, axis=1)]
