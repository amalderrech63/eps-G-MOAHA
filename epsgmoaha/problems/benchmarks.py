"""Benchmark problems (UF1-UF10, DTLZ1-DTLZ7 with M=3), vectorised; definitions identical to PlatEMO /
mo_test_function.m (checked: points of the true front lie on the stored reference fronts).
problem(name) -> D, M, lo, hi, f   with f: (N x D) -> (N x M)."""
import numpy as np


def problem(name):
    if name == 'ZDT1':
        D, M = 30, 2; lo, hi = np.zeros(D), np.ones(D)
        def f(X):
            g = 1 + 9 * X[:, 1:].sum(1) / (D - 1)
            return np.c_[X[:, 0], g * (1 - np.sqrt(X[:, 0] / g))]
    elif name in ('UF1', 'UF2', 'UF4', 'UF5', 'UF6', 'UF7'):
        D, M = 30, 2
        lo = np.r_[0, -np.ones(D - 1)] if name != 'UF4' else np.r_[0, -2 * np.ones(D - 1)]
        hi = np.ones(D) if name != 'UF4' else np.r_[1, 2 * np.ones(D - 1)]
        J1, J2 = np.arange(2, D, 2), np.arange(1, D, 2)          # 0-based of 3:2:D and 2:2:D
        j = np.arange(1, D + 1)
        def f(X):
            x1 = X[:, :1]
            if name == 'UF2':
                Y = np.zeros_like(X)
                for J, trig in ((J1, np.cos), (J2, np.sin)):
                    jj = j[J]
                    Y[:, J] = X[:, J] - (0.3 * x1 ** 2 * np.cos(24 * np.pi * x1 + 4 * jj * np.pi / D) + 0.6 * x1) * trig(6 * np.pi * x1 + jj * np.pi / D)
            else:
                Y = X - np.sin(6 * np.pi * x1 + j * np.pi / D)
            if name == 'UF4':
                h = np.abs(Y) / (1 + np.exp(2 * np.abs(Y)))
                return np.c_[X[:, 0] + 2 * h[:, J1].mean(1), 1 - X[:, 0] ** 2 + 2 * h[:, J2].mean(1)]
            if name == 'UF5':
                h = 2 * Y ** 2 - np.cos(4 * np.pi * Y) + 1; t = (1 / 20 + 0.1) * np.abs(np.sin(20 * np.pi * X[:, 0]))
                return np.c_[X[:, 0] + t + 2 * h[:, J1].mean(1), 1 - X[:, 0] + t + 2 * h[:, J2].mean(1)]
            if name == 'UF6':
                t = np.maximum(0, 2 * (1 / 4 + 0.1) * np.sin(4 * np.pi * X[:, 0]))
                g = lambda J: 2 / len(J) * (4 * (Y[:, J] ** 2).sum(1) - 2 * np.prod(np.cos(20 * Y[:, J] * np.pi / np.sqrt(j[J])), 1) + 2)
                return np.c_[X[:, 0] + t + g(J1), 1 - X[:, 0] + t + g(J2)]
            a = X[:, 0] ** 0.2 if name == 'UF7' else X[:, 0]
            b = 1 - X[:, 0] ** 0.2 if name == 'UF7' else 1 - np.sqrt(X[:, 0])
            return np.c_[a + 2 * (Y[:, J1] ** 2).mean(1), b + 2 * (Y[:, J2] ** 2).mean(1)]
    elif name == 'UF8':
        D, M = 30, 3; lo = np.r_[0, 0, -2 * np.ones(D - 2)]; hi = np.r_[1, 1, 2 * np.ones(D - 2)]
        J1, J2, J3 = np.arange(3, D, 3), np.arange(4, D, 3), np.arange(2, D, 3)
        j = np.arange(1, D + 1)
        def f(X):
            Y = X - 2 * X[:, 1:2] * np.sin(2 * np.pi * X[:, :1] + j * np.pi / D)
            c1, s1 = np.cos(.5 * np.pi * X[:, 0]), np.sin(.5 * np.pi * X[:, 0])
            c2, s2 = np.cos(.5 * np.pi * X[:, 1]), np.sin(.5 * np.pi * X[:, 1])
            return np.c_[c1 * c2 + 2 * (Y[:, J1] ** 2).mean(1), c1 * s2 + 2 * (Y[:, J2] ** 2).mean(1), s1 + 2 * (Y[:, J3] ** 2).mean(1)]
    elif name == 'DTLZ2':
        M = 3; D = M + 9; lo, hi = np.zeros(D), np.ones(D)
        def f(X):
            g = ((X[:, M - 1:] - .5) ** 2).sum(1)
            c, s = np.cos(X[:, :M - 1] * np.pi / 2), np.sin(X[:, :M - 1] * np.pi / 2)
            return (1 + g)[:, None] * np.c_[c[:, 0] * c[:, 1], c[:, 0] * s[:, 1], s[:, 0]]
    elif name == 'UF3':
        D, M = 30, 2; lo, hi = np.zeros(D), np.ones(D)
        J1, J2 = np.arange(2, D, 2), np.arange(1, D, 2); j = np.arange(1, D + 1)
        def f(X):
            Y = X - X[:, :1] ** (0.5 * (1 + 3 * (j - 2) / (D - 2)))
            g = lambda J: 2 / len(J) * (4 * (Y[:, J] ** 2).sum(1) - 2 * np.prod(np.cos(20 * Y[:, J] * np.pi / np.sqrt(j[J])), 1) + 2)
            return np.c_[X[:, 0] + g(J1), 1 - np.sqrt(X[:, 0]) + g(J2)]
    elif name in ('UF9', 'UF10'):
        D, M = 30, 3; lo = np.r_[0, 0, -2 * np.ones(D - 2)]; hi = np.r_[1, 1, 2 * np.ones(D - 2)]
        J1, J2, J3 = np.arange(3, D, 3), np.arange(4, D, 3), np.arange(2, D, 3); j = np.arange(1, D + 1)
        def f(X):
            x1, x2 = X[:, 0], X[:, 1]
            Y = X - 2 * X[:, 1:2] * np.sin(2 * np.pi * X[:, :1] + j * np.pi / D)
            if name == 'UF9':
                t = np.maximum(0, 1.1 * (1 - 4 * (2 * x1 - 1) ** 2))
                return np.c_[0.5 * (t + 2 * x1) * x2 + 2 * (Y[:, J1] ** 2).mean(1),
                             0.5 * (t - 2 * x1 + 2) * x2 + 2 * (Y[:, J2] ** 2).mean(1),
                             1 - x2 + 2 * (Y[:, J3] ** 2).mean(1)]
            Y = 4 * Y ** 2 - np.cos(8 * np.pi * Y) + 1
            return np.c_[np.cos(.5 * x1 * np.pi) * np.cos(.5 * x2 * np.pi) + 2 * Y[:, J1].mean(1),
                         np.cos(.5 * x1 * np.pi) * np.sin(.5 * x2 * np.pi) + 2 * Y[:, J2].mean(1),
                         np.sin(.5 * x1 * np.pi) + 2 * Y[:, J3].mean(1)]
    elif name in ('DTLZ1', 'DTLZ3', 'DTLZ4', 'DTLZ5', 'DTLZ6', 'DTLZ7'):
        M = 3; D = {'DTLZ1': M + 4, 'DTLZ7': M + 19}.get(name, M + 9); lo, hi = np.zeros(D), np.ones(D)
        def sph(X, g):          # fliplr(cumprod([1, cos(x pi/2)])) .* [1, sin(x(M-1:-1:1) pi/2)]
            c, s = np.cos(X[:, :M - 1] * np.pi / 2), np.sin(X[:, :M - 1] * np.pi / 2)
            cp = np.cumprod(np.c_[np.ones(len(X)), c], 1)[:, ::-1]
            return (1 + g)[:, None] * cp * np.c_[np.ones(len(X)), s[:, ::-1]]
        def f(X):
            X = X.copy()
            if name in ('DTLZ1', 'DTLZ3'):
                Z = X[:, M - 1:] - .5
                g = 100 * (D - M + 1 + (Z ** 2 - np.cos(20 * np.pi * Z)).sum(1))
                if name == 'DTLZ3': return sph(X, g)
                cp = np.cumprod(np.c_[np.ones(len(X)), X[:, :M - 1]], 1)[:, ::-1]
                return 0.5 * (1 + g)[:, None] * cp * np.c_[np.ones(len(X)), 1 - X[:, M - 2::-1]]
            if name == 'DTLZ4':
                X[:, :M - 1] = X[:, :M - 1] ** 100
                return sph(X, ((X[:, M - 1:] - .5) ** 2).sum(1))
            if name in ('DTLZ5', 'DTLZ6'):
                g = ((X[:, M - 1:] - .5) ** 2).sum(1) if name == 'DTLZ5' else (X[:, M - 1:] ** 0.1).sum(1)
                X[:, 1:M - 1] = (1 + 2 * g[:, None] * X[:, 1:M - 1]) / (2 + 2 * g[:, None])
                return sph(X, g)
            g = 1 + 9 * X[:, M - 1:].mean(1)
            F_ = np.zeros((len(X), M)); F_[:, :M - 1] = X[:, :M - 1]
            F_[:, M - 1] = (1 + g) * (M - (F_[:, :M - 1] / (1 + g[:, None]) * (1 + np.sin(3 * np.pi * F_[:, :M - 1]))).sum(1))
            return F_
    return D, M, lo, hi, f
