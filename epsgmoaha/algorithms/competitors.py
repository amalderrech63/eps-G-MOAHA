"""Competitor algorithms, all with the same interface and the same budget in function evaluations (FEs).

    run(F, LO, HI, D, rng, maxFE=100_000, nPop=100, cap=100) -> objective matrix of the final non-dominated set

  mogwo  : faithful port of Mirjalili's official MOGWO (File Exchange 55979, v1.0.0, BSD).
           Defaults of the original: alpha=0.1, nGrid=10, beta=4, gamma=2.
  mopso  : faithful port of Yarpiz YPEA121 MOPSO (Coello et al. 2004 style, BSD), defaults of the original:
           w=0.5, wdamp=0.99, c1=1, c2=2, nGrid=7, alpha=0.1, beta=2, gamma=2, mu=0.1.
           FIX: the original never recomputes the swarm's IsDominated flags after initialisation, so the
           repository only receives particles that were non-dominated at iteration 0. We recompute them
           every iteration (documented in the paper).
  nsga2  : NSGA-II as in Deb et al. (2002): binary tournament (rank, crowding), SBX (pc=1, eta_c=20),
           polynomial mutation (pm=1/D, eta_m=20). (The Yarpiz version uses random parent selection,
           arithmetic crossover and no bound handling, so it is not used.)
  moead  : MOEA/D as in Zhang & Li (2007): uniform (Das-Dennis) weights, Tchebycheff, T=20 neighbours,
           SBX + polynomial mutation, ideal point updated online, all neighbours replaced if better.
           (The Yarpiz version uses random weights and random archive truncation, so it is not used.)

A run stops at the end of the first iteration in which the FE counter reaches maxFE.
Dominance filtering keeps the true non-dominated set in the original order (equivalent to the
DetermineDomination loops of the original codes).
"""
import numpy as np
from itertools import combinations


class Counter:
    def __init__(self, F):
        self.F, self.n = F, 0

    def __call__(self, X):
        X = np.atleast_2d(X); self.n += len(X)
        return self.F(X)


def nondominated(C):
    le = np.all(C[:, None] <= C[None], 2); lt = np.any(C[:, None] < C[None], 2)
    return ~(le & lt).any(0)


# ----------------------------------------------------------------------------------------- grids
def mogwo_grid(C, nGrid, alpha):
    lo, hi = C.min(0), C.max(0); d = alpha * (hi - lo)
    return [np.r_[np.linspace(lo[j] - d[j], hi[j] + d[j], nGrid - 1), np.inf] for j in range(C.shape[1])]


def mopso_grid(C, nGrid, alpha):
    lo, hi = C.min(0), C.max(0); d = hi - lo
    return [np.r_[np.linspace(lo[j] - alpha * d[j], hi[j] + alpha * d[j], nGrid + 1), np.inf] for j in range(C.shape[1])]


def grid_index(C, G):
    """first upper bound strictly greater than c (MATLAB find(c<U,1,'first')), combined into one integer."""
    n = len(G[0]); sub = np.stack([np.searchsorted(G[j], C[:, j], side='right') for j in range(C.shape[1])], 1)
    idx = np.zeros(len(C), np.int64)
    for j in range(C.shape[1]): idx = idx * n + sub[:, j]
    return idx


def roulette(p, rng):
    c = np.cumsum(p); r = rng.random(); return int(np.searchsorted(c, r, side='left'))


def select_by_cell(idx, weight_fn, rng):
    cells, counts = np.unique(idx, return_counts=True)
    p = weight_fn(counts.astype(float)); p = p / p.sum()
    sc = cells[min(roulette(p, rng), len(cells) - 1)]
    members = np.flatnonzero(idx == sc)
    return members[rng.integers(len(members))]


# ----------------------------------------------------------------------------------------- MOGWO
def mogwo(F, LO, HI, D, rng, maxFE=100_000, nPop=100, cap=100, alpha=0.1, nGrid=10, beta=4, gamma=2):
    F = Counter(F); MaxIt = int(np.ceil((maxFE - nPop) / nPop))
    X = LO + rng.random((nPop, D)) * (HI - LO); C = F(X)
    nd = nondominated(C); AX, AC = X[nd].copy(), C[nd].copy()
    G = mogwo_grid(AC, nGrid, alpha); gi = grid_index(AC, G)
    for it in range(1, MaxIt + 1):
        a = 2 - it * (2 / MaxIt)
        for i in range(nPop):
            sel = lambda pool: pool[select_by_cell(gi[pool], lambda n: n ** (-beta), rng)]
            allm = np.arange(len(AX))
            dl = sel(allm); bt = sel(allm); al = sel(allm)
            # When every other archive member has the same position as the chosen leader, the reduced
            # archive is empty (the original MATLAB code then reuses a stale rep2/rep3 or fails).
            # We keep the leader already drawn from the whole archive. Runs that never meet this case
            # are unchanged.
            if len(AX) > 1:
                rep2 = allm[np.any(AX != AX[dl], 1)]
                if len(rep2): bt = sel(rep2)
                if len(AX) > 2 and len(rep2):
                    rep3 = rep2[np.any(AX[rep2] != AX[bt], 1)]
                    if len(rep3): al = sel(rep3)
            x = X[i]
            c = 2 * rng.random(D); Dd = np.abs(c * AX[dl] - x); A = 2 * a * rng.random(D) - a; X1 = AX[dl] - A * np.abs(Dd)
            c = 2 * rng.random(D); Dd = np.abs(c * AX[bt] - x); A = 2 * a * rng.random() - a; X2 = AX[bt] - A * np.abs(Dd)
            c = 2 * rng.random(D); Dd = np.abs(c * AX[al] - x); A = 2 * a * rng.random() - a; X3 = AX[al] - A * np.abs(Dd)
            X[i] = np.minimum(np.maximum((X1 + X2 + X3) / 3, LO), HI)
            C[i] = F(X[i])[0]
        nd = nondominated(C)
        AX = np.vstack([AX, X[nd]]); AC = np.vstack([AC, C[nd]])
        nd = nondominated(AC); AX, AC = AX[nd], AC[nd]
        gi = grid_index(AC, G)                                   # old grid (as original)
        if len(AX) > cap:
            for _ in range(len(AX) - cap):
                j = select_by_cell(gi, lambda n: n ** gamma, rng)
                AX = np.delete(AX, j, 0); AC = np.delete(AC, j, 0); gi = np.delete(gi, j)
            G = mogwo_grid(AC, nGrid, alpha); gi = grid_index(AC, G)   # grid rebuilt only after deletion
        if F.n >= maxFE: break
    return AC


# ----------------------------------------------------------------------------------------- MOPSO
def mopso(F, LO, HI, D, rng, maxFE=100_000, nPop=100, cap=100, w=0.5, wdamp=0.99, c1=1.0, c2=2.0,
          nGrid=7, alpha=0.1, beta=2.0, gamma=2.0, mu=0.1, MaxIt=1000, fix=True):
    F = Counter(F)
    X = LO + rng.random((nPop, D)) * (HI - LO); V = np.zeros((nPop, D)); C = F(X)
    PX, PC = X.copy(), C.copy()
    nd = nondominated(C); RX, RC = X[nd].copy(), C[nd].copy(); nd0 = nd.copy()
    gi = grid_index(RC, mopso_grid(RC, nGrid, alpha))
    dom = lambda a, b: np.all(a <= b) and np.any(a < b)
    for it in range(1, MaxIt + 1):
        for i in range(nPop):
            L = RX[select_by_cell(gi, lambda n: np.exp(-beta * n), rng)]
            V[i] = w * V[i] + c1 * rng.random(D) * (PX[i] - X[i]) + c2 * rng.random(D) * (L - X[i])
            X[i] = np.minimum(np.maximum(X[i] + V[i], LO), HI)
            C[i] = F(X[i])[0]
            pm = (1 - (it - 1) / (MaxIt - 1)) ** (1 / mu)
            if rng.random() < pm:
                j = rng.integers(D); dx = pm * (HI[j] - LO[j])
                lb, ub = max(X[i, j] - dx, LO[j]), min(X[i, j] + dx, HI[j])
                xn = X[i].copy(); xn[j] = lb + rng.random() * (ub - lb); cn = F(xn)[0]
                if dom(cn, C[i]): X[i], C[i] = xn, cn
                elif dom(C[i], cn): pass
                elif rng.random() < 0.5: X[i], C[i] = xn, cn
            if dom(C[i], PC[i]): PX[i], PC[i] = X[i], C[i]
            elif dom(PC[i], C[i]): pass
            elif rng.random() < 0.5: PX[i], PC[i] = X[i], C[i]
        nd = nondominated(C) if fix else nd0                     # FIX: recomputed every iteration (fix=False: original)
        RX = np.vstack([RX, X[nd]]); RC = np.vstack([RC, C[nd]])
        nd = nondominated(RC); RX, RC = RX[nd], RC[nd]
        gi = grid_index(RC, mopso_grid(RC, nGrid, alpha))
        for _ in range(max(0, len(RX) - cap)):
            j = select_by_cell(gi, lambda n: np.exp(gamma * n - gamma * n.max()), rng)   # same p, overflow-safe
            RX = np.delete(RX, j, 0); RC = np.delete(RC, j, 0); gi = np.delete(gi, j)
        w *= wdamp
        if F.n >= maxFE: break
    return RC


# ----------------------------------------------------------------------------------------- variation (SBX + PM)
def sbx_pm(P1, P2, LO, HI, rng, eta_c=20, eta_m=20, pc=1.0, pm=None):
    D = P1.shape[1]; pm = 1 / D if pm is None else pm
    u = rng.random(P1.shape)
    beta = np.where(u <= .5, (2 * u) ** (1 / (eta_c + 1)), (1 / (2 - 2 * u)) ** (1 / (eta_c + 1)))
    beta *= np.where(rng.random(P1.shape) < .5, 1, -1)
    beta[rng.random(P1.shape) > .5] = 1
    beta[rng.random(len(P1)) > pc] = 1
    C = np.vstack([(P1 + P2) / 2 + beta * (P1 - P2) / 2, (P1 + P2) / 2 - beta * (P1 - P2) / 2])
    C = np.clip(C, LO, HI)
    mut = rng.random(C.shape) < pm; u = rng.random(C.shape)
    d1, d2 = (C - LO) / (HI - LO), (HI - C) / (HI - LO)
    with np.errstate(invalid='ignore'):
        dq = np.where(u < .5, (2 * u + (1 - 2 * u) * (1 - d1) ** (eta_m + 1)) ** (1 / (eta_m + 1)) - 1,
                      1 - (2 * (1 - u) + 2 * (u - .5) * (1 - d2) ** (eta_m + 1)) ** (1 / (eta_m + 1)))
    return np.clip(np.where(mut, C + dq * (HI - LO), C), LO, HI)


# ----------------------------------------------------------------------------------------- NSGA-II
def _ranks(C):
    n = len(C); le = np.all(C[:, None] <= C[None], 2); lt = np.any(C[:, None] < C[None], 2)
    dom = le & lt; cnt = dom.sum(0); rank = np.full(n, -1); r = 0; cur = np.flatnonzero(cnt == 0)
    while len(cur):
        rank[cur] = r; cnt = cnt - dom[cur].sum(0); cnt[rank >= 0] = -1; cur = np.flatnonzero(cnt == 0); r += 1
    return rank


def _crowd(C):
    n, m = C.shape; d = np.zeros(n)
    if n <= 2: return np.full(n, np.inf)
    for k in range(m):
        o = np.argsort(C[:, k], kind='stable'); c = C[o, k]; r = c[-1] - c[0]
        dk = np.zeros(n); dk[o[0]] = dk[o[-1]] = np.inf
        if r > 0: dk[o[1:-1]] = (c[2:] - c[:-2]) / r
        d += dk
    return d


def nsga2(F, LO, HI, D, rng, maxFE=100_000, nPop=100, cap=100):
    F = Counter(F)
    X = LO + rng.random((nPop, D)) * (HI - LO); C = F(X)
    rank = _ranks(C); cd = np.zeros(nPop)
    for r in range(rank.max() + 1): m = rank == r; cd[m] = _crowd(C[m])
    while F.n < maxFE:
        a, b = rng.integers(nPop, size=(2, nPop))
        better = (rank[a] < rank[b]) | ((rank[a] == rank[b]) & (cd[a] > cd[b]))
        P = X[np.where(better, a, b)]
        Q = sbx_pm(P[0::2], P[1::2], LO, HI, rng)
        RX = np.vstack([X, Q]); RC = np.vstack([C, F(Q)]); rk = _ranks(RC); keep = []
        for r in range(rk.max() + 1):
            idx = np.flatnonzero(rk == r)
            if len(keep) + len(idx) <= nPop: keep += list(idx)
            else: keep += list(idx[np.argsort(-_crowd(RC[idx]), kind='stable')[:nPop - len(keep)]]); break
        keep = np.array(keep); X, C = RX[keep], RC[keep]
        rank = _ranks(C); cd = np.zeros(nPop)
        for r in range(rank.max() + 1): m = rank == r; cd[m] = _crowd(C[m])
    return C[rank == 0]


# ----------------------------------------------------------------------------------------- MOEA/D
def das_dennis(M, N):
    H = 1
    while len(list(combinations(range(H + M - 1), M - 1))) <= N: H += 1
    H -= 1
    W = []
    for c in combinations(range(H + M - 1), M - 1):
        c = np.r_[-1, list(c), H + M - 1]; W.append(np.diff(c) - 1)
    return np.array(W, float) / H


def moead(F, LO, HI, D, rng, maxFE=100_000, nPop=100, cap=100, T=20):
    F = Counter(F)
    X0 = LO + rng.random((1, D)) * (HI - LO); M = F(X0).shape[1]; F.n = 0
    W = das_dennis(M, nPop) if M > 2 else np.c_[np.linspace(0, 1, nPop), 1 - np.linspace(0, 1, nPop)]
    N = len(W); Wz = np.maximum(W, 1e-6)
    B = np.argsort(((W[:, None] - W[None]) ** 2).sum(2), axis=1, kind='stable')[:, :T]
    X = LO + rng.random((N, D)) * (HI - LO); C = F(X); z = C.min(0)
    while F.n < maxFE:
        for i in range(N):
            k, l = rng.choice(B[i], 2, replace=False)
            y = sbx_pm(X[k:k + 1], X[l:l + 1], LO, HI, rng)[rng.integers(2)]
            fy = F(y)[0]; z = np.minimum(z, fy)
            gy = (Wz[B[i]] * np.abs(fy - z)).max(1); gx = (Wz[B[i]] * np.abs(C[B[i]] - z)).max(1)
            upd = B[i][gy <= gx]; X[upd] = y; C[upd] = fy
            if F.n >= maxFE: break
    C = C[nondominated(C)]
    while len(C) > cap:                       # same archive size as the others (N = 105 when M = 3)
        C = np.delete(C, int(np.argmin(_crowd(C))), 0)
    return C


ALGS = {'mogwo': mogwo, 'mopso': mopso, 'nsga2': nsga2, 'moead': moead}
