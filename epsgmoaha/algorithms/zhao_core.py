"""Faithful Python port of Zhao et al. (2022) MOAHA, File Exchange 113535 v1.0.0
(MOAHA.m, DECD.m, DetermineDomination.m, NonDominatedSorting.m, SpaceBound.m).
Quirks of the original are kept on purpose (see comments)."""
import numpy as np


def dominates(a, b):
    return np.all(a <= b) and np.any(a < b)


def determine_domination_loop(C):
    """Reference (slow) version, used only to test the vectorised one."""
    n = len(C); dom = np.zeros(n, bool)
    for i in range(n):
        for j in range(i + 1, n):
            if dominates(C[i], C[j]):
                dom[j] = True
            elif dominates(C[j], C[i]):
                dom[i] = True
                break
            elif np.all(C[i] == C[j]):
                dom[i] = True
    return dom


def determine_domination(C):
    """DetermineDomination.m incl. its `break` (row i stops at the first j>i dominating i)
    and duplicate removal. Vectorised; identical output to determine_domination_loop."""
    n = len(C)
    if n == 0: return np.zeros(0, bool)
    le = np.all(C[:, None] <= C[None], 2); lt = np.any(C[:, None] < C[None], 2)
    Dm = le & lt                                   # Dm[i,j]: i dominates j
    Eq = np.all(C[:, None] == C[None], 2)
    idx = np.arange(n); upper = idx[None, :] > idx[:, None]
    hit = Dm.T & upper                             # hit[i,j]: j>i and j dominates i
    has = hit.any(1); b = np.where(has, hit.argmax(1), n)   # first breaking j
    before = upper & (idx[None, :] < b[:, None])   # j in (i, b_i)
    markj = (Dm & before & ~Dm.T).any(0)           # j dominated by i before the break
    dupi = (Eq & before).any(1)
    return markj | has | dupi


def nds_fronts(C):
    """NonDominatedSorting.m -> list of fronts (0-based indices), same order as the original."""
    n = len(C)
    le = np.all(C[:, None] <= C[None], 2); lt = np.any(C[:, None] < C[None], 2); D = le & lt
    cnt = D.sum(0).astype(int); F = [[i for i in range(n) if cnt[i] == 0]]
    k = 0
    while True:
        Q = []
        for i in F[k]:
            for j in np.flatnonzero(D[i]):
                cnt[j] -= 1
                if cnt[j] == 0: Q.append(j)
        if not Q: break
        F.append(Q); k += 1
    return F


def space_bound(x, up, low, rng):
    if rng.random() > 0.5:
        S = (x > up) | (x < low)
        return np.where(S, rng.random(len(x)) * (up - low) + low, x)
    return np.minimum(np.maximum(x, low), up)


def decd(AX, AC, Ex):
    """DECD.m, incl. the partial update of D (only the two neighbours along objective 1)."""
    C = AC.copy(); X = AX.copy(); n, m = C.shape
    SI = np.argsort(C, axis=0, kind='stable'); SC = np.take_along_axis(C, SI, 0)
    RSI = np.argsort(SI, axis=0, kind='stable')
    d = np.zeros((n, m))
    with np.errstate(divide='ignore', invalid='ignore'):
        for j in range(m):
            rngj = abs(SC[0, j] - SC[-1, j])
            for i in range(1, n - 1):
                d[SI[i, j], j] = abs(SC[i + 1, j] - SC[i - 1, j]) / rngj
            d[SI[0, j], j] = np.inf; d[SI[-1, j], j] = np.inf
    Dv = d.sum(1)
    for _ in range(Ex):
        if np.all(np.isnan(Dv)): delid = 0
        else: delid = int(np.nanargmin(Dv))                       # MATLAB min ignores NaN, first index
        delidx = RSI[delid].copy()                                 # 0-based positions
        C = np.delete(C, delid, 0); X = np.delete(X, delid, 0); d = np.delete(d, delid, 0); Dv = np.delete(Dv, delid)
        SI = np.argsort(C, axis=0, kind='stable'); SC = np.take_along_axis(C, SI, 0)
        RSI = np.argsort(SI, axis=0, kind='stable'); nn = len(C)
        with np.errstate(divide='ignore', invalid='ignore'):
            for j in range(m):
                p = delidx[j] + 1                                  # back to MATLAB 1-based position
                rngj = abs(SC[0, j] - SC[-1, j])
                if p - 1 >= 1:
                    # NOTE: when the deleted point was last in this objective (p = nn+1) the original
                    # MATLAB indexes SortedC(nn+1) and stops with an error; the neighbour is now the
                    # boundary point, so it gets an infinite distance (same rule as the other boundaries).
                    if 2 < p and p - 1 < nn: d[SI[p - 2, j], j] = abs(SC[p - 1, j] - SC[p - 3, j]) / rngj
                    else: d[SI[p - 2, j], j] = np.inf
                if p < nn:
                    d[SI[p - 1, j], j] = abs(SC[p, j] - SC[p - 2, j]) / rngj
                elif p - 1 < nn:
                    d[SI[p - 1, j], j] = np.inf
        p = delidx[0] + 1
        if p - 1 < nn: Dv[SI[p - 1, 0]] = d[SI[p - 1, 0]].sum()
        if p - 2 >= 0: Dv[SI[p - 2, 0]] = d[SI[p - 2, 0]].sum()
    return X, C


def moaha_zhao(F, LO, HI, D, rng, nPop=100, MaxIt=1000, ArchiveSize=100):
    X = rng.random((nPop, D)) * (HI - LO) + LO; C = F(X)
    nd = ~determine_domination(C); AX, AC = X[nd].copy(), C[nd].copy()
    VT = np.zeros((nPop, nPop)); np.fill_diagonal(VT, np.nan)
    for It in range(1, MaxIt + 1):
        tX, tC = [], []
        Fr = nds_fronts(C); front_of = np.empty(nPop, int)
        for k, f in enumerate(Fr): front_of[f] = k
        for i in range(nPop):
            dv = np.zeros(D); r = rng.random()
            if r < 1 / 3:
                k = int(np.ceil(rng.random() * (D - 2) + 1)) if D >= 3 else int(np.ceil(rng.random() * (D - 1) + 1))
                dv[rng.permutation(D)[:k]] = 1
            elif r > 2 / 3: dv[:] = 1
            else: dv[int(np.ceil(rng.random() * D)) - 1] = 1
            guided = rng.random() < 0.5
            if guided:
                row = VT[i]; mx = np.nanmax(row); MUT = np.flatnonzero(row == mx); tgt = MUT[0]
                if len(MUT) > 1:
                    domm = determine_domination(C[MUT]); ndm = np.flatnonzero(~domm)
                    if len(ndm): tgt = MUT[ndm[rng.integers(len(ndm))]]
                xn = X[tgt] + rng.standard_normal() * dv * (X[tgt] - X[i])
            else:
                if rng.random() > 0.5: xn = X[i] + rng.standard_normal() * dv * X[i]
                else: xn = X[i] + rng.standard_normal() * dv * AX[rng.integers(len(AX))]
            xn = space_bound(xn, HI, LO, rng); cn = F(xn[None])[0]
            fm = np.asarray(Fr[front_of[i]])                        # stale fronts, current members (as original)
            Cm = C[fm]; a = np.all(cn <= Cm, 1) & np.any(cn < Cm, 1); b = np.all(Cm <= cn, 1) & np.any(Cm < cn, 1)
            hit = a | b; flag = 0
            if hit.any():
                k = hit.argmax(); flag = 1 if a[k] else -1
            if flag == 1 or (rng.random() > 0.5 and flag == 0):
                tX.append(X[i].copy()); tC.append(C[i].copy()); X[i], C[i] = xn, cn
                VT[i] += 1
                if guided: VT[i, tgt] = 0
                VT[:, i] = np.nanmax(VT, 1) + 1; VT[i, i] = np.nan
            else:
                VT[i] += 1
                if guided: VT[i, tgt] = 0
                tX.append(xn); tC.append(cn)
        if It % (2 * nPop) == 0:
            Fr = nds_fronts(C)
            for k in Fr[-1]:
                X[k] = rng.random(D) * (HI - LO) + LO
                VT[k] += 1; VT[:, k] = np.nanmax(VT, 1) + 1; VT[k, k] = np.nan
                C[k] = F(X[k][None])[0]
        PX = np.vstack([np.array(tX).reshape(-1, D), X]); PC = np.vstack([np.array(tC).reshape(-1, C.shape[1]), C])
        nd = ~determine_domination(PC)
        AX = np.vstack([AX, PX[nd]]); AC = np.vstack([AC, PC[nd]])
        nd = ~determine_domination(AC); AX, AC = AX[nd], AC[nd]
        if len(AC) > ArchiveSize:
            AX, AC = decd(AX, AC, len(AC) - ArchiveSize)
    return AC
