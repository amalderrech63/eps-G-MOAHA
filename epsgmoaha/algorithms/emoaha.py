"""New version: Zhao et al. (2022) MOAHA framework + switchable components of our method.

  E : Pareto-adaptive epsilon-box archive (Hernandez-Diaz et al., 2007 style) on objectives
      normalised by the running ideal/nadir of the archive. epsilon is adapted every iteration
      so that the archive holds about `cap` boxes; one solution per box (closest to the box's
      lower corner). Replaces non-dominated archive + DECD.
  L : archive-guided leader. In guided foraging, with probability pL the target is an archive
      member drawn from the fraction `top` of least crowded members, instead of the visit-table
      target. The visit table is kept otherwise. With L alone, crowding is measured by the
      crowding distance (MOAHA+CDL of the ablation study).
  B : box density used by the leader: number of archive members in the 3^M neighbouring boxes
      of the epsilon grid (Section 4.3 of the paper); implies the grid archive and the leader.
The method of the paper, epsG-MOAHA, is E2=True, B=True (see ALGORITHMS in config.py).
With E=False, L=False this is exactly MOAHA of Zhao et al. (2022).
"""
import numpy as np
from .zhao_core import determine_domination, nds_fronts, space_bound, decd


class _Counter:
    def __init__(self, F): self.F, self.n = F, 0
    def __call__(self, X):
        X = np.atleast_2d(X); self.n += len(X); return self.F(X)


def crowding(C):
    n, m = C.shape
    if n <= 2: return np.full(n, np.inf)
    d = np.zeros(n)
    for k in range(m):
        o = np.argsort(C[:, k], kind='stable'); c = C[o, k]; r = c[-1] - c[0]
        dk = np.zeros(n); dk[o[0]] = dk[o[-1]] = np.inf
        if r > 0: dk[o[1:-1]] = (c[2:] - c[:-2]) / r
        d += dk
    return d


class EpsArchive:
    def __init__(self, cap, eps0=0.01, boxdom=True, fill=False):
        self.cap, self.eps, self.boxdom, self.fill = cap, eps0, boxdom, fill

    def _filter(self, X, C, eps):
        lo, hi = C.min(0), C.max(0); rg = np.where(hi - lo > 0, hi - lo, 1.0)
        self.lo, self.rg = lo, rg
        Z = (C - lo) / rg
        B = np.floor(Z / eps).astype(np.int64)
        # one representative per box: closest (Euclidean) to the box's lower corner
        dist = np.linalg.norm(Z - B * eps, axis=1)
        order = np.lexsort((dist,) + tuple(B.T[::-1]))
        Bs = B[order]; first = np.ones(len(order), bool); first[1:] = np.any(Bs[1:] != Bs[:-1], 1)
        keep = order[first]
        B = B[keep]; X, C = X[keep], C[keep]
        # remove boxes that are box-dominated, then Pareto-dominated representatives
        if self.boxdom:   # E : epsilon-box dominance (can collapse onto front edges for M >= 3)
            le = np.all(B[:, None] <= B[None], 2); lt = np.any(B[:, None] < B[None], 2)
            bd = (le & lt).any(0)
            X, C = X[~bd], C[~bd]
        # E2: no box dominance, the grid only limits density (one solution per box)
        nd = ~determine_domination(C)
        return X[nd], C[nd]

    def update(self, AX, AC, NX, NC):
        X = np.vstack([AX, NX]); C = np.vstack([AC, NC])
        nd = ~determine_domination(C); X, C = X[nd], C[nd]
        if len(C) <= 1:
            self.lo, self.rg = C.min(0), np.ones(C.shape[1])   # grid still defined for a 1-point archive
            return X, C
        # adapt epsilon: shrink while too few, grow while too many (bounded number of steps)
        for _ in range(30):
            FX, FC = self._filter(X, C, self.eps)
            if self.fill:   # F: refine epsilon until >= cap boxes (if possible), DECD then trims to exactly cap
                if len(FC) < self.cap and len(C) > len(FC) and self.eps > 1e-6: self.eps /= 1.1; continue
                if len(FC) > 1.5 * self.cap: self.eps *= 1.1; continue
                break
            if len(FC) > self.cap: self.eps *= 1.1
            elif len(FC) < 0.9 * self.cap and self.eps > 1e-6: self.eps /= 1.1
            else: break
            if len(FC) < 0.9 * self.cap and len(C) < 0.9 * self.cap: break   # not enough points anyway
        FX, FC = self._filter(X, C, self.eps)
        if len(FC) > self.cap: FX, FC = decd(FX, FC, len(FC) - self.cap)
        self.lo, self.rg = FC.min(0), np.where(FC.max(0) - FC.min(0) > 0, FC.max(0) - FC.min(0), 1.0)
        return FX, FC

    def boxes(self, C):
        return np.floor((C - self.lo) / self.rg / self.eps).astype(np.int64)


def emoaha(F, LO, HI, D, rng, E=True, L=True, E2=False, K=False, B=False, P=False, FILL=False, T=False, nPop=100, MaxIt=10**9, cap=100, pL=0.5, top=0.3, maxFE=100_000):
    F = _Counter(F)
    X = rng.random((nPop, D)) * (HI - LO) + LO; C = F(X)
    nd = ~determine_domination(C); AX, AC = X[nd].copy(), C[nd].copy()
    E = E or E2 or B or P          # B and P need the epsilon grid of the archive
    L = L or B
    arch = EpsArchive(cap, boxdom=not (E2 or B or P), fill=FILL) if E else None
    if E: AX, AC = arch.update(AX[:0], AC[:0], AX, AC)
    VT = np.zeros((nPop, nPop)); np.fill_diagonal(VT, np.nan)
    for It in range(1, MaxIt + 1):
        tX, tC = [], []
        Fr = nds_fronts(C); front_of = np.empty(nPop, int)
        for k, f in enumerate(Fr): front_of[f] = k
        if L:
            if B and len(AC) > 1:   # B: epsilon-box density = archive members in the 3^M neighbouring boxes
                BA = arch.boxes(AC)
                cheb = np.abs(BA[:, None] - BA[None]).max(2)
                if T:   # T: ties in box density broken by crowding distance (lexicographic)
                    cr = crowding(AC); cr = np.where(np.isinf(cr), 1e9, cr)
                    cdA = -(cheb <= 1).sum(1) * 1e12 + cr
                else:
                    cdA = -(cheb <= 1).sum(1) + 1e-6 * rng.random(len(AC))    # fewer neighbours = sparser (random tie-break)
            elif K and len(AC) > 1:   # K: density = distance to nearest neighbour in normalised objective space
                lo_, hi_ = AC.min(0), AC.max(0); Zn = (AC - lo_) / np.where(hi_ - lo_ > 0, hi_ - lo_, 1)
                dd = np.sqrt(((Zn[:, None] - Zn[None]) ** 2).sum(2)); np.fill_diagonal(dd, np.inf); cdA = dd.min(1)
            else:
                cdA = crowding(AC)
            sparse = np.argsort(-cdA, kind='stable')[:max(1, int(np.ceil(top * len(AC))))]
        if P:
            occ = set(map(tuple, arch.boxes(AC)))
        for i in range(nPop):
            dv = np.zeros(D); r = rng.random()
            if r < 1 / 3:
                k = int(np.ceil(rng.random() * (D - 2) + 1)) if D >= 3 else int(np.ceil(rng.random() * (D - 1) + 1))
                dv[rng.permutation(D)[:k]] = 1
            elif r > 2 / 3: dv[:] = 1
            else: dv[int(np.ceil(rng.random() * D)) - 1] = 1
            guided = rng.random() < 0.5; tgt = None
            if guided:
                if L and rng.random() < pL:
                    lead = AX[sparse[rng.integers(len(sparse))]]
                    xn = lead + rng.standard_normal() * dv * (lead - X[i])
                else:
                    row = VT[i]; mx = np.nanmax(row); MUT = np.flatnonzero(row == mx); tgt = MUT[0]
                    if len(MUT) > 1:
                        ndm = np.flatnonzero(~determine_domination(C[MUT]))
                        if len(ndm): tgt = MUT[ndm[rng.integers(len(ndm))]]
                    xn = X[tgt] + rng.standard_normal() * dv * (X[tgt] - X[i])
            else:
                if rng.random() > 0.5: xn = X[i] + rng.standard_normal() * dv * X[i]
                else: xn = X[i] + rng.standard_normal() * dv * AX[rng.integers(len(AX))]
            xn = space_bound(xn, HI, LO, rng); cn = F(xn[None])[0]
            fm = np.asarray(Fr[front_of[i]]); Cm = C[fm]
            a = np.all(cn <= Cm, 1) & np.any(cn < Cm, 1); b = np.all(Cm <= cn, 1) & np.any(Cm < cn, 1)
            hit = a | b; flag = 0
            if hit.any(): k = hit.argmax(); flag = 1 if a[k] else -1
            if P and flag == 0:     # P: epsilon-novelty acceptance (new box -> accept, else coin flip)
                accept = tuple(arch.boxes(cn[None])[0]) not in occ or rng.random() > 0.5
            else:
                accept = flag == 1 or (rng.random() > 0.5 and flag == 0)
            if accept:
                tX.append(X[i].copy()); tC.append(C[i].copy()); X[i], C[i] = xn, cn
                VT[i] += 1
                if tgt is not None: VT[i, tgt] = 0
                VT[:, i] = np.nanmax(VT, 1) + 1; VT[i, i] = np.nan
            else:
                VT[i] += 1
                if tgt is not None: VT[i, tgt] = 0
                tX.append(xn); tC.append(cn)
        if It % (2 * nPop) == 0:
            Fr = nds_fronts(C)
            for k in Fr[-1]:
                X[k] = rng.random(D) * (HI - LO) + LO
                VT[k] += 1; VT[:, k] = np.nanmax(VT, 1) + 1; VT[k, k] = np.nan
                C[k] = F(X[k][None])[0]
        PX = np.vstack([np.array(tX).reshape(-1, D), X]); PC = np.vstack([np.array(tC).reshape(-1, C.shape[1]), C])
        nd = ~determine_domination(PC)
        if E:
            AX, AC = arch.update(AX, AC, PX[nd], PC[nd])
        else:
            AX = np.vstack([AX, PX[nd]]); AC = np.vstack([AC, PC[nd]])
            nd = ~determine_domination(AC); AX, AC = AX[nd], AC[nd]
            if len(AC) > cap: AX, AC = decd(AX, AC, len(AC) - cap)
        if F.n >= maxFE: break              # same stopping rule as the competitors
    return AC
