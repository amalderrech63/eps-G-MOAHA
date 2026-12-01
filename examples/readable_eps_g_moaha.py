"""
eps-guided MOAHA  --  a simple, commented version for reading
=============================================================

This file explains HOW the proposed algorithm works, step by step.
It gives EXACTLY the same results as the version used in the experiments
(algorithms/emoaha.py with E2=True, B=True); this was checked with the same random seeds
(see the test at the end of the file).

The algorithm = MOAHA of Zhao et al. (2022)  +  two new components:
    (A) an archive managed by an adaptive epsilon-grid        -> function update_archive()
    (B) a leader chosen from the least crowded epsilon-boxes  -> function choose_leaders()

Notation
    X[i]  : position (decision vector) of hummingbird i       (N x D matrix)
    C[i]  : objective values of hummingbird i                  (N x M matrix)
    AX,AC : positions and objectives of the archive members
    VT    : visit table (N x N)
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from epsgmoaha.algorithms.zhao_core import determine_domination, nds_fronts, space_bound, decd


# =====================================================================================
#  (A)  ARCHIVE WITH AN ADAPTIVE EPSILON-GRID
# =====================================================================================
class EpsGrid:
    """Remembers the current value of epsilon and the normalisation of the last archive."""

    def __init__(self, capacity=100, eps=0.01):
        self.capacity = capacity      # wanted archive size N_A (100)
        self.eps = eps                # size of a box, in normalised objectives (starts at 0.01)
        self.lo = None                # min of each objective in the archive   (for normalisation)
        self.rng = None               # range of each objective in the archive (for normalisation)

    def boxes(self, C):
        """Box index of each objective vector: floor( normalised objective / eps )."""
        return np.floor((C - self.lo) / self.rng / self.eps).astype(np.int64)


def one_solution_per_box(X, C, eps):
    """Put the solutions in eps-boxes and keep ONE solution per box:
       the one closest to the lower corner of its box. Then remove dominated ones."""
    lo, hi = C.min(0), C.max(0)
    rng = np.where(hi - lo > 0, hi - lo, 1.0)
    Z = (C - lo) / rng                                   # 1) normalise every objective to [0, 1]
    B = np.floor(Z / eps).astype(np.int64)               # 2) box of each solution
    dist = np.linalg.norm(Z - B * eps, axis=1)           # 3) distance to the lower corner of its box
    order = np.lexsort((dist,) + tuple(B.T[::-1]))       #    sort by box, then by distance
    Bs = B[order]
    first_in_box = np.ones(len(order), bool)
    first_in_box[1:] = np.any(Bs[1:] != Bs[:-1], axis=1)
    keep = order[first_in_box]                           # 4) the best solution of each box
    X, C = X[keep], C[keep]
    nd = ~determine_domination(C)                        # 5) remove Pareto-dominated solutions
    return X[nd], C[nd]                                  #    (no "box-dominance": see the paper)


def update_archive(grid, AX, AC, newX, newC):
    """Add new solutions to the archive and ADAPT EPSILON so that the archive keeps ~100 solutions.

    How epsilon adapts (the idea): count how many boxes are occupied with the current eps.
        - too many  (> 100)  -> boxes are too small  -> make them bigger:  eps = eps * 1.1
        - too few   (< 90)   -> boxes are too big    -> make them smaller: eps = eps / 1.1
        - between 90 and 100 -> eps is good, stop.
    At most 30 adjustments per iteration. eps is KEPT for the next iteration, so it follows
    the search: at the start the front is rough and eps settles at some value; as the front
    becomes longer and better, eps changes so that ~100 boxes stay occupied.
    """
    X = np.vstack([AX, newX]); C = np.vstack([AC, newC])
    nd = ~determine_domination(C)                        # only non-dominated solutions can enter
    X, C = X[nd], C[nd]
    if len(C) <= 1:                                      # (special case: a single solution)
        grid.lo, grid.rng = C.min(0), np.ones(C.shape[1])
        return X, C

    for _ in range(30):                                  # ----- adapt epsilon -----
        FX, FC = one_solution_per_box(X, C, grid.eps)
        if len(FC) > grid.capacity:                      # too many boxes -> bigger boxes
            grid.eps *= 1.1
        elif len(FC) < 0.9 * grid.capacity and grid.eps > 1e-6:   # too few boxes -> smaller boxes
            grid.eps /= 1.1
        else:
            break                                        # between 90 and 100: good
        if len(FC) < 0.9 * grid.capacity and len(C) < 0.9 * grid.capacity:
            break                                        # not enough solutions to fill 90 boxes

    FX, FC = one_solution_per_box(X, C, grid.eps)        # final archive with the final eps
    if len(FC) > grid.capacity:                          # safety net (rare): Zhao's DECD truncation
        FX, FC = decd(FX, FC, len(FC) - grid.capacity)
    grid.lo = FC.min(0)                                  # remember the normalisation of this archive
    grid.rng = np.where(FC.max(0) - FC.min(0) > 0, FC.max(0) - FC.min(0), 1.0)
    return FX, FC


# =====================================================================================
#  (B)  LEADERS = ARCHIVE MEMBERS IN THE LEAST CROWDED EPSILON-BOXES
# =====================================================================================
def choose_leaders(grid, AC, rng, share=0.3):
    """Density of a member = number of archive members in the 3x3 (or 3x3x3) boxes around it.
       Leaders = the 30% members with the LOWEST density (they border the gaps of the front)."""
    B = grid.boxes(AC)
    neighbours = np.abs(B[:, None] - B[None]).max(axis=2) <= 1      # boxes at distance <= 1
    density = neighbours.sum(axis=1)
    score = -density + 1e-6 * rng.random(len(AC))                   # tiny random number: breaks ties
    n_leaders = max(1, int(np.ceil(share * len(AC))))
    return np.argsort(-score, kind='stable')[:n_leaders]             # indices of the least crowded


# =====================================================================================
#  THE ALGORITHM
# =====================================================================================
def direction_vector(D, rng):
    """Flight pattern of AHA: which dimensions move (1) and which stay (0)."""
    d = np.zeros(D); r = rng.random()
    if r < 1 / 3:                                        # diagonal flight: k random dimensions
        k = int(np.ceil(rng.random() * (D - 2) + 1)) if D >= 3 else int(np.ceil(rng.random() * (D - 1) + 1))
        d[rng.permutation(D)[:k]] = 1
    elif r > 2 / 3:                                      # omnidirectional flight: all dimensions
        d[:] = 1
    else:                                                # axial flight: one dimension
        d[int(np.ceil(rng.random() * D)) - 1] = 1
    return d


def eps_moaha(F, LO, HI, D, rng, N=100, capacity=100, maxFE=100_000, p_leader=0.5, share=0.3):
    """F: objective function (rows of X -> rows of objectives); LO, HI: bounds; D: dimension."""
    nFE = 0
    def evaluate(X):
        nonlocal nFE
        X = np.atleast_2d(X); nFE += len(X); return F(X)

    # ---------- initialisation ----------
    X = rng.random((N, D)) * (HI - LO) + LO              # random food sources
    C = evaluate(X)
    grid = EpsGrid(capacity)
    nd = ~determine_domination(C)
    AX, AC = update_archive(grid, X[nd][:0], C[nd][:0], X[nd], C[nd])   # first archive
    VT = np.zeros((N, N)); np.fill_diagonal(VT, np.nan)  # visit table

    it = 0
    while True:
        it += 1
        candX, candC = [], []                            # solutions to offer to the archive
        fronts = nds_fronts(C)                           # non-dominated sorting of the population
        front_of = np.empty(N, int)
        for k, f in enumerate(fronts): front_of[f] = k
        leaders = choose_leaders(grid, AC, rng, share)   # (B) least crowded archive members

        for i in range(N):
            d = direction_vector(D, rng)
            guided = rng.random() < 0.5
            target = None
            if guided:                                   # ===== GUIDED FORAGING =====
                if rng.random() < p_leader:              # (B) NEW: follow an archive leader
                    L = AX[leaders[rng.integers(len(leaders))]]
                    v = L + rng.standard_normal() * d * (L - X[i])
                else:                                    # MOAHA: follow the visit table
                    row = VT[i]; best = np.flatnonzero(row == np.nanmax(row)); target = best[0]
                    if len(best) > 1:                    # ties: a random non-dominated one
                        ok = np.flatnonzero(~determine_domination(C[best]))
                        if len(ok): target = best[ok[rng.integers(len(ok))]]
                    v = X[target] + rng.standard_normal() * d * (X[target] - X[i])
            else:                                        # ===== TERRITORIAL FORAGING =====
                if rng.random() > 0.5:
                    v = X[i] + rng.standard_normal() * d * X[i]
                else:
                    v = X[i] + rng.standard_normal() * d * AX[rng.integers(len(AX))]
            v = space_bound(v, HI, LO, rng)              # bring v back inside the bounds
            cv = evaluate(v)[0]

            # ----- acceptance (MOAHA): compare v with the members of the front of X[i] -----
            members = C[np.asarray(fronts[front_of[i]])]
            v_better = np.all(cv <= members, 1) & np.any(cv < members, 1)
            v_worse = np.all(members <= cv, 1) & np.any(members < cv, 1)
            hit = v_better | v_worse; flag = 0
            if hit.any():
                k = hit.argmax(); flag = 1 if v_better[k] else -1
            # accept if v dominates (flag 1), or with probability 0.5 if non-dominated (flag 0)
            if flag == 1 or (rng.random() > 0.5 and flag == 0):
                candX.append(X[i].copy()); candC.append(C[i].copy())
                X[i], C[i] = v, cv
                VT[i] += 1
                if target is not None: VT[i, target] = 0
                VT[:, i] = np.nanmax(VT, 1) + 1; VT[i, i] = np.nan   # new source: least recently visited
            else:
                VT[i] += 1
                if target is not None: VT[i, target] = 0
                candX.append(v); candC.append(cv)

        # ---------- migration every 2N iterations: worst front goes to random places ----------
        if it % (2 * N) == 0:
            for k in nds_fronts(C)[-1]:
                X[k] = rng.random(D) * (HI - LO) + LO
                VT[k] += 1; VT[:, k] = np.nanmax(VT, 1) + 1; VT[k, k] = np.nan
                C[k] = evaluate(X[k][None])[0]

        # ---------- (A) archive update with the adaptive epsilon-grid ----------
        PX = np.vstack([np.array(candX).reshape(-1, D), X])
        PC = np.vstack([np.array(candC).reshape(-1, C.shape[1]), C])
        nd = ~determine_domination(PC)
        AX, AC = update_archive(grid, AX, AC, PX[nd], PC[nd])

        if nFE >= maxFE:                                 # budget reached
            return AC


# =====================================================================================
#  TEST: same results as the version used in the experiments
# =====================================================================================
if __name__ == '__main__':
    from epsgmoaha import config as ex
    from epsgmoaha.algorithms.emoaha import emoaha
    for prob in ['UF1', 'DTLZ2', 'PORT1']:
        D, lo, hi, f = ex.make_problem(prob)
        a = eps_moaha(f, lo, hi, D, np.random.default_rng(7), maxFE=20_000)
        b = emoaha(f, lo, hi, D, np.random.default_rng(7), E=False, L=False, E2=True, B=True, maxFE=20_000)
        same = a.shape == b.shape and np.array_equal(a, b)
        print(f'{prob:6s} archive {len(a):3d} solutions   identical to the experiment version: {same}')
