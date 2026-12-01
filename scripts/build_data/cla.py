"""Critical Line Algorithm (Markowitz) for the long-only mean-variance frontier,
following Bailey and Lopez de Prado (2013). Returns the turning (corner) portfolios;
between two consecutive corners the efficient weights are a linear interpolation."""
import numpy as np

class CLA:
    def __init__(self, mean, covar, lB, uB):
        self.mean = np.asarray(mean, float).reshape(-1, 1)
        self.covar = np.asarray(covar, float)
        self.lB = np.asarray(lB, float).reshape(-1, 1); self.uB = np.asarray(uB, float).reshape(-1, 1)
        self.w, self.l, self.f = [], [], []

    def solve(self):
        f, w = self.init_algo()
        self.w.append(w.copy()); self.l.append(None); self.f.append(f[:])
        for _ in range(20 * self.mean.shape[0] + 100):
            l_in, i_in, bi_in = None, None, None
            if len(f) > 1:
                cF, cFB, mF, wB = self.mats(f); inv = np.linalg.inv(cF)
                for j, i in enumerate(f):
                    l, bi = self.lam(inv, cFB, mF, wB, j, [self.lB[i, 0], self.uB[i, 0]])
                    if l is None or (self.l[-1] is not None and l > self.l[-1] * (1 + 1e-9)): continue
                    if l_in is None or l > l_in: l_in, i_in, bi_in = l, i, bi
            l_out, i_out = None, None
            if len(f) < self.mean.shape[0]:
                for i in self.getB(f):
                    cF, cFB, mF, wB = self.mats(f + [i]); inv = np.linalg.inv(cF)
                    l, bi = self.lam(inv, cFB, mF, wB, mF.shape[0] - 1, self.w[-1][i, 0])
                    if l is None: continue
                    # strict decrease (with a relative tolerance) avoids re-entering an asset that has just
                    # left at the same lambda, which makes the plain algorithm cycle on near-degenerate data
                    if (self.l[-1] is None or l < self.l[-1] * (1 - 1e-9)) and (l_out is None or l > l_out): l_out, i_out = l, i
            if (l_in is None or l_in < 0) and (l_out is None or l_out < 0):
                self.l.append(0.0)
                cF, cFB, mF, wB = self.mats(f); inv = np.linalg.inv(cF)
                mF = np.zeros(mF.shape)
            else:
                if l_out is None or (l_in is not None and l_in > l_out):
                    self.l.append(l_in); f.remove(i_in); w[i_in] = bi_in
                else:
                    self.l.append(l_out); f.append(i_out)
                cF, cFB, mF, wB = self.mats(f, w); inv = np.linalg.inv(cF)
            wF = self.computeW(inv, cFB, mF, wB, self.l[-1])
            for j, i in enumerate(f): w[i] = wF[j]
            self.w.append(w.copy()); self.f.append(f[:])
            if self.l[-1] == 0: break
        else:
            raise RuntimeError('critical line algorithm did not reach the minimum-variance portfolio')
        return self

    def init_algo(self):
        order = np.argsort(-self.mean[:, 0], kind='stable')
        w = self.lB.copy()
        for a in order:
            w[a] = self.uB[a]
            if w.sum() >= 1:
                w[a] += 1 - w.sum(); return [int(a)], w
        raise ValueError('infeasible bounds')

    def getB(self, f): return [i for i in range(self.mean.shape[0]) if i not in f]

    def mats(self, f, w=None):
        b = self.getB(f)
        cF = self.covar[np.ix_(f, f)]; mF = self.mean[f]
        cFB = self.covar[np.ix_(f, b)]; wB = (self.w[-1] if w is None else w)[b]
        return cF, cFB, mF, wB

    def computeW(self, inv, cFB, mF, wB, l):
        o = np.ones(mF.shape)
        g1 = (o.T @ inv @ mF).item(); g2 = (o.T @ inv @ o).item()
        if wB.size == 0:
            g = -l * g1 / g2 + 1 / g2; w1 = 0
        else:
            oB = np.ones(wB.shape); g3 = (oB.T @ wB).item()
            w1 = inv @ cFB @ wB; g4 = (o.T @ w1).item()
            g = -l * g1 / g2 + (1 - g3 + g4) / g2
        return -w1 + g * (inv @ o) + l * (inv @ mF)

    def lam(self, inv, cFB, mF, wB, i, bi):
        o = np.ones(mF.shape)
        c1 = (o.T @ inv @ o).item(); c2 = inv @ mF; c3 = (o.T @ inv @ mF).item(); c4 = inv @ o
        c = -c1 * c2[i, 0] + c3 * c4[i, 0]
        if abs(c) < 1e-15: return None, None
        if isinstance(bi, list): bi = bi[1] if c > 0 else bi[0]
        if wB.size == 0: return float((c4[i, 0] - c1 * bi) / c), bi
        oB = np.ones(wB.shape); l1 = (oB.T @ wB).item()
        l3 = inv @ cFB @ wB; l2 = (o.T @ l3).item()
        return float(((1 - l1 + l2) * c4[i, 0] - c1 * (bi + l3[i, 0])) / c), bi


def frontier(mean, covar, npts=2000):
    """npts efficient points (mean return, variance), from the maximum return down to the
    minimum-variance portfolio, equally spaced in mean return (as the OR-Library portef files)."""
    n = len(mean); c = CLA(mean, covar, np.zeros(n), np.ones(n)).solve()
    W = np.hstack(c.w).T                     # corners, decreasing return
    R = W @ np.asarray(mean)
    targets = np.linspace(R[0], R[-1], npts)
    out = []
    for r in targets:
        k = np.searchsorted(-R, -r, side='right') - 1; k = min(max(k, 0), len(R) - 2)
        t = 0.0 if R[k] == R[k + 1] else (R[k] - r) / (R[k] - R[k + 1])
        w = (1 - t) * W[k] + t * W[k + 1]
        out.append((w @ mean, w @ covar @ w))
    return np.array(out), W
