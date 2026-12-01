"""Builds the two recent portfolio instances of the paper (PORT6, PORT7) in the OR-Library format.

Usage (from the repository root):
    python scripts/build_data/build_new_data.py 49_Industry_Portfolios_Daily.csv Europe_25_Portfolios_ME_BE-ME_Daily.csv

PORT6: 49 Fama-French industry portfolios (value-weighted daily returns, Kenneth R. French Data Library),
       compounded into calendar weeks (Monday-Friday), 4 Oct 2021 - 25 Sep 2026: 260 weekly returns.
PORT7: 25 European portfolios formed on size and book-to-market (value-weighted daily returns in US dollars,
       Kenneth R. French Data Library, Developed Market Returns), same weeks as PORT6: 260 weekly returns.
For each instance: mean and standard deviation of the weekly returns (sample, ddof=1) and correlations,
written as portK.txt; the unconstrained long-only efficient frontier (2000 points, equally spaced in
mean return) computed with the critical line algorithm (cla.py), written as portefK.txt.
(During the experiments the European instance was stored as PORT8; its random seeds are kept, see
epsgmoaha/config.py.)
"""
import sys, os, io
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import cla
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from epsgmoaha.problems.portfolio import load_orlib


def ff_weekly(path):
    """Value-weighted daily returns of a Fama-French file, compounded into calendar weeks."""
    L = open(path, encoding='latin-1').read().splitlines()
    s = [i for i, l in enumerate(L) if 'Average Value Weighted Returns -- Daily' in l][0]
    e = [i for i, l in enumerate(L) if 'Average Equal Weighted Returns -- Daily' in l][0]
    d = pd.read_csv(io.StringIO('\n'.join(L[s + 1:e]).strip()), skipinitialspace=True)
    d = d.rename(columns={d.columns[0]: 'date'}); d = d[d.date.astype(str).str.strip().str.len() == 8]
    d['date'] = pd.to_datetime(d.date.astype(str).str.strip(), format='%Y%m%d')
    w = d.set_index('date').astype(float).loc['2021-10-04':'2026-09-25']
    assert (w <= -99).sum().sum() == 0, 'missing values in the window'
    return (1 + w / 100).groupby(pd.Grouper(freq='W-FRI')).prod() - 1

def write(k, r, out):
    R = r.values; mu = R.mean(0); sd = R.std(0, ddof=1); C = np.corrcoef(R.T); n = len(mu)
    with open(os.path.join(out, f'port{k}.txt'), 'w') as fh:
        fh.write(f' {n}\n')
        for i in range(n): fh.write(f' {mu[i]:.10f} {sd[i]:.10f}\n')
        for i in range(n):
            for j in range(i, n): fh.write(f' {i + 1} {j + 1} {C[i, j]:.10f}\n')
    mu, S = load_orlib(os.path.join(out, f'port{k}.txt'))       # the frontier uses exactly what the algorithms read
    F, W = cla.frontier(mu, S, 2000)
    np.savetxt(os.path.join(out, f'portef{k}.txt'), F, fmt=' %.10f')
    pd.Series(r.columns, name='asset').to_csv(os.path.join(out, f'assets{k}.csv'), index_label='index')
    print(f'PORT{k}: {n} assets, {len(R)} weeks, {W.shape[0]} corner portfolios on the frontier')

if __name__ == '__main__':
    out = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'data', 'port')
    write(6, ff_weekly(sys.argv[1]), out)
    write(7, ff_weekly(sys.argv[2]), out)
