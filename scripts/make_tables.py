"""LaTeX results tables of the paper (Tables 1, 2, 3, 5 and 6) and the numbers of the ablation study.

    python scripts/make_tables.py [--metrics results/metrics_runs.csv] [--out tables]

Each table gives, for IGD, HV and Sp, the mean and the standard deviation over the 31 runs, the two-sided
Wilcoxon rank-sum result of εG-MOAHA against each competitor (+ better, ≈ inconclusive, − worse, α = 0.05),
the win/tie/loss counts, the average Friedman ranks of the unrounded means, the Friedman test (with the
correction for ties) and the Holm-adjusted p-values of the four comparisons with εG-MOAHA.
"""
import os, argparse
import numpy as np, pandas as pd
from scipy.stats import ranksums, rankdata, friedmanchisquare, norm
import _path  # noqa: F401
from epsgmoaha import config as ex

A = ex.MAIN
TA = ['\\egm{}', 'MOAHA', 'MOGWO', 'MOEA/D', 'MOPSO']
ARROW = {'IGD': '$\\downarrow$', 'HV': '$\\uparrow$', 'Sp': '$\\downarrow$'}
NOTE = ("Mean over 31 runs, standard deviation in parentheses; bold marks the best mean. A competitor's superscript "
        "gives the two-sided Wilcoxon rank-sum result for \\egm{} at $\\alpha=0.05$: $+$ better, $\\approx$ inconclusive, "
        "$-$ worse. W/N/L counts these results. Friedman and Holm use the instances as blocks; rank~1 is best.")


def sign(x, y, hv):
    r = ranksums(x, y)
    if r.pvalue >= 0.05: return '\\approx'
    return '+' if ((r.statistic > 0) if hv else (r.statistic < 0)) else '-'


def fp(p):
    if p >= 0.9995: return '1.000'
    if p < 0.001:
        e = int(np.floor(np.log10(p))); m = p / 10 ** e
        if round(m, 2) >= 10: m /= 10; e += 1
        return '%.2f\\times10^{%d}' % (m, e)
    return '%.3f' % p


def holm(p):
    o = np.argsort(p); adj = np.empty(len(p)); m = 0
    for i, j in enumerate(o): m = max(m, min(1, p[j] * (len(p) - i))); adj[j] = m
    return adj


def table(d, probs, label, caption, note, tests=True, split=None):
    V = lambda pb, a, ind: d[(d.problem == pb) & (d.algorithm == a)][ind].dropna().astype(float).values
    head = ['\\begin{table}[!htbp]\\renewcommand{\\arraystretch}{0.92}\\setlength{\\tabcolsep}{4.5pt}',
            '\\caption{%s}\\label{%s}' % (caption, label), '\\centering\\footnotesize',
            '\\begin{tabular}{@{}lccccc@{}}\\toprule', 'Instance & ' + ' & '.join(TA) + ' \\\\\\midrule']
    L = list(head)
    for k, ind in enumerate(['IGD', 'HV', 'Sp']):
        hv = ind == 'HV'; M = []; W = np.zeros((4, 3), int)
        L.append('\\multicolumn{6}{@{}l}{\\textit{%s} %s}\\\\' % (ind, ARROW[ind]))
        for pb in probs:
            vals = [V(pb, a, ind) for a in A]; means = [v.mean() for v in vals]; M.append(means)
            best = (max if hv else min)(float('%.3E' % m) for m in means); cells = []
            for i, (v, m) in enumerate(zip(vals, means)):
                c = '%.3E' % m
                if float(c) == best: c = '\\textbf{%s}' % c
                if i > 0:
                    s = sign(vals[0], v, hv); c += '\\smash{$^{%s}$}' % s
                    W[i - 1][{'+': 0, '\\approx': 1, '-': 2}[s]] += 1
                cells.append(c)
            L.append('%s & ' % ex.PAPER_NAME.get(pb, pb) + ' & '.join(cells) + ' \\\\')
            L.append(' & ' + ' & '.join('(%.2E)' % v.std(ddof=1) for v in vals) + ' \\\\')
        L.append('\\cmidrule(l){2-6}')
        L.append('W/N/L & -- & ' + ' & '.join('%d/%d/%d' % tuple(w) for w in W) + ' \\\\')
        if tests and len(probs) > 2:
            M = np.array(M); R = np.array([rankdata(-m if hv else m) for m in M]); r = R.mean(0)
            se = np.sqrt(5 * 6 / (6 * len(probs))); hp = holm(2 * norm.sf(np.abs((r[1:] - r[0]) / se)))
            fr = friedmanchisquare(*M.T)
            L.append('Mean rank & ' + ' & '.join('%.2f' % x for x in r) + ' \\\\')
            L.append('Holm $p$ & -- & ' + ' & '.join('$%s$' % fp(p) for p in hp) + ' \\\\')
            L.append('Friedman & \\multicolumn{5}{l}{$\\chi^2_4=%.2f$, $p=%s$} \\\\' % (fr.statistic, fp(fr.pvalue)))
        if split == ind:
            L += ['\\botrule', '\\end{tabular}', '\\end{table}',
                  head[0] + '\\addtocounter{table}{-1}', '\\caption{%s (continued).}' % caption.split('.')[0]] + head[2:]
        else:
            L.append('\\midrule' if k < 2 else '\\botrule')
    L += ['\\end{tabular}\\par\\smallskip', '\\begin{minipage}{\\linewidth}\\footnotesize %s\\end{minipage}' % note,
          '\\end{table}']
    return '\n'.join(L) + '\n'


def ablation(d):
    algs = ['eps_moaha', 'abl_eps_archive', 'abl_crowd_leader', 'moaha_zhao']
    probs = ex.PORT[:5] + ex.BENCH
    for ind in ['IGD', 'HV']:
        M = np.array([[d[(d.problem == p) & (d.algorithm == a)][ind].astype(float).mean() for a in algs] for p in probs])
        R = np.array([rankdata(-m if ind == 'HV' else m) for m in M]); r = R.mean(0)
        se = np.sqrt(4 * 5 / (6 * len(probs))); hp = holm(2 * norm.sf(np.abs((r[1:] - r[0]) / se)))
        print(f'Ablation {ind}: mean ranks ' + ', '.join(f'{ex.PAPER_NAME[a]} {x:.2f}' for a, x in zip(algs, r)) +
              '; Friedman p = %.2g; Holm vs εG-MOAHA: ' % friedmanchisquare(*M.T).pvalue +
              ', '.join(f'{ex.PAPER_NAME[a]} {q:.3g}' for a, q in zip(algs[1:], hp)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--metrics', default=os.path.join(ex.RESULTS, 'metrics_runs.csv'))
    ap.add_argument('--out', default=os.path.join(ex.ROOT, 'tables')); a = ap.parse_args()
    d = pd.read_csv(a.metrics); os.makedirs(a.out, exist_ok=True)
    cap = lambda s: f'{s}. Mean and standard deviation of IGD, HV and Sp, with within-instance and across-instance tests.'
    specs = [('tab_uf', ex.UF, 'tab:uf', cap('UF problems'),
              NOTE + ' On UF6, two MOEA/D runs returned a single solution, so its Sp statistics use 29 runs.', True, 'HV'),
             ('tab_dtlz', ex.DTLZ, 'tab:dtlz', cap('DTLZ problems'), NOTE, True, None),
             ('tab_eng', ex.ENG, 'tab:eng', cap('Engineering designs'), NOTE, True, None),
             ('tab_port', ex.PORT, 'tab:port', cap('Mean--variance portfolios'), NOTE, True, None),
             ('tab_tri', ex.TPORT, 'tab:tri', 'Turnover portfolios. Mean and standard deviation of IGD, HV and Sp, with within-instance tests.',
              NOTE.replace(' Friedman and Holm use the instances as blocks; rank~1 is best.',
                           ' With two instances, no Friedman or Holm test is computed.'), False, None)]
    for name, probs, label, caption, note, tests, split in specs:
        if not d.problem.isin(probs).any(): print(f'{name}: no runs, skipped'); continue
        open(os.path.join(a.out, name + '.tex'), 'w', encoding='utf-8').write(table(d, probs, label, caption, note, tests, split))
        print(f'{name}.tex written')
    if d.algorithm.isin(['abl_eps_archive']).any(): ablation(d)


if __name__ == '__main__':
    main()
