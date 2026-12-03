"""Figures produced from the code: Fig. 1 (illustration of the ε-grid archive and of the leader selection)
and Fig. 7 (three-objective portfolio model, median-IGD run of each algorithm).

    python scripts/make_figures.py [--metrics results/metrics_runs.csv] [--out figures]

The front figures of the paper (Figs. 3-7) show, for each algorithm and problem, the run with the median IGD
(the 16th of the 31 runs sorted by IGD); median_run() returns it.
"""
import os, argparse
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
import _path  # noqa: F401
from epsgmoaha import config as ex

COLORS = {'eps_moaha': '#E6001A', 'moaha_zhao': '#0059FF', 'mogwo': '#00B300', 'moead': '#B300D9', 'mopso': '#FF8C00'}
# marker shapes as in the mean-variance figure, so that colour is not the only cue
MARKERS = {'eps_moaha': ('o', False), 'moaha_zhao': ('^', True), 'mogwo': ('P', True), 'moead': ('D', False), 'mopso': ('v', False)}


def median_run(d, alg, prob):
    x = d[(d.algorithm == alg) & (d.problem == prob)].sort_values('IGD', kind='stable')
    return int(x.iloc[len(x) // 2].run)


def fig_grid(out):
    plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 8, 'axes.titlesize': 9, 'pdf.fonttype': 42})
    RED='#E6001A'; BLUE='#0059FF'; GREY='#9A9A9A'
    rng=np.random.default_rng(3)          # synthetic front (illustration only)
    # candidates on a convex front
    t=np.sort(rng.uniform(0,1,140)); f1=t; f2=(1-np.sqrt(t))**1.25+rng.normal(0,0.006,t.size); f2=np.clip(f2,0,1)
    eps=0.1
    B=np.floor(np.c_[f1,f2]/eps).astype(int); B=np.minimum(B,9)
    kept={}
    for i,b in enumerate(map(tuple,B)):
        d=np.linalg.norm(np.array([f1[i],f2[i]])-eps*np.array(b))
        if b not in kept or d<kept[b][1]: kept[b]=(i,d)
    K=np.array(sorted(v[0] for v in kept.values()))
    # remove dominated representatives
    P=np.c_[f1[K],f2[K]]; nd=[not any((P[j]<=P[i]).all() and (P[j]<P[i]).any() for j in range(len(P))) for i in range(len(P))]
    K=K[np.array(nd)]; P=np.c_[f1[K],f2[K]]; BK=B[K]
    rho=np.array([np.sum(np.max(np.abs(BK-b),axis=1)<=1) for b in BK])
    L=np.argsort(rho+rng.uniform(0,0.1,len(rho)))[:int(np.ceil(0.3*len(K)))]
    fig,ax=plt.subplots(1,2,figsize=(5.76,2.55))
    for a in ax:
        a.set_xticks(np.arange(0,1.01,0.1),minor=True); a.set_yticks(np.arange(0,1.01,0.1),minor=True)
        a.grid(which='minor',color='#BBBBBB',lw=0.5); a.grid(which='major',color='#BBBBBB',lw=0.5)
        a.set_xlim(-0.02,1.05); a.set_ylim(-0.02,1.05); a.set_aspect('equal')
        a.set_xlabel(r'$\tilde f_1$'); a.set_ylabel(r'$\tilde f_2$'); a.set_xticks([0,0.5,1]); a.set_yticks([0,0.2,0.4,0.6,0.8,1.0])
    ax[0].scatter(f1,f2,s=5,color=GREY,zorder=2,label='candidates (non-dominated)')
    ax[0].scatter(P[:,0],P[:,1],s=30,facecolors='none',edgecolors=RED,lw=1.1,zorder=3,label='kept: one per box, closest to its lower corner')
    ax[0].set_title(r'(a) $\varepsilon$-grid archive')
    sh=plt.cm.Greys(0.35+0.65*(rho-rho.min())/max(1,rho.max()-rho.min()))
    ax[1].scatter(P[:,0],P[:,1],s=12,color=sh,zorder=2)
    for (x,y),r in zip(P,rho): ax[1].annotate(str(r),(x,y),xytext=(3,2),textcoords='offset points',fontsize=6)
    ax[1].scatter(P[L,0],P[L,1],s=46,facecolors='none',edgecolors=RED,lw=1.2,zorder=3,label=r'leader set: the $\lceil 0.3|A|\rceil$ sparsest')
    j=np.argmax(rho); b=BK[j]
    ax[1].add_patch(plt.Rectangle(((b[0]-1)*eps,(b[1]-1)*eps),3*eps,3*eps,fill=False,ls='--',lw=0.9,color=BLUE,zorder=4))
    ax[1].set_title(r'(b) box density $\rho(\mathbf{x})$ and leader set')
    for a in ax: a.legend(loc='upper center',bbox_to_anchor=(0.5,-0.22),frameon=False,fontsize=6.5)
    fig.subplots_adjust(left=0.07,right=0.99,top=0.9,bottom=0.3,wspace=0.25)
    fig.savefig(os.path.join(out, 'fig1_eps_grid.pdf')); plt.close(fig)



def fig_tri(d, out):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7, 'axes.titlesize': 7.5, 'pdf.fonttype': 42})
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.9))
    pairs = [(0, 1, 'variance (×10$^{-3}$)', 'mean return (×10$^{-3}$)', 'variance, return'),
             (1, 2, 'mean return (×10$^{-3}$)', 'turnover', 'return, turnover'),
             (0, 2, 'variance (×10$^{-3}$)', 'turnover', 'variance, turnover')]
    tr = lambda F: np.c_[F[:, 0] * 1e3, -F[:, 1] * 1e3, F[:, 2]]      # (variance, -return, turnover) -> plotted
    for r, pb in enumerate(ex.TPORT):
        R = tr(ex.reference_front(pb))
        fronts = [(a, tr(np.load(ex.front_path(ex.RESULTS, a, pb, median_run(d, a, pb))))) for a in ex.MAIN]
        for c, (i, j, xl, yl, tt) in enumerate(pairs):
            ax = axs[r, c]
            ax.scatter(R[:, i], R[:, j], s=2, color='#C8C8C8', lw=0, zorder=1, label='Reference front' if r == c == 0 else None)
            for a, F in fronts:
                mk, filled = MARKERS[a]
                ax.scatter(F[:, i], F[:, j], s=9, marker=mk, zorder=2, alpha=0.9,
                           facecolors=COLORS[a] if filled else 'none', edgecolors=COLORS[a], lw=0.6,
                           label=ex.PAPER_NAME[a] if r == c == 0 else None)
            ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_title(f'{ex.PAPER_NAME[pb]}: {tt}')
            ax.grid(color='#E5E5E5', lw=0.5); ax.set_axisbelow(True)
            if j == 2: ax.set_ylim(-0.08, 2.08)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=6, frameon=False, markerscale=2.2, fontsize=7)
    fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=1.0, w_pad=0.8)
    fig.savefig(os.path.join(out, 'fig7_turnover.pdf')); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--metrics', default=os.path.join(ex.RESULTS, 'metrics_runs.csv'))
    ap.add_argument('--out', default=os.path.join(ex.ROOT, 'figures')); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fig_grid(a.out); print('fig1_eps_grid.pdf written')
    d = pd.read_csv(a.metrics)
    if d.problem.isin(ex.TPORT).any(): fig_tri(d, a.out); print('fig7_turnover.pdf written')


if __name__ == '__main__':
    main()
