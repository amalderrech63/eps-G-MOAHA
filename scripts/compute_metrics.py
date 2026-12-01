"""IGD, HV and Sp of every saved front (Section 2.2 of the paper).

    python scripts/compute_metrics.py [--results results] [--workers 2]

Reads <results>/fronts and writes <results>/metrics_runs.csv (one line per run). For the engineering
problems the reference front is the set of non-dominated feasible solutions pooled from all runs of the five
methods; it is written to <results>/reference_fronts/<problem>.csv first.
"""
import os, argparse, csv
from multiprocessing import Pool
import numpy as np
import _path  # noqa: F401
from epsgmoaha import config as ex, metrics

_R = None


def _init(R):
    global _R; _R = R


def engineering_references(R):
    from epsgmoaha.problems import engineering
    os.makedirs(os.path.join(R, 'reference_fronts'), exist_ok=True)
    for p in ex.ENG:
        pts = [engineering.feasible(np.load(ex.front_path(R, a, p, r))) for a in ex.MAIN for r in range(ex.RUNS)
               if os.path.exists(ex.front_path(R, a, p, r))]
        pts = [x for x in pts if len(x)]
        if pts:
            np.savetxt(os.path.join(R, 'reference_fronts', f'{p}.csv'), metrics.nondominated(np.vstack(pts)),
                       delimiter=',', header='f1,f2', comments='')


def one(job):
    g, a, p, r = job
    A = np.load(ex.front_path(_R, a, p, r))
    if p in ex.ENG:
        from epsgmoaha.problems import engineering
        A = engineering.feasible(A)
    P = ex.reference_front(p)
    norm = p in ex.PORT or p in ex.TPORT or p in ex.ENG
    if len(A) == 0: return [g, a, ex.PAPER_NAME.get(a, a), p, ex.PAPER_NAME.get(p, p), r, np.nan, 0.0, np.nan, 0]
    return [g, a, ex.PAPER_NAME.get(a, a), p, ex.PAPER_NAME.get(p, p), r,
            metrics.igd(A, P, normalised=norm), metrics.hv(A, P), metrics.spacing(A, P), len(A)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--results', default=ex.RESULTS)
    ap.add_argument('--workers', type=int, default=2); a = ap.parse_args()
    jobs = [j for j in ex.jobs() if os.path.exists(ex.front_path(a.results, *j[1:]))]
    if any(j[2] in ex.ENG for j in jobs): engineering_references(a.results)
    with Pool(a.workers, initializer=_init, initargs=(a.results,)) as pool:
        rows = pool.map(one, jobs, chunksize=16)
    out = os.path.join(a.results, 'metrics_runs.csv')
    with open(out, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['group', 'algorithm', 'algorithm_paper', 'problem', 'problem_paper', 'run', 'IGD', 'HV', 'Sp', 'n'])
        w.writerows(rows)
    print(f'{len(rows)} runs written to {out}')


if __name__ == '__main__':
    main()
