"""Runs the experiments of the paper. Resumable: finished runs are skipped, so the script can be stopped
and started again at any time.

    python scripts/run_experiments.py                         all groups
    python scripts/run_experiments.py --groups portfolio      one group (see epsgmoaha/config.py)
    python scripts/run_experiments.py --workers 4             number of CPU cores (default: 2)
    python scripts/run_experiments.py --results my_results    output folder (default: results)

Output: <results>/fronts/<algorithm>/<problem>/runXX.npy (final non-dominated objective vectors)
        <results>/log.csv (one line per finished run)
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')        # one thread per process
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import time, argparse, csv
import multiprocessing as mp
import _path  # noqa: F401
from epsgmoaha import config as ex

_cache = {}


def work(job):
    g, alg, prob, run, results_dir = job
    import numpy as np
    out = ex.front_path(results_dir, alg, prob, run)
    if os.path.exists(out): return job, 0.0, -1
    if prob not in _cache: _cache[prob] = ex.make_problem(prob)
    D, lo, hi, f = _cache[prob]
    t = time.time()
    A = ex.get_algorithm(alg)(f, lo, hi, D, np.random.default_rng(ex.seed_for(prob, run)))
    dt = time.time() - t
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out[:-4] + '.tmp.npy'; np.save(tmp, A); os.replace(tmp, out)      # never a half-written file
    return job, dt, len(A)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--groups', nargs='*', default=None)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--results', default=ex.RESULTS)
    a = ap.parse_args()
    os.makedirs(a.results, exist_ok=True)
    alljobs = ex.jobs(a.groups)
    todo = [j + (a.results,) for j in alljobs if not os.path.exists(ex.front_path(a.results, *j[1:]))]
    print(f'{len(alljobs) - len(todo)} of {len(alljobs)} runs already done, {len(todo)} to go.', flush=True)
    if not todo: return
    logf = os.path.join(a.results, 'log.csv'); new = not os.path.exists(logf)
    t0, done = time.time(), 0
    with open(logf, 'a', newline='') as fh, mp.Pool(a.workers) as pool:
        w = csv.writer(fh)
        if new: w.writerow(['group', 'algorithm', 'problem', 'run', 'seconds', 'archive_size'])
        for job, dt, n in pool.imap_unordered(work, todo):
            if n < 0: continue
            done += 1; w.writerow(list(job[:4]) + [round(dt, 2), n]); fh.flush()
            left = (time.time() - t0) / done * (len(todo) - done)
            print(f'[{done}/{len(todo)}] {job[0]:13s} {job[1]:16s} {job[2]:7s} run {job[3]:2d} {dt:6.1f}s  '
                  f'about {left / 3600:.1f} h left', flush=True)
    print(f'Finished: {done} runs in {(time.time() - t0) / 3600:.1f} h.')


if __name__ == '__main__':
    mp.freeze_support()
    main()
