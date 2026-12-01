"""Quick check (a few minutes): every algorithm once on UF1 and PORT1 with a small budget, then one full run of
the paper compared with the saved front.

The runs are deterministic on a given platform. The saved fronts were produced on Windows with Python 3.15.2
and NumPy 2.5.4; on another platform or NumPy build, rounding differences in the objective functions can make
individual runs follow a different trajectory (see README, Reproducibility).

    python scripts/quick_test.py
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys, time
import _path  # noqa: F401
import numpy as np
from epsgmoaha import config as ex, metrics

SMALL = 10_000
print(f'Python {sys.version.split()[0]}, numpy {np.__version__}')
for prob in ['UF1', 'PORT1']:
    D, lo, hi, f = ex.make_problem(prob)
    P = ex.reference_front(prob)
    for alg in ex.MAIN:
        t = time.time()
        A = ex.get_algorithm(alg)(f, lo, hi, D, np.random.default_rng(0), maxFE=SMALL)
        print(f'  {prob:6s} {ex.PAPER_NAME[alg]:9s} {time.time() - t:6.1f}s   '
              f'IGD={metrics.igd(A, P, normalised=prob in ex.PORT):.4f}   archive={len(A)}', flush=True)

# reproducibility: one run of the paper, compared with results/fronts
alg, prob, run = 'eps_moaha', 'UF1', 0
saved = ex.front_path(ex.RESULTS, alg, prob, run)
D, lo, hi, f = ex.make_problem(prob)
t = time.time(); A = ex.get_algorithm(alg)(f, lo, hi, D, np.random.default_rng(ex.seed_for(prob, run)))
P = ex.reference_front(prob)
print(f'\nFull run {ex.PAPER_NAME[alg]} on {prob}, run {run} ({time.time() - t:.0f}s): IGD {metrics.igd(A, P):.4f}')
if os.path.exists(saved):
    B = np.load(saved)
    print('Identical to the saved front.' if np.array_equal(A, B) else
          'Not bit-identical to the saved front: expected on a platform other than the authors\' (see README).')
