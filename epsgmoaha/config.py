"""Experiment definition: algorithms, problems, groups and seeds.

Shared by scripts/run_experiments.py, scripts/quick_test.py and scripts/compute_metrics.py, so that every
script uses exactly the same settings as the paper:
31 independent runs, population and archive of 100, a budget of 100,000 objective-vector evaluations,
and the same seed for every algorithm on a given (problem, run).
"""
import os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))      # repository root
DATA = os.path.join(ROOT, 'data')
RESULTS = os.path.join(ROOT, 'results')

RUNS = int(os.environ.get('EPSG_RUNS', 31))          # environment overrides are for testing only
MAXFE = int(os.environ.get('EPSG_MAXFE', 100_000))

UF = [f'UF{i}' for i in range(1, 11)]
DTLZ = [f'DTLZ{i}' for i in range(1, 8)]
BENCH = UF + DTLZ
PORT = [f'PORT{k}' for k in range(1, 8)]             # PORT1-5: OR-Library; PORT6-7: Kenneth R. French Data Library
ENG = ['FBT', 'WBD', 'DBD', 'SRD']                   # four-bar truss, welded beam, disk brake, speed reducer
TPORT = ['TPORT1', 'TPORT6']                         # three-objective model with turnover (PORT1-T and PORT6-T)

# Seeds: seed = 10_000 * SEED_INDEX[problem] + run. The indices are those used to produce the results
# in results/fronts; they must not change. Index 23 belonged to an instance that is not used in the paper,
# and the European instance (PORT7 in the paper) had index 24.
SEED_INDEX = {**{p: i for i, p in enumerate(PORT[:5])},          # PORT1-PORT5 -> 0-4
              **{p: 5 + i for i, p in enumerate(BENCH)},          # UF1-UF10 -> 5-14, DTLZ1-DTLZ7 -> 15-21
              'PORT6': 22, 'PORT7': 24,
              **{p: 25 + i for i, p in enumerate(ENG)},           # FBT, WBD, DBD, SRD -> 25-28
              'TPORT1': 29, 'TPORT6': 30}

# name -> (module, function, keyword arguments of algorithms.<module>.<function>)
ALGORITHMS = {
    'eps_moaha':        ('emoaha', 'emoaha', dict(E=False, L=False, E2=True, B=True)),   # proposed method
    'moaha_zhao':       ('emoaha', 'emoaha', dict(E=False, L=False)),                    # MOAHA of Zhao et al. (2022)
    'moead':            ('competitors', 'moead', {}),
    'mopso':            ('competitors', 'mopso', {}),
    'mogwo':            ('competitors', 'mogwo', {}),
    # ablation (Section 7.1)
    'abl_eps_archive':  ('emoaha', 'emoaha', dict(E=False, L=False, E2=True)),           # MOAHA + epsilon-grid archive
    'abl_crowd_leader': ('emoaha', 'emoaha', dict(E=False, L=True)),                     # MOAHA + crowding-distance leader
    # sensitivity (Section 7.1)
    'sens_top10':       ('emoaha', 'emoaha', dict(E=False, L=False, E2=True, B=True, top=0.1)),
    'sens_top50':       ('emoaha', 'emoaha', dict(E=False, L=False, E2=True, B=True, top=0.5)),
    'sens_pL25':        ('emoaha', 'emoaha', dict(E=False, L=False, E2=True, B=True, pL=0.25)),
    'sens_pL75':        ('emoaha', 'emoaha', dict(E=False, L=False, E2=True, B=True, pL=0.75)),
}

# names used in the paper
PAPER_NAME = {'eps_moaha': 'εG-MOAHA', 'moaha_zhao': 'MOAHA', 'mogwo': 'MOGWO', 'moead': 'MOEA/D', 'mopso': 'MOPSO',
              'abl_eps_archive': 'MOAHA+εG', 'abl_crowd_leader': 'MOAHA+CDL',
              'sens_top10': 'εG-MOAHA (τ=0.1)', 'sens_top50': 'εG-MOAHA (τ=0.5)',
              'sens_pL25': 'εG-MOAHA (p_L=0.25)', 'sens_pL75': 'εG-MOAHA (p_L=0.75)',
              'TPORT1': 'PORT1-T', 'TPORT6': 'PORT6-T'}

MAIN = ['eps_moaha', 'moaha_zhao', 'mogwo', 'moead', 'mopso']
GROUPS = [   # (group, algorithms, problems)
    ('benchmarks',    MAIN, BENCH),                                      # Section 5, Tables 1-2
    ('engineering',   MAIN, ENG),                                        # Section 6.1, Table 3
    ('portfolio',     MAIN, PORT),                                       # Section 6.2, Table 5
    ('tri_portfolio', MAIN, TPORT),                                      # Section 6.2, Table 6
    ('ablation',      ['abl_eps_archive', 'abl_crowd_leader'], PORT[:5] + BENCH),           # Section 7.1
    ('sensitivity',   ['sens_top10', 'sens_top50', 'sens_pL25', 'sens_pL75'], PORT[:5]),    # Section 7.1
]


def seed_for(prob, run):
    """Same seed for every algorithm on a given (problem, run): common random numbers."""
    return 10_000 * SEED_INDEX[prob] + run


def make_problem(name):
    """-> D, lo, hi, f (vectorised objective function, (N x D) -> (N x M), all objectives minimized)."""
    if name in ENG:
        from .problems import engineering
        return engineering.problem(name)
    if name in TPORT:
        from .problems import tri_portfolio
        mu, Sig, w0 = tri_portfolio.load(int(name[5:]))
        D, lo, hi, f, _ = tri_portfolio.make_problem(mu, Sig, w0)
        return D, lo, hi, f
    if name in PORT:
        from .problems import portfolio
        mu, Sig = portfolio.load_orlib(os.path.join(DATA, 'port', f'port{name[4:]}.txt'))
        D, lo, hi, f, _ = portfolio.make_problem(mu, Sig)
        return D, lo, hi, f
    from .problems import benchmarks
    D, M, lo, hi, f = benchmarks.problem(name)
    return D, lo, hi, f


def reference_front(name):
    """Reference set of a problem in the objective space (see Section 5.1 and Section 6)."""
    if name in TPORT:
        return np.loadtxt(os.path.join(DATA, 'port', f'tpf_{name[5:]}.txt'))
    if name in PORT:
        from .problems import portfolio
        return portfolio.load_uef(os.path.join(DATA, 'port', f'portef{name[4:]}.txt'))
    if name in ENG:   # pooled non-dominated feasible solutions of all runs, written by scripts/compute_metrics.py
        return np.loadtxt(os.path.join(RESULTS, 'reference_fronts', f'{name}.csv'), delimiter=',', skiprows=1)
    with np.load(os.path.join(DATA, 'pf.npz')) as pf:   # UF and DTLZ reference fronts (PlatEMO)
        return pf[name]


def get_algorithm(name):
    import importlib
    mod, fn, kw = ALGORITHMS[name]
    f = getattr(importlib.import_module('epsgmoaha.algorithms.' + mod), fn)
    return lambda F, lo, hi, D, rng, maxFE=MAXFE: f(F, lo, hi, D, rng, maxFE=maxFE, **kw)


def jobs(groups=None):
    """All (group, algorithm, problem, run) of the selected groups; each (algorithm, problem, run) once."""
    out, seen = [], set()
    for g, algs, probs in GROUPS:
        if groups and g not in groups: continue
        for run in range(RUNS):
            for p in probs:
                for a in algs:
                    if (a, p, run) not in seen: seen.add((a, p, run)); out.append((g, a, p, run))
    return out


def front_path(results_dir, alg, prob, run):
    return os.path.join(results_dir, 'fronts', alg, prob, f'run{run:02d}.npy')
