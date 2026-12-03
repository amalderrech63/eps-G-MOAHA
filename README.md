# εG-MOAHA — ε-grid guided multi-objective artificial hummingbird algorithm

Code and data of the paper

> A. Derreche, B. Brahmi, D. Zouache, A. Oukil. *A guided multi-objective artificial hummingbird algorithm with an ε-grid archive for multi-criteria portfolio selection.* Decisions in Economics and Finance (submitted, 2026).

εG-MOAHA keeps the search operators of MOAHA (Zhao et al. 2022, *Comput. Methods Appl. Mech. Eng.* 398, 115223) and changes two components:

1. **ε-grid archive** (Section 4.2, Algorithm 1). The archive is kept on an adaptive ε-grid in normalized objective space, with one solution per hyper-box; ε is adapted so that the archive holds about its capacity.
2. **Leader selection** (Section 4.3, Algorithm 2). With probability p_L, guided foraging moves towards an archive member drawn from the fraction τ of members whose neighbouring boxes are least occupied; otherwise the visit-table target of MOAHA is used.

Everything is in Python 3 with NumPy and SciPy. No MATLAB is needed.

## Installation

```bash
git clone <repository URL>
cd eps-G-MOAHA
pip install -r requirements.txt
python scripts/quick_test.py
```

`quick_test.py` runs each algorithm once with a small budget, then repeats one full run of the paper (and compares it with the saved front if `results/` holds the fronts).

## Reproducing the paper

| Step | Command | Output |
| --- | --- | --- |
| 1. Run the experiments (resumable) | `python scripts/run_experiments.py --workers 4` | `results/fronts/<algorithm>/<problem>/runXX.npy` |
| 2. Compute IGD, HV and Sp of every run | `python scripts/compute_metrics.py` | `results/metrics_runs.csv` |
| 3. Build the results tables and the ablation numbers | `python scripts/make_tables.py` | `tables/tab_uf.tex`, `tab_dtlz.tex`, `tab_eng.tex`, `tab_port.tex`, `tab_tri.tex` |
| 4. Build Fig. 1 and Fig. 7 | `python scripts/make_figures.py` | `figures/` |

The indicator values of every run of the paper are in `results/metrics_runs.csv`, so steps 3 and 4 can be run directly, without steps 1 and 2. The fronts of the portfolio runs of the paper are in `results/fronts_portfolio.zip` (unzip it in `results/`). Step 1 writes the fronts of the other experiments to `results/`; steps 2–4 use them. The engineering reference fronts are rebuilt by step 2. A group of experiments can be run alone, for example `python scripts/run_experiments.py --groups portfolio`. The groups are `benchmarks`, `engineering`, `portfolio`, `tri_portfolio`, `ablation` and `sensitivity`.

**Settings** (`epsgmoaha/config.py`): 31 runs, population and archive of 100 (91 subproblems for three-objective MOEA/D), a budget of 100,000 objective-vector evaluations, ε₀ = 0.01, τ = 0.3, p_L = 0.5. Every algorithm uses the same seed on a given (problem, run): `seed = 10000 × index(problem) + run`.

## Reproducibility

Every run is deterministic on a given platform: the seed of a run depends only on the problem and the run number, and is the same for all algorithms. The saved fronts were produced on Windows with Python 3.15.2 and NumPy 2.5.4. With these versions the runs reproduce the saved fronts exactly.

On another platform or NumPy build, the objective functions can round differently in the last bit (for example the portfolio variance wᵀΣw). One such difference can change an acceptance decision, after which the run follows another trajectory. Individual fronts then differ, but the statistics do not change materially. For example, rerunning εG-MOAHA and MOAHA on PORT1 (31 runs each) on Linux with NumPy 2.5.3 gives a mean IGD of 0.0141 and 0.0182, against 0.0140 and 0.0176 in the paper, and the same Wilcoxon decision (p = 1.3 × 10⁻¹¹ in both cases).


`epsgmoaha/problems/engineering.py` is the module used for the engineering runs of the paper. Each engineering reference front is the set of non-dominated feasible solutions pooled from the final fronts of the five methods; `scripts/compute_metrics.py` rebuilds it from `results/fronts`.

## Contents

```
epsgmoaha/
  config.py               problems, algorithms, groups, seeds (one place for every setting)
  metrics.py              IGD, HV, Sp (Section 2.2)
  algorithms/
    emoaha.py             εG-MOAHA and MOAHA (switchable components; also the ablation variants)
    zhao_core.py          Python port of the MOAHA code of Zhao et al. (2022)
    competitors.py        MOEA/D, MOPSO, MOGWO
  problems/
    benchmarks.py         UF1–UF10, DTLZ1–DTLZ7 (definitions of PlatEMO)
    portfolio.py          cardinality-constrained mean–variance model, Eq. (23)
    tri_portfolio.py      three-objective model with turnover, Eq. (24)
    engineering.py        four-bar truss, welded beam, disk brake, speed reducer (Section 6.1, Eqs. 19–22)
scripts/
  quick_test.py  run_experiments.py  compute_metrics.py  make_tables.py  make_figures.py
  build_data/             builds PORT6, PORT7 (build_new_data.py, cla.py) and the turnover reference fronts (tri_front.py)
examples/
  readable_eps_g_moaha.py a commented version of εG-MOAHA that gives exactly the same results
data/
  pf.npz                  UF and DTLZ reference fronts exported from PlatEMO (Tian et al. 2017), one array per problem (e.g. UF1)
  port/                   portfolio instances, efficient frontiers, starting portfolios, turnover reference fronts
results/
  fronts_portfolio.zip    final fronts of the 31 runs of the five methods on PORT1-PORT7, PORT1-T and PORT6-T
  metrics_portfolio.csv   IGD, HV, Sp and size of these runs
  metrics_runs.csv        IGD, HV, Sp and size of every run of the paper (all groups); input of make_tables.py
  reference_fronts/       engineering reference fronts FBT, SRD, DBD, WBD (pooled non-dominated feasible solutions)
  all_results.xlsx        indicator values of every run of the paper, with descriptive statistics and test results
                          (the scripts also write here the fronts of every run and the engineering reference fronts)
```

## Names in the code and in the paper

| Code | Paper |
| --- | --- |
| `eps_moaha` | εG-MOAHA |
| `moaha_zhao` | MOAHA (Zhao et al. 2022) |
| `moead`, `mopso`, `mogwo` | MOEA/D, MOPSO, MOGWO |
| `abl_eps_archive`, `abl_crowd_leader` | MOAHA+εG, MOAHA+CDL (ablation) |
| `sens_top10`, `sens_top50`, `sens_pL25`, `sens_pL75` | τ = 0.1, τ = 0.5, p_L = 0.25, p_L = 0.75 (sensitivity) |
| `TPORT1`, `TPORT6` | PORT1-T, PORT6-T |
| `runXX.npy` (XX = 00–30) | runs 1–31 of `metrics_portfolio.csv` and `all_results.xlsx` |

## Data

| Instance | Assets | Weekly returns | Source |
| --- | --- | --- | --- |
| PORT1–PORT5 | 31, 85, 89, 98, 225 | 1992–1997 | OR-Library (Chang et al. 2000; Beasley 1990) |
| PORT6 | 49 US industry portfolios | 260, Oct 2021–Sep 2026 | Kenneth R. French Data Library |
| PORT7 | 25 European size/book-to-market portfolios | 260, Oct 2021–Sep 2026 | Kenneth R. French Data Library |

The efficient frontiers of PORT1–PORT5 are those of OR-Library. Those of PORT6 and PORT7 were computed with the critical line algorithm (2000 points each). The reference fronts of the turnover model (`tpf_1.txt`, `tpf_6.txt`, 2322 points each) come from the relaxed model, Eq. (26). The French data library was accessed on 14 November 2026. Only derived statistics are distributed.

## Licence

MIT (see `LICENSE`). Parts of `epsgmoaha/algorithms` are derived from code under BSD-style licences: MOAHA (W. Zhao), MOGWO (S. Mirjalili) and MOPSO (Yarpiz). See `THIRD_PARTY_LICENSES.txt`.
