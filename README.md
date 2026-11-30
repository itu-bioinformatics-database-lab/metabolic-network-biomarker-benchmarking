# Benchmarking metabolic network-based biomarker prediction against paired metabolomes

This repository contains the code for a benchmark of genome-scale metabolic model (GEM) methods that predict metabolite
changes from transcriptomes or proteomes. Predictions are compared with metabolomes measured in the same individuals
across six cancer comparisons (tumour vs normal tissue) and four neurodegenerative comparisons (Alzheimer's disease,
mild cognitive impairment and progressive supranuclear palsy in post-mortem brain).

**Algorithms.** TIMBR, TIMBR-AC, E-TIMBR and TAMBOOR (linear programming), and two network baselines, NEIGHBOUR and
REPORTER.
**Models.** Human-GEM 1.0.2, 1.11.0 (primary), 2.0.0 and 2.1.1, Recon3D, and cohort-specific tissue models extracted
with FASTCORE.
**Evaluation.** Group-level and individual-level agreement with the measured metabolome, negative controls, alternative
references, leakage-free classification and in-silico perturbation (10-fold cross-validation), information-flow
analyses, equivalence with the original TIMBR formulation, and a comparison of secretion-based and tissue-pool scores.

## Repository layout

```
gembench/                 analysis package
  run.py                  main pipeline (one run = one data type, e.g. the transcriptome or the proteome arm)
  gem.py, lpmethods.py    model loading and linear programmes (HiGHS)
  expr.py                 expression processing, differential expression, reaction weights
  metmap.py, refmet.py    gene and metabolite mapping, RefMet standardisation
  bench.py, groups.py     concordance statistics, meta-analysis, negative controls, disease groups
  paired.py               individual-level analyses and the supervised ceiling
  perturb.py              leakage-free classification curves and in-silico perturbation
  flow.py, infoflow.py    information-flow analyses
  equiv.py                equivalence tests with the original TIMBR code
  pool.py                 secretion vs tissue-pool scores, metabolite classes
  tissue.py, tissuerun.py cohort-specific tissue models (FASTCORE)
  armcompare.py, algcompare.py   transcriptome vs proteome, statistical comparison of the algorithms
  verify.py, figs.py, report.py  verification tests, diagnostic figures, run report
scripts/
  download_resources.sh   downloads models and annotation tables into resources/
  prepare_neuro_data.py   builds paired data sets from the AD Knowledge Portal files
  run_benchmark.sh        runs the complete benchmark
  slurm_example.sh        example batch script for a Slurm cluster
  make_figures.py         draws the manuscript figures (300 dpi PNG)
  make_supp_tables.py     writes the supplementary tables (LaTeX)
data/README.md            how to obtain the data and the expected file format
```

No data are included. The cancer data are public; the brain cohorts are controlled-access data that must be requested
from the AD Knowledge Portal (see `data/README.md`).

## Installation

Python 3.9 or later is required.

```bash
git clone https://github.com/itu-bioinformatics-database-lab/metabolic-network-biomarker-benchmarking.git
cd metabolic-network-biomarker-benchmarking
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/download_resources.sh
```

`download_resources.sh` places the five models, the Human-GEM gene and metabolite tables, the HGNC table and the UniProt
mapping in `resources/`. Model files are checked against their published reaction and metabolite counts at the start
of every run.

## Usage

1. Prepare the data as described in `data/README.md`. The result is a folder (default `data/datasets/`) with one pair
   of files per comparison: `geneData_<name>.csv` and `metabData_<name>.csv`, with rows in the same order (same
   individuals). Proteome data sets carry the suffix `_prot`.

2. Run the benchmark:

   ```bash
   bash scripts/run_benchmark.sh data/datasets 32        # data folder, number of parallel processes
   ```

   For a quick functional test on a laptop:

   ```bash
   GEMBENCH_EXTRA="--quick" bash scripts/run_benchmark.sh data/datasets 4
   ```

   The full benchmark with all five models takes about 15 to 20 hours on 64 to 128 cores. Single steps can be run
   directly, for example one arm with selected models and comparisons:

   ```bash
   python -m gembench.run --datasets data/datasets --external resources --arm transcriptome \
       --models HumanGEM-1.11.0,Recon3D --cohorts breast,coad --out results/test --n-jobs 8
   ```

   `python -m gembench.run --help` lists all options (`--skip` excludes stages, `--primary` sets the primary model).

3. Draw the figures and tables:

   ```bash
   python scripts/make_figures.py results figures
   python scripts/make_supp_tables.py results
   ```

## Outputs

`results/transcriptome/` and `results/proteome/` each contain `tables/` (all results as CSV), `figures/` (diagnostic
figures), `figure_data/` (the tables behind each figure), `REPORT.md` and `logs/`. The main tables are:

| Table | Content |
|---|---|
| `B1_concordance.csv` | predicted vs measured change for every comparison, model and algorithm |
| `B3_meta_analysis.csv` | random-effects pooling over independent cohort families |
| `B2_swap_control*.csv`, `B4_label_permutation*.csv` | negative controls |
| `P1_*`, `P3_*`, `P4_*` | individual-level analyses, supervised ceiling, enzyme coupling |
| `K1_perturbation_*`, `K2_classification_k_curve.csv` | in-silico perturbation and classification curves |
| `F1_*` to `F5_*`, `S6_information_flow.csv` | information-flow analyses |
| `Q1_*`, `Q2_*` | equivalence with the original TIMBR code |
| `X1_*`, `X2_*` | secretion vs tissue pool, metabolite classes |
| `S1_*` to `S5_*` | models, cohorts, mapping, verification |

`results/arm_comparison/`, `results/algorithm_comparison/` and `results/tissue_comparison/` hold the cross-arm, algorithm
and tissue-model comparisons.

## Leakage control

In all classification and perturbation analyses (stratified 10-fold cross-validation), the algorithm scores are
recomputed in every fold from the training individuals only: differential expression, reaction weights and the linear
programmes. Imputation, scaling and classifiers are fitted on training individuals only. Comparisons that share control
individuals are treated as one family in all pooled analyses, and shared controls are split between cohorts in
pairwise analyses.

## Reproducibility

All random procedures use fixed seeds derived from the run seed (`--seed`, fixed default). Each linear programme has a time
limit (300 s by default, environment variable `GEMBENCH_LP_TIME_LIMIT`); solves that reach it are recorded in
`S4_lp_time_limits.csv`. The software versions used are written to `logs/environment.txt`.

## Citation

If you use this code, please cite the accompanying article (citation will be added on publication) and this repository
(see `CITATION.cff`).

## License

MIT, see `LICENSE`.
