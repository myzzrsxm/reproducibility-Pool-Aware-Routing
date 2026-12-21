# Revised 3 Reproduction Package

## Overview

This directory reproduces the proxy-only experiments and third-round
diagnostics reported in `../paper/main.tex`, `../paper/build/main.pdf`, and
`../editable_word/PACER_VLDB2027_Revised3_Editable.docx`.

The experiment evaluates a two-stage semantic query followed by an exact join
and grouped top-$k$ operation on the Crowdflower Twitter US Airline Sentiment
dataset. Both learned predicates are supervised multinomial naive-Bayes
proxies. The code does not execute a live LLM endpoint and does not measure
tokens, latency, throughput, provider charges, or monetary cost.

## Authority and release scope

`results_revised/` is the authoritative result directory. Every numerical
value cited in the manuscript is traced to it. The third-round analysis scope
is recorded in `results_revised/revision3_analysis_manifest.json`.

`_test_revision/` is a development output and must not be used for the
manuscript or included in a release archive. A clean release should omit:

- `_test_revision/`;
- `__pycache__/` and `.pyc` files;
- temporary Word/PDF render directories and private LibreOffice profiles;
- `editable_word/_probe.docx`;
- unrelated workspace files and previous submission versions.

## Contents

| Path | Purpose |
|---|---|
| `pacer_optimizer.py` | Core policies, finite-population bound, query evaluation, sweep, and plotting |
| `run_revision.py` | Ten-split budget sweep, restricted allocation grid, no-audit controls, and nested-prefix diagnostic |
| `run_extended_analyses.py` | Exact audit-volume planning, observed answer-level FDP, and nested-prefix extensions |
| `run_revision3_analyses.py` | Descriptive record bootstrap, four-population accepted-set audit simulation, and sampling-design comparison |
| `data/Tweets.csv` | Frozen 14,640-row dataset mirror used in the study |
| `data/DATA_SOURCE.md` | Data provenance, shape, checksum, and redistribution caveat |
| `results_revised/budget_sweep_raw.csv` | Per-split main results, audit inputs, retention, and displacement counts |
| `results_revised/budget_sweep_aggregated.csv` | Ten-split means and $t(9)$ descriptive half-widths from the original sweep |
| `results_revised/budget_sweep_comparisons.csv` | Original paired differences, intervals, paired-$t$, and Wilcoxon output |
| `results_revised/record_bootstrap_aggregated.csv` | Split-averaged FNR and descriptive record-bootstrap intervals |
| `results_revised/record_bootstrap_comparisons.csv` | Paired bootstrap differences against uniform and uncertainty-first baselines |
| `results_revised/accepted_audit_simulation_raw.csv` | Per-split/per-cell four-population audit simulation |
| `results_revised/accepted_audit_simulation_aggregated.csv` | Aggregated false-negative and dual count bounds |
| `results_revised/sampling_design_comparison_raw.csv` | Per-split SRS, stratified, and adaptive comparison |
| `results_revised/sampling_design_comparison_aggregated.csv` | Aggregated valid bounds and observed residuals |
| `results_revised/allocation_grid_raw.csv` | Per-split calibration and test outcomes for the restricted 12-point grid |
| `results_revised/allocation_grid_aggregated.csv` | Aggregated allocation-grid results |
| `results_revised/allocation_selected_raw.csv` | Calibration-selected setting per split |
| `results_revised/allocation_selected_aggregated.csv` | Mean selected settings, test FNR, F1, and diagnostic |
| `results_revised/nested_prefix_raw.csv` | Per-split nested-prefix diagnostic |
| `results_revised/nested_prefix_aggregated.csv` | Aggregated nested-prefix results |
| `results_revised/exact_audit_planning.csv` | Exact conditional audit-volume planning for the five-percent count certificate |
| `results_revised/answer_level_fdp_raw.csv` | Per-split observed answer-level FDP |
| `results_revised/answer_level_fdp_aggregated.csv` | Aggregated observed answer-level FDP |
| `results_revised/revision_run.json` | Frozen main-run configuration |
| `results_revised/revision3_analysis_manifest.json` | Scope, seeds, resample counts, and blocked-extension record for Revision 3 |
| `tests/test_revised_results.py` | Regression tests for manuscript-critical main and extended values |
| `tests/test_revision3_results.py` | Regression tests for bootstrap, accepted-set simulation, and sampling-design results |

## Environment

Dependencies are listed in `requirements.txt`. The authoritative files were
generated with the Python environment available in the workspace and the
frozen CSV. A clean environment should install compatible versions of NumPy,
pandas, SciPy, and matplotlib.

## Run the regression tests

From this directory:

```powershell
python -m unittest discover -s tests -v
```

The 21 tests check:

- required result and data files;
- dataset shape and key columns;
- manuscript headline FNR and absolute missing-answer values;
- audit-request truncation and call conservation;
- the restricted allocation grid and no-audit controls;
- calibration-selected settings and test outcomes;
- nested-prefix behavior;
- exact audit-volume planning values;
- retrospective answer-level FDP values;
- record-bootstrap point estimates and paired descriptive intervals;
- four-population accepted-set simulation endpoints;
- SRS, stratified, and adaptive sampling-design rows;
- consistency of the Revision 3 analysis manifest.

## Reproduce the main and extended analyses

From this directory:

```powershell
python -m pip install -r requirements.txt
python run_revision.py --dataset data/Tweets.csv --out-dir results_revised --repeats 10 --budgets 300,600,900,1200,1500
python run_extended_analyses.py --results-dir results_revised
python run_revision3_analyses.py --dataset data/Tweets.csv --out-dir results_revised --repeats 10 --budgets 300,600,900,1200,1500
```

The revised run uses:

- seed `20261215`;
- ten stratified splits per budget run;
- budgets 300, 600, 900, 1,200, and 1,500;
- threshold 0.50;
- certificate failure probability `alpha_cert=0.05`;
- top-$k=6$;
- confidence-band edges 0.20 and 0.40;
- Fixed-policy audit fraction 0.20 and stage share 0.50;
- calibration-grid values $\gamma\in\{0.1,0.2,0.3\}$ and first-stage
  shares $\{0.25,0.50,0.75\}$.

The third-round analyses use 2,000 record-level bootstrap resamples per split,
accepted-set audit rates 0.10, 0.25, 0.50, 0.75, and 1.00 at 600 and 1,200
calls, and SRS/stratified/adaptive rates 0.10, 0.25, and 0.50 at those two
budgets. Floating-point and plotting-library versions can change binary PNG
metadata; compare CSV values rather than requiring cross-environment PNG
byte equality. Within the distributed package, the figure copies are
byte-identical.

## Interpretation rules

When reusing these outputs, preserve all of the following distinctions:

1. The exact audit statement is at the unresolved-pool stage.
2. The answer-boundary score is a deterministic membership proxy, not a
   causal flip effect.
3. The accepted-set analysis allocates `alpha_cert/4` across FN/FP and stage
   populations and yields record-count bounds only.
4. The dual count bound is not a rank-displacement answer-level certificate.
5. At 1,500 calls, "possibly displaced" is a descriptive same-airline screen,
   not unique causal attribution.
6. SRS and stratified samplings have design-based finite-population bounds.
   Score-adaptive selection has only an observed residual.
7. The record bootstrap is descriptive for one frozen workload and its fitted
   decisions; it is not a cross-dataset confidence interval.
8. The fixed and selected policies are different methods. The selected policy
   is not the headline policy.
9. The two naive-Bayes proxies cost the same in the experiment; the paper
   studies call allocation, not measured monetary-cost allocation.
10. Answer-level FDP is retrospective empirical proportion over returned
    entries, not calibrated FDR control or FPR.
11. Exact planning is conditional on the stated latent false-negative count
    and is not a minimax lower bound over adaptive procedures.

## Data release caution

The raw CSV is included so the frozen local experiment is reproducible. Its
license and redistribution terms require author verification before public
release. See `data/DATA_SOURCE.md` and
`../submission_auxiliary/Author_and_Artifact_Actions.docx`.
