# Replication package

**Article:** *Does crime location change what crime-scene behaviour tells us about the offender?*
**Author:** [removed for double-anonymous review]

**Re-analysed article:** Rossouw, Z., Beauregard, E. and Chopin, J. (2026), "The stranger you know: predicting victim-offender relationships in sexual homicides by comparing offender behaviors by crime location", *Journal of Criminal Psychology*, Vol. 16 No. 7, pp. 1-19, doi: [10.1108/JCP-11-2025-0118](https://doi.org/10.1108/JCP-11-2025-0118).

## What this package contains

Every number, table and figure of the article is computed from the aggregate statistics printed in Tables 1 and 2 of the re-analysed article, which is open access (CC BY 4.0). No case-level data are used. The scripts below recompute all results from those published numbers.

| Folder | Content |
|---|---|
| `data/` | The published numbers, transcribed. `rbc2026_table1.csv`: for each of the 15 variables and each group (`all`, `out` = outdoor, `in` = indoor), the number of known (`known_yes`) and stranger (`stranger_yes`) offenders with the behaviour, group sizes, the printed percentages, the printed phi and its significance stars. `rbc2026_table2.csv`: logistic-regression coefficients (`B`), standard errors (`SE`), odds ratios and 95% limits as printed, for the all-cases, outdoor and indoor models. `rbc2026_model_fit.csv`: sample sizes and the omnibus model chi-squares. |
| `code/` | Python scripts `01` to `05` (run in order by `run_all.py`), shared functions in `common.py`, and R code in `code/R/`. |
| `results/` | Output tables (CSV) and the LaTeX rows of Tables 1 to 4 (`results/tables_tex/`), as written by the scripts. |
| `figures/` | Figures 1 and 2 (PDF and 600-dpi PNG). |

## How to run

Python 3.10 or later with numpy, scipy, pandas, statsmodels and matplotlib:

```
pip install -r requirements.txt
python code/run_all.py
```

The whole run takes well under a minute. The simulation uses a fixed seed (20261203). With the tested versions (Python 3.13; numpy 2.5.3, scipy 1.18.1, pandas 3.0.5, statsmodels 0.15.0, matplotlib 3.11.2) Table 3 is reproduced exactly; other versions of numpy or LAPACK may change its third decimal.

R 4.3 or later with the package mvtnorm, for the bivariate copula regression:

```
Rscript code/R/copula_regression.R
```

`code/R/case_level_templates.R` contains the analyses proposed for the case-level data (Section 5 of the article). It needs those data and is not run on the published tables.

## Where each result comes from

| Article | Script | Output |
|---|---|---|
| Table 1; Section 3.2 | `01_bivariate.py` | `results/table1_bivariate_tests.csv`, `results/tetrachoric_by_location.csv` |
| Table 2; Sections 3.3 and 3.4 | `02_multivariable.py` | `results/table2_location_comparison.csv`, `results/global_tests.csv`, `results/design_analysis.csv` |
| Rounding check (Section 3.7) | `02_multivariable.py` | `results/rounding_sensitivity.csv` |
| Table 3; Section 3.5 | `03_simulation.py` | `results/table3_simulation.csv` |
| Section 3.6 (bounds on effect modification) | `04_bounds_and_restraint.py` | `results/heterogeneity_bounds.csv` |
| Table 4; Section 4.2 | `04_bounds_and_restraint.py` | `results/table4_phi_bounds.csv` |
| Restraint: Sections 3.2, 4.3 and 5 | `01_bivariate.py`, `04_bounds_and_restraint.py` | `results/relationship_location_given_variable.csv`, `results/restraint_details.csv` |
| Section 4.4 (bivariate copula regression) | `code/R/copula_regression.R` | printed |
| Figures 1 and 2 | `05_figures.py` | `figures/` |

## Notes

- **Transcription.** In `rbc2026_table1.csv` the stranger and known counts add up to the printed totals, and the outdoor and indoor counts add up to the all-cases counts, for all 15 variables. The coefficients in `rbc2026_table2.csv` are printed to two decimals; `02_multivariable.py` shows that this rounding changes no conclusion.
- **Licences.** The code is released under the MIT licence (`LICENSE`). The files in `data/` are transcribed from an article published under CC BY 4.0 and are shared under the same licence, with attribution to Rossouw, Beauregard and Chopin (2026).
- **Use of generative AI.** The analysis code was written with the help of a generative AI tool (Claude, Anthropic); see the article's statement on the use of generative AI.
