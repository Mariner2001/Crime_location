"""Bivariate analysis (article Section 3.2, Table 1, Section 4.3 and Figure 1a).

For each of the 15 variables of Table 1 of Rossouw et al. (2026):
  - odds ratios for a stranger offender, outdoors and indoors;
  - tetrachoric (Gaussian-copula) correlations with Wald intervals on the Fisher-z scale;
  - tests that the association is the same in both settings: Breslow-Day with Tarone's correction,
    Zelen's exact test, the logistic location-by-variable interaction, and likelihood-ratio tests of
    copula invariance under the Plackett, Gaussian and Frank families;
  - the (relationship, location) dependence among cases with and without each variable.
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.contingency_tables import StratifiedTable

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # lets 'common' be found however the script is run
from common import (FAMILIES, ORDER, RESTRAINT, RESULTS, SHORT, counts_yx, fit_common_copula, load_table1,
                    odds_ratio, row, sat_loglik, table_2x2, tetrachoric, zelen_exact)

t1 = load_table1()
assert (t1.known_yes + t1.stranger_yes == t1.total_yes).all()

# ----------------------------------------------------------------------------- tetrachoric correlations
tet = []
for _, r in t1.iterrows():
    rho, lo, hi = tetrachoric(counts_yx(r))
    tet.append(dict(variable=r.variable, group=r.group, rho=rho, rho_lo=lo, rho_hi=hi, OR=odds_ratio(r)))
tet = pd.DataFrame(tet)
tet.to_csv(RESULTS / 'tetrachoric_by_location.csv', index=False)

# ----------------------------------------------------------------------------- homogeneity / invariance tests
rows = []
for v in ORDER:
    ro, ri = row(t1, v, 'out'), row(t1, v, 'in')
    st = StratifiedTable([table_2x2(ro), table_2x2(ri)])
    # grouped logistic regression of stranger on variable and location without their interaction;
    # its deviance is the LR statistic for the interaction (the interaction model is saturated)
    dat = pd.DataFrame(dict(X=[1, 0, 1, 0], L=[1, 1, 0, 0],
                            s=[ro.stranger_yes, ro.n_stranger - ro.stranger_yes, ri.stranger_yes, ri.n_stranger - ri.stranger_yes],
                            k=[ro.known_yes, ro.n_known - ro.known_yes, ri.known_yes, ri.n_known - ri.known_yes]))
    m0 = sm.GLM(dat[['s', 'k']].values, sm.add_constant(dat[['X', 'L']].astype(float)), family=sm.families.Binomial()).fit()
    rec = dict(variable=v, OR_out=odds_ratio(ro), OR_in=odds_ratio(ri),
               rho_out=tet.query('variable == @v and group == "out"').rho.iloc[0],
               rho_in=tet.query('variable == @v and group == "in"').rho.iloc[0],
               p_BD_Tarone=st.test_equal_odds(adjust=True).pvalue,
               p_Zelen=zelen_exact((ro.stranger_yes, ro.n_stranger, ro.known_yes, ro.n_known),
                                   (ri.stranger_yes, ri.n_stranger, ri.known_yes, ri.n_known)),
               LR_logistic_interaction=m0.deviance, p_logistic_interaction=stats.chi2.sf(m0.deviance, 1))
    nlist = [counts_yx(ro), counts_yx(ri)]
    ll_sat = sat_loglik(nlist)
    for fam in ('Plackett', 'Gaussian', 'Frank'):
        best, th0 = fit_common_copula(nlist, fam)
        LR = max(2 * (ll_sat + best.fun), 0.0)
        rec[f'theta_out_{fam}'], rec[f'theta_in_{fam}'] = FAMILIES[fam][1](th0[0]), FAMILIES[fam][1](th0[1])
        rec[f'LR_{fam}'] = LR
        rec[f'p_{fam}'] = stats.chi2.sf(LR, 1)
        rec[f'theta_common_{fam}'] = FAMILIES[fam][1](best.x[-1])
    rows.append(rec)
em = pd.DataFrame(rows)
em['p_Zelen_Bonferroni15'] = np.minimum(1, 15 * em.p_Zelen)
em.to_csv(RESULTS / 'table1_bivariate_tests.csv', index=False)

# ----------------------------------------------------------------------------- (relationship, location) given each variable
yl = []
for v in ORDER:
    ro, ri = row(t1, v, 'out'), row(t1, v, 'in')
    rec = dict(variable=v)
    for xval, lab in [(1, 'with'), (0, 'without')]:
        s_out = ro.stranger_yes if xval else ro.n_stranger - ro.stranger_yes
        k_out = ro.known_yes if xval else ro.n_known - ro.known_yes
        s_in = ri.stranger_yes if xval else ri.n_stranger - ri.stranger_yes
        k_in = ri.known_yes if xval else ri.n_known - ri.known_yes
        rho, lo, hi = tetrachoric(np.array([k_in, k_out, s_in, s_out], float))   # (Y, L) = 00, 01, 10, 11
        rec.update({f'n_out_{lab}': s_out + k_out, f'stranger_out_{lab}': s_out,
                    f'n_in_{lab}': s_in + k_in, f'stranger_in_{lab}': s_in,
                    f'P_stranger_out_{lab}': s_out / (s_out + k_out), f'P_stranger_in_{lab}': s_in / (s_in + k_in),
                    f'rho_YL_{lab}': rho, f'rho_YL_{lab}_lo': lo, f'rho_YL_{lab}_hi': hi})
    yl.append(rec)
yl = pd.DataFrame(yl)
yl.to_csv(RESULTS / 'relationship_location_given_variable.csv', index=False)
rho_all = tetrachoric(np.array([154, 83, 135, 68], float))   # overall (stranger, outdoor)

# ----------------------------------------------------------------------------- LaTeX rows of Table 1


def num(x, d=2):
    s = f'{x:.{d}f}'
    if s.startswith('-'):
        return '0.00' if float(s[1:]) == 0 else '$-$' + s[1:]
    return s


def pval(p):
    return '$<$0.001' if p < 0.001 else f'{p:.3f}'


lines = []
for _, r in em.iterrows():
    cellsx = [SHORT.get(r.variable, r.variable), num(r.OR_out), num(r.OR_in), num(r.rho_out), num(r.rho_in),
              pval(r.p_BD_Tarone), pval(r.p_Zelen), pval(r.p_Plackett), pval(r.p_Gaussian), pval(r.p_Frank)]
    if r.p_Plackett < 0.05:
        cellsx = [r'\textbf{%s}' % c for c in cellsx]
    lines.append(' & '.join(cellsx) + r' \\')
(RESULTS / 'tables_tex').mkdir(exist_ok=True)
(RESULTS / 'tables_tex' / 'table1_rows.tex').write_text('\n'.join(lines) + '\n')

# ----------------------------------------------------------------------------- summary
r = em.set_index('variable').loc[RESTRAINT]
print('max |LR(Plackett) - LR(logistic interaction)| = %.1e' % np.abs(em.LR_Plackett - em.LR_logistic_interaction).max())
print('max |Plackett theta - sample odds ratio| = %.1e' % np.max(np.abs(np.r_[em.theta_out_Plackett - em.OR_out, em.theta_in_Plackett - em.OR_in])))
print('Restraint: OR out %.3f, in %.3f; rho out %.3f, in %.3f' % (r.OR_out, r.OR_in, r.rho_out, r.rho_in))
print('Restraint p-values: BD-Tarone %.5f, Zelen %.5f, Plackett/logistic %.5f, Gaussian %.5f, Frank %.5f; Bonferroni (15) on Zelen %.4f'
      % (r.p_BD_Tarone, r.p_Zelen, r.p_Plackett, r.p_Gaussian, r.p_Frank, r.p_Zelen_Bonferroni15))
others = em[em.variable != RESTRAINT]
print('Other 14 variables: smallest p (any test) = %.3f' % others[['p_BD_Tarone', 'p_Zelen', 'p_Plackett', 'p_Gaussian', 'p_Frank']].min().min())
ry = yl.set_index('variable').loc[RESTRAINT]
print('Restrained victims: strangers %d/%d outdoors, %d/%d indoors; rho_YL %.2f | not restrained: %.3f vs %.3f, rho_YL %.2f'
      % (ry.stranger_out_with, ry.n_out_with, ry.stranger_in_with, ry.n_in_with, ry.rho_YL_with,
         ry.P_stranger_out_without, ry.P_stranger_in_without, ry.rho_YL_without))
c2 = stats.chi2_contingency(np.array([[68, 83], [135, 154]]), correction=False)
print('Location and relationship: %.1f%% vs %.1f%% strangers, p = %.2f; tetrachoric %.3f' % (100 * 68 / 151, 100 * 135 / 289, c2[1], rho_all[0]))
