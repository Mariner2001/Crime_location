"""Multivariable comparison (article Sections 3.3 and 3.4, Table 2 and Figure 2).

Uses the coefficients and standard errors of Table 2 of Rossouw et al. (2026):
  - z-tests of equal outdoor and indoor coefficients and ratios of odds ratios (equation 1);
  - the sum of squared z statistics and a Chow-type likelihood-ratio test reconstructed from the
    published omnibus chi-squares and the outcome margins;
  - a design analysis: the number of predictors expected to be significant in each model if effects
    were equal in both settings, and the minimal detectable ratio of odds ratios;
  - sensitivity of every test to the rounding of the published coefficients.
"""
import itertools

import numpy as np
import pandas as pd
from scipy import stats

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # lets 'common' be found however the script is run
from common import MV_ORDER, RESULTS, SHORT, Z975, load_model_fit, load_table2, poisson_binomial, power_two_sided

t2 = load_table2()
fit = load_model_fit()
W = t2[t2.variable != 'Constant'].pivot(index='variable', columns='group', values=['B', 'SE']).loc[MV_ORDER]
c = pd.DataFrame({'b_out': W[('B', 'out')], 'se_out': W[('SE', 'out')], 'b_in': W[('B', 'in')],
                  'se_in': W[('SE', 'in')], 'b_all': W[('B', 'all')]})
c['diff'] = c.b_out - c.b_in
c['se_diff'] = np.sqrt(c.se_out ** 2 + c.se_in ** 2)
c['z'] = c['diff'] / c.se_diff
c['p'] = 2 * stats.norm.sf(np.abs(c.z))
c['ROR'] = np.exp(c['diff'])
c['ROR_lo'] = np.exp(c['diff'] - 1.959964 * c.se_diff)
c['ROR_hi'] = np.exp(c['diff'] + 1.959964 * c.se_diff)
w_o, w_i = 1 / c.se_out ** 2, 1 / c.se_in ** 2
c['b_common'] = (w_o * c.b_out + w_i * c.b_in) / (w_o + w_i)
c['sig_out_reported'] = (2 * stats.norm.sf(np.abs(c.b_out / c.se_out)) < 0.05).astype(int)
c['sig_in_reported'] = (2 * stats.norm.sf(np.abs(c.b_in / c.se_in)) < 0.05).astype(int)
c['MDE_ROR_80'] = np.exp((Z975 + stats.norm.ppf(0.80)) * c.se_diff)

# design analysis under equal effects: inverse-variance average (main text) and all-cases model (sensitivity)
design = {}
for label, b in [('inverse-variance average', c.b_common), ('all-cases model', c.b_all)]:
    po, pi = power_two_sided(b, c.se_out), power_two_sided(b, c.se_in)
    disc = po * (1 - pi) + pi * (1 - po)
    if label == 'inverse-variance average':
        c['power_out'], c['power_in'], c['p_discordant'] = po, pi, disc
    fo, fi, fd = poisson_binomial(po), poisson_binomial(pi), poisson_binomial(disc)
    design[label] = dict(E_sig_out=po.sum(), E_sig_in=pi.sum(), P_out_le3=fo[:4].sum(), P_in_ge6=fi[6:].sum(),
                         E_discordant=disc.sum(), P_discordant_ge1=1 - fd[0], P_discordant_ge5=fd[5:].sum())
design = pd.DataFrame(design).T
c.to_csv(RESULTS / 'table2_location_comparison.csv')
design.to_csv(RESULTS / 'design_analysis.csv')

# global tests
Q = (c.z ** 2).sum()


def deviance_null(n1, n0):
    n = n1 + n0
    return -2 * (n1 * np.log(n1 / n) + n0 * np.log(n0 / n))


D0 = {g: deviance_null(fit.loc[g, 'n_stranger'], fit.loc[g, 'n_known']) for g in ('all', 'out', 'in')}
D = {g: D0[g] - fit.loc[g, 'omnibus_chi2_reported'] for g in D0}
LR = D['all'] - (D['out'] + D['in'])
glob = pd.DataFrame([
    dict(test='sum of squared z (8 df)', statistic=Q, df=8, p=stats.chi2.sf(Q, 8)),
    dict(test='Chow-type LR, pooled vs location-specific models (9 df)', statistic=LR, df=9, p=stats.chi2.sf(LR, 9)),
    dict(test='bound for the 8 interactions alone (LR <= Chow LR)', statistic=LR, df=8, p=stats.chi2.sf(LR, 8)),
    dict(test='location main effect, null deviances', statistic=D0['all'] - D0['out'] - D0['in'], df=1,
         p=stats.chi2.sf(D0['all'] - D0['out'] - D0['in'], 1))])
glob.to_csv(RESULTS / 'global_tests.csv', index=False)

# rounding: published B and SE carry two decimals, so true values lie within +/- 0.005
rr = []
for v, r in c.iterrows():
    zs = [(r.b_out + a - r.b_in - b2) / np.sqrt((r.se_out + s1) ** 2 + (r.se_in + s2) ** 2)
          for a, s1, b2, s2 in itertools.product([-0.005, 0.005], repeat=4)]
    rr.append(dict(variable=v, p_published=r.p, p_min=2 * stats.norm.sf(max(np.abs(zs))),
                   p_max=2 * stats.norm.sf(min(np.abs(zs))), z2_max=max(np.abs(zs)) ** 2))
rr = pd.DataFrame(rr)
rr.to_csv(RESULTS / 'rounding_sensitivity.csv', index=False)

# LaTeX rows of Table 2


def num(x, d=2):
    s = f'{x:.{d}f}'
    if s.startswith('-'):
        return '0.00' if float(s[1:]) == 0 else '$-$' + s[1:]
    return s


lines = []
for v, r in c.iterrows():
    lines.append(' & '.join([SHORT.get(v, v), f'{num(r.b_out)} ({r.se_out:.2f})', f'{num(r.b_in)} ({r.se_in:.2f})',
                             f'{r.ROR:.2f} [{r.ROR_lo:.2f}, {r.ROR_hi:.2f}]', num(r.z), f'{r.p:.3f}', num(r.b_common),
                             f'{r.power_out:.2f}', f'{r.power_in:.2f}',
                             f"{'yes' if r.sig_out_reported else 'no'}/{'yes' if r.sig_in_reported else 'no'}"]) + r' \\')
(RESULTS / 'tables_tex').mkdir(exist_ok=True)
(RESULTS / 'tables_tex' / 'table2_rows.tex').write_text('\n'.join(lines) + '\n')

print(c[['diff', 'z', 'p', 'ROR', 'ROR_lo', 'ROR_hi', 'b_common', 'power_out', 'power_in', 'MDE_ROR_80']].round(3).to_string())
print('smallest p of the eight z-tests: %.3f' % c.p.min())
print(glob.round(4).to_string(index=False))
print('-2LL null: all %.2f, out %.2f, in %.2f | fitted: all %.2f, out %.2f, in %.2f'
      % (D0['all'], D0['out'], D0['in'], D['all'], D['out'], D['in']))
print(design.round(3).to_string())
print('rounding: smallest attainable p = %.3f; largest Q = %.2f (p = %.2f)' % (rr.p_min.min(), rr.z2_max.sum(), stats.chi2.sf(rr.z2_max.sum(), 8)))
print('mean SE ratio outdoor/indoor = %.2f' % (c.se_out / c.se_in).mean())
