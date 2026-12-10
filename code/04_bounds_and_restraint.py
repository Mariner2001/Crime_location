"""Bounds on effect modification, the phi coefficient, and the restraint finding
(article Sections 3.2, 3.6, 4.2, 4.3 and 5; Table 4).

  - random-effects bound on the spread of outdoor-indoor differences (maximum likelihood, profile and
    Q-profile intervals for tau);
  - attainable range of phi given the margins, against margin-free measures (Table 4);
  - physical restraint: shares of stranger offenders with Wilson intervals, diagnostic likelihood
    ratios, a lower bound on the false-positive risk of the post hoc finding (Sellke et al., 2001) and
    the sample size for a confirmatory test.
"""
import numpy as np
import pandas as pd
from scipy import optimize, stats

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # lets 'common' be found however the script is run
from common import (C_plackett, ORDER, RESTRAINT, RESULTS, SHORT, Z975, load_table1, load_table2, row, wilson)

t1 = load_table1()
tet = pd.read_csv(RESULTS / 'tetrachoric_by_location.csv')
em = pd.read_csv(RESULTS / 'table1_bivariate_tests.csv').set_index('variable')
cmp = pd.read_csv(RESULTS / 'table2_location_comparison.csv', index_col=0)


# ----------------------------------------------------------------------------- heterogeneity bounds
def tau_analysis(d, v, label):
    """d_j ~ N(0, v_j + tau^2): ML estimate of tau, profile-likelihood and Q-profile upper limits."""
    def nll(t2):
        return 0.5 * np.sum(np.log(v + t2) + d ** 2 / (v + t2))
    t2_ml = optimize.minimize_scalar(nll, bounds=(0, 10), method='bounded').x
    if nll(0) <= nll(t2_ml):
        t2_ml = 0.0
    up_pl = optimize.brentq(lambda t2: nll(t2) - nll(t2_ml) - stats.chi2.ppf(0.95, 1) / 2, t2_ml + 1e-9, 50)
    Q = lambda t2: np.sum(d ** 2 / (v + t2))
    k = len(d)
    up_q = (optimize.brentq(lambda t2: Q(t2) - stats.chi2.ppf(0.025, k), 0, 50)
            if Q(0) > stats.chi2.ppf(0.025, k) else 0.0)
    out = dict(label=label, k=k, Q=Q(0), p_Q=stats.chi2.sf(Q(0), k), tau_ml=np.sqrt(t2_ml),
               tau_up_profile=np.sqrt(up_pl), tau_up_Qprofile=np.sqrt(up_q))
    out['ROR_1sd_at_upper'] = np.exp(out['tau_up_profile'])
    out['ROR_95pct_range_at_upper'] = np.exp(1.96 * out['tau_up_profile'])
    return out


het = [tau_analysis((cmp.b_out - cmp.b_in).values, (cmp.se_out ** 2 + cmp.se_in ** 2).values,
                    'multivariable, 8 predictors')]
bv = []
for v in ORDER:
    lo_v = []
    for g in ('out', 'in'):
        r = row(t1, v, g)
        a, b, c, d = r.stranger_yes, r.n_stranger - r.stranger_yes, r.known_yes, r.n_known - r.known_yes
        lo_v.append((np.log(a * d / (b * c)), 1 / a + 1 / b + 1 / c + 1 / d))
    bv.append((v, lo_v[0][0] - lo_v[1][0], lo_v[0][1] + lo_v[1][1]))
bv = pd.DataFrame(bv, columns=['variable', 'd', 'v'])
het.append(tau_analysis(bv.d.values, bv.v.values, 'bivariate, 15 variables'))
nb = bv[bv.variable != RESTRAINT]
het.append(tau_analysis(nb.d.values, nb.v.values, 'bivariate, 14 variables (without restraint)'))
het = pd.DataFrame(het)
het.to_csv(RESULTS / 'heterogeneity_bounds.csv', index=False)

# ----------------------------------------------------------------------------- phi versus margin-free measures (Table 4)
p_str = 203 / 440
phi_rows, lines = [], []


def num(x, d=2):
    s = f'{x:.{d}f}'
    if s.startswith('-'):
        return '0.00' if float(s[1:]) == 0 else '$-$' + s[1:]
    return s


for v in ORDER:
    r = row(t1, v, 'all')
    q = r.total_yes / 440
    a, b, c, d = r.stranger_yes, r.n_stranger - r.stranger_yes, r.known_yes, r.n_known - r.known_yes
    phi = (a * d - b * c) / np.sqrt((a + b) * (c + d) * (a + c) * (b + d))
    up = np.sqrt(min(p_str, q) * (1 - max(p_str, q)) / (max(p_str, q) * (1 - min(p_str, q))))
    lo = -np.sqrt(min(p_str * q / ((1 - p_str) * (1 - q)), (1 - p_str) * (1 - q) / (p_str * q)))
    bound = up if phi >= 0 else -lo
    tr = tet[(tet.variable == v) & (tet.group == 'all')].iloc[0]
    phi_rows.append(dict(variable=v, prevalence=q, phi=phi, phi_max=up, phi_min=lo, bound=bound,
                         ratio=abs(phi) / bound, OR=a * d / (b * c), rho=tr.rho, rho_lo=tr.rho_lo, rho_hi=tr.rho_hi))
    lines.append(' & '.join([SHORT.get(v, v), f'{q:.2f}', num(phi), f'{bound:.2f}', f'{abs(phi) / bound:.2f}',
                             f'{a * d / (b * c):.2f}', f'{num(tr.rho)} [{num(tr.rho_lo)}, {num(tr.rho_hi)}]']) + r' \\')
phi_tab = pd.DataFrame(phi_rows)
phi_tab.to_csv(RESULTS / 'table4_phi_bounds.csv', index=False)
(RESULTS / 'tables_tex').mkdir(exist_ok=True)
(RESULTS / 'tables_tex' / 'table4_rows.tex').write_text('\n'.join(lines) + '\n')

# ----------------------------------------------------------------------------- physical restraint
ro, ri = row(t1, RESTRAINT, 'out'), row(t1, RESTRAINT, 'in')
rec = []
for g, r in (('outdoor', ro), ('indoor', ri)):
    s_with, n_with = r.stranger_yes, r.total_yes
    s_wo, n_wo = r.n_stranger - r.stranger_yes, (r.n_stranger + r.n_known) - r.total_yes
    for lab, x, n in (('restraint', s_with, n_with), ('no restraint', s_wo, n_wo)):
        p, l, h = wilson(x, n)
        rec.append(dict(quantity=f'share of strangers, {g}, {lab}', estimate=p, lower=l, upper=h, x=x, n=n))
    # diagnostic likelihood ratio of observing restraint: P(restraint | stranger) / P(restraint | known)
    lr = (r.stranger_yes / r.n_stranger) / (r.known_yes / r.n_known)
    se = np.sqrt(1 / r.stranger_yes - 1 / r.n_stranger + 1 / r.known_yes - 1 / r.n_known)
    rec.append(dict(quantity=f'diagnostic likelihood ratio of restraint, {g}', estimate=lr,
                    lower=np.exp(np.log(lr) - 1.959964 * se), upper=np.exp(np.log(lr) + 1.959964 * se)))

# lower bound on the posterior probability that the restraint result is a false positive
p_zelen = em.loc[RESTRAINT, 'p_Zelen']
B_min = -np.e * p_zelen * np.log(p_zelen)          # Sellke, Bayarri and Berger (2001), valid for p < 1/e
for prior_odds, lab in ((14, 'prior 1 in 15'), (1, 'prior 1 in 2')):
    rec.append(dict(quantity=f'minimum posterior probability of no location effect ({lab})',
                    estimate=prior_odds * B_min / (1 + prior_odds * B_min)))
rec.append(dict(quantity='minimum Bayes factor for no location effect (Zelen p)', estimate=B_min))

# sample size for a confirmatory Wald test of the restraint-by-location interaction
p_out = 151 / 440
marg = {g: (r.n_stranger / (r.n_stranger + r.n_known), r.total_yes / (r.n_stranger + r.n_known)) for g, r in (('out', ro), ('in', ri))}
or_in = em.loc[RESTRAINT, 'OR_in']


def var_per_case(ror):
    tot = 0.0
    for g, w, th in (('out', p_out, or_in * ror), ('in', 1 - p_out, or_in)):
        ps, q = marg[g]
        u, v = 1 - ps, 1 - q
        c00 = C_plackett(u, v, th)
        cells = w * np.array([c00, u - c00, v - c00, 1 - u - v + c00])
        tot += (1 / cells).sum()
    return tot


k80 = (Z975 + stats.norm.ppf(0.80)) ** 2
for ror in (em.loc[RESTRAINT, 'OR_out'] / or_in, 0.25, 0.5):
    V = var_per_case(ror)
    rec.append(dict(quantity=f'cases for 80% power, ROR = {ror:.3f}', estimate=k80 * V / np.log(ror) ** 2))
    rec.append(dict(quantity=f'power with 440 cases, ROR = {ror:.3f}',
                    estimate=stats.norm.cdf(abs(np.log(ror)) / np.sqrt(V / 440) - Z975)))
restr = pd.DataFrame(rec)
restr.to_csv(RESULTS / 'restraint_details.csv', index=False)

pd.set_option('display.width', 200)
print(het.round(3).to_string(index=False))
print(phi_tab[['variable', 'prevalence', 'phi', 'bound', 'ratio', 'OR', 'rho']].round(3).to_string(index=False))
print(restr.round(4).to_string(index=False))
