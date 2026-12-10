"""Simulation of the stratify-and-compare strategy (article Section 3.5 and Table 3).

Eight binary predictors with the published outdoor and indoor prevalences and a latent Gaussian-copula
correlation r are generated for samples of 151 outdoor and 289 indoor cases; the relationship follows a
logistic model with the all-cases coefficients of Model 1 of Rossouw et al. (2026), with intercepts
calibrated to the observed share of strangers in each setting. Each replication fits the two
location-specific models and a pooled model with a location main effect, and records how often comparing
significance flags a "location-specific" predictor and how often formal interaction tests reject.
Runs in well under a minute; the seed reproduces the article's Table 3 exactly.
"""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import brentq
from scipy.special import expit

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # lets 'common' be found however the script is run
from common import RESULTS

rng = np.random.default_rng(20261203)
prev = {'out': np.array([54, 47, 59, 48, 21, 34, 43, 55]) / 151,
        'in': np.array([101, 87, 98, 105, 40, 63, 76, 127]) / 289}
n_s = {'out': 151, 'in': 289}
target_p = {'out': 68 / 151, 'in': 135 / 289}
# all-cases coefficients (Table 2): vulnerable, targeted, weapon, edged, fellatio, overkill, body moved, items taken
beta_pooled = np.array([-0.88, -1.39, 0.88, -0.08, 0.98, -1.06, -0.48, 0.80])


def gen_X(n, pi, r):
    R = np.full((8, 8), r)
    np.fill_diagonal(R, 1.0)
    Z = rng.multivariate_normal(np.zeros(8), R, size=n)
    return (Z > stats.norm.ppf(1 - pi)).astype(float)


def calib_intercept(pi, beta, r, target):
    Xb = gen_X(200000, pi, r) @ beta
    return brentq(lambda a: expit(a + Xb).mean() - target, -10, 10)


def irls(X, y, maxit=60):
    b = np.zeros(X.shape[1])
    for _ in range(maxit):
        mu = expit(X @ b)
        W = mu * (1 - mu)
        H = X.T @ (X * W[:, None])
        g = X.T @ (y - mu)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            return None
        b = b + step
        if np.max(np.abs(step)) < 1e-8:
            break
    if np.max(np.abs(b)) > 15:          # (quasi-)separation
        return None
    mu = np.clip(expit(X @ b), 1e-12, 1 - 1e-12)
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ (X * (mu * (1 - mu))[:, None]))))
    return b, se, np.sum(y * np.log(mu) + (1 - y) * np.log(1 - mu))


def run(scenario, r, beta_out, beta_in, reps=2000):
    a = {'out': calib_intercept(prev['out'], beta_out, r, target_p['out']),
         'in': calib_intercept(prev['in'], beta_in, r, target_p['in'])}
    B = {'out': beta_out, 'in': beta_in}
    rec, fails = [], 0
    for _ in range(reps):
        fit, data = {}, {}
        for s in ('out', 'in'):
            X = gen_X(n_s[s], prev[s], r)
            y = (rng.random(n_s[s]) < expit(a[s] + X @ B[s])).astype(float)
            data[s] = (X, y)
            fit[s] = irls(np.c_[np.ones(n_s[s]), X], y)
        Xp = np.r_[data['out'][0], data['in'][0]]
        Lp = np.r_[np.ones(151), np.zeros(289)]
        yp = np.r_[data['out'][1], data['in'][1]]
        fp = irls(np.c_[np.ones(440), Lp, Xp], yp)
        if fit['out'] is None or fit['in'] is None or fp is None:
            fails += 1
            continue
        p_out = 2 * stats.norm.sf(np.abs(fit['out'][0][1:] / fit['out'][1][1:]))
        p_in = 2 * stats.norm.sf(np.abs(fit['in'][0][1:] / fit['in'][1][1:]))
        z_int = (fit['out'][0][1:] - fit['in'][0][1:]) / np.sqrt(fit['out'][1][1:] ** 2 + fit['in'][1][1:] ** 2)
        p_int = 2 * stats.norm.sf(np.abs(z_int))
        LR = 2 * (fit['out'][2] + fit['in'][2] - fp[2])
        holm = np.sort(p_int) <= 0.05 / np.arange(8, 0, -1)
        rec.append(dict(n_sig_out=(p_out < 0.05).sum(), n_sig_in=(p_in < 0.05).sum(),
                        any_discord=np.any((p_out < 0.05) != (p_in < 0.05)), n_discord=np.sum((p_out < 0.05) != (p_in < 0.05)),
                        LR_reject=stats.chi2.sf(LR, 8) < 0.05, any_int_unadj=np.any(p_int < 0.05),
                        any_int_holm=bool(holm[0]), items_int=p_int[7] < 0.05,
                        items_pattern=(p_in[7] < 0.05) and (p_out[7] >= 0.05)))
    d = pd.DataFrame(rec)
    return dict(scenario=scenario, latent_r=r, reps_used=len(d), failed=fails,
                P_any_location_specific_by_significance=d.any_discord.mean(), mean_n_discordant=d.n_discord.mean(),
                mean_sig_outdoor=d.n_sig_out.mean(), mean_sig_indoor=d.n_sig_in.mean(),
                P_global_LR_reject=d.LR_reject.mean(), P_any_unadjusted_interaction=d.any_int_unadj.mean(),
                P_any_Holm_interaction=d.any_int_holm.mean(), P_items_interaction=d.items_int.mean(),
                P_items_sig_in_not_out=d.items_pattern.mean())


res = [run('H0: common effects', r, beta_pooled, beta_pooled) for r in (0.0, 0.3)]
b_alt_out, b_alt_in = beta_pooled.copy(), beta_pooled.copy()
b_alt_out[7], b_alt_in[7] = 0.0, 1.05
res.append(run('H1: items taken modified (out 0, in 1.05)', 0.3, b_alt_out, b_alt_in))
sim = pd.DataFrame(res)
sim.to_csv(RESULTS / 'table3_simulation.csv', index=False)

# LaTeX rows of Table 3
spec = [('At least one predictor significant in one setting only', 'P_any_location_specific_by_significance', 3),
        ("Mean number of such ``location-specific'' predictors", 'mean_n_discordant', 2),
        ('Mean number significant, outdoor model', 'mean_sig_outdoor', 2),
        ('Mean number significant, indoor model', 'mean_sig_indoor', 2),
        ('Global 8-df interaction LR test rejects', 'P_global_LR_reject', 3),
        ('Any of 8 interaction $z$-tests rejects (unadjusted)', 'P_any_unadjusted_interaction', 3),
        ('Any of 8 interaction $z$-tests rejects (Holm)', 'P_any_Holm_interaction', 3),
        ('Interaction test for \\emph{items taken} rejects', 'P_items_interaction', 3),
        ('\\emph{Items taken} significant indoors but not outdoors', 'P_items_sig_in_not_out', 3)]
lines = [' & '.join([lab] + [f'{x:.{d}f}' for x in sim[col].values]) + r' \\' for lab, col, d in spec]
(RESULTS / 'tables_tex').mkdir(exist_ok=True)
(RESULTS / 'tables_tex' / 'table3_rows.tex').write_text('\n'.join(lines) + '\n')
pd.set_option('display.width', 200)
print(sim.round(3).T.to_string())
