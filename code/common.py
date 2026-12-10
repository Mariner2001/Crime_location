"""Shared data loading, copula functions and small statistical helpers.

All analyses use only the aggregate numbers published in Tables 1 and 2 of
Rossouw, Beauregard and Chopin (2026), transcribed in ../data/.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, special, stats
from scipy.special import comb, owens_t

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
RESULTS = ROOT / 'results'
FIGURES = ROOT / 'figures'
RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)

Z975 = stats.norm.ppf(0.975)

# the 15 variables of Table 1, in the published order, and short labels used in the article
ORDER = ['Victim is female', 'Victim lived alone', 'Victim has vulnerable background', 'Victim targeted',
         'Approach victim using a con', 'Offender brought a weapon', 'Contact/personal weapon', 'Edged weapon',
         'Physical restraint was used', 'Overkill', 'Fellatio', 'Multiple sexual acts', 'Body moved',
         'Attempt to conceal body', 'Items taken']
SHORT = {'Victim has vulnerable background': 'Victim vulnerable background',
         'Approach victim using a con': 'Approach by deception (con)',
         'Physical restraint was used': 'Physical restraint used'}
# the eight predictors of the multivariable models (Table 2), in the published order
MV_ORDER = ['Victim has vulnerable background', 'Victim targeted', 'Offender brought a weapon', 'Edged weapon',
            'Fellatio', 'Overkill', 'Body moved', 'Items taken']
RESTRAINT = 'Physical restraint was used'


def load_table1():
    return pd.read_csv(DATA / 'rbc2026_table1.csv')


def load_table2():
    return pd.read_csv(DATA / 'rbc2026_table2.csv')


def load_model_fit():
    return pd.read_csv(DATA / 'rbc2026_model_fit.csv').set_index('group')


def row(t1, variable, group):
    return t1[(t1.variable == variable) & (t1.group == group)].iloc[0]


def table_2x2(r):
    """2x2 table [[stranger & X, stranger & not X], [known & X, known & not X]] for one row of Table 1."""
    return np.array([[r.stranger_yes, r.n_stranger - r.stranger_yes],
                     [r.known_yes, r.n_known - r.known_yes]], dtype=float)


def odds_ratio(r):
    (a, b), (c, d) = table_2x2(r)
    return a * d / (b * c)


def counts_yx(r):
    """Counts of (Y, X) = 00, 01, 10, 11 with Y = 1 a stranger offender and X = 1 the behaviour present."""
    return np.array([r.n_known - r.known_yes, r.known_yes, r.n_stranger - r.stranger_yes, r.stranger_yes], float)


# ----------------------------------------------------------------------------- copulas
def bvn(h, k, r):
    """Bivariate standard normal CDF via Owen's T function (exact)."""
    if abs(r) < 1e-14:
        return stats.norm.cdf(h) * stats.norm.cdf(k)
    if abs(h) < 1e-12:
        h = 1e-12
    if abs(k) < 1e-12:
        k = 1e-12
    s = np.sqrt(1 - r * r)
    c = 0.0 if h * k > 0 else 0.5
    return (0.5 * (stats.norm.cdf(h) + stats.norm.cdf(k)) - owens_t(h, (k - r * h) / (h * s))
            - owens_t(k, (h - r * k) / (k * s)) - c)


def C_gauss(u, v, r):
    return bvn(stats.norm.ppf(u), stats.norm.ppf(v), r)


def C_plackett(u, v, th):
    if abs(th - 1) < 1e-10:
        return u * v
    s = 1 + (th - 1) * (u + v)
    return (s - np.sqrt(s * s - 4 * u * v * th * (th - 1))) / (2 * (th - 1))


def C_frank(u, v, th):
    if abs(th) < 1e-10:
        return u * v
    return -np.log1p(np.expm1(-th * u) * np.expm1(-th * v) / np.expm1(-th)) / th


# family: (copula, map from unrestricted parameter, inverse map)
FAMILIES = {'Gaussian': (C_gauss, np.tanh, np.arctanh),
            'Plackett': (C_plackett, np.exp, np.log),
            'Frank': (C_frank, lambda t: t, lambda t: t)}


def cells(p, q, C, th):
    """Cell probabilities of (Y, X) = 00, 01, 10, 11 for P(Y=1) = p, P(X=1) = q and copula C(., .; th)."""
    u, v = 1 - p, 1 - q
    c00 = C(u, v, th)
    return np.array([c00, u - c00, v - c00, 1 - u - v + c00])


def sat_loglik(nlist):
    return sum((n[n > 0] * np.log(n[n > 0] / n.sum())).sum() for n in nlist)


def fit_common_copula(nlist, family):
    """Maximum likelihood with stratum-specific margins and one copula parameter common to all strata.

    Returns the optimiser result (parameters on the unrestricted scale) and the stratum-wise exact
    copula parameters (unrestricted scale)."""
    C, g, _ = FAMILIES[family]

    def nll(par):
        th = g(par[-1])
        ll = 0.0
        for s, n in enumerate(nlist):
            p, q = special.expit(par[2 * s]), special.expit(par[2 * s + 1])
            pi = cells(p, q, C, th)
            if np.any(pi <= 0):
                return 1e10
            ll += (n * np.log(pi)).sum()
        return -ll

    start, th0 = [], []
    for n in nlist:
        start += [special.logit((n[2] + n[3]) / n.sum()), special.logit((n[1] + n[3]) / n.sum())]
        p, q, pi00 = (n[2] + n[3]) / n.sum(), (n[1] + n[3]) / n.sum(), n[0] / n.sum()
        lo, hi = (-60, 60) if family == 'Frank' else (-5, 5)
        th0.append(optimize.brentq(lambda t: C(1 - p, 1 - q, g(t)) - pi00, lo, hi))
    best = None
    for st in [np.mean(th0)] + th0:
        res = optimize.minimize(nll, np.r_[start, st], method='Nelder-Mead',
                                options=dict(xatol=1e-10, fatol=1e-12, maxiter=40000, maxfev=40000))
        res = optimize.minimize(nll, res.x, method='BFGS', options=dict(gtol=1e-9))
        if best is None or res.fun < best.fun:
            best = res
    return best, th0


def tetrachoric(n):
    """Gaussian-copula (tetrachoric) correlation of a 2x2 table with counts (00, 01, 10, 11).

    Returns rho and a Wald 95% interval computed on the Fisher-z scale from the observed information."""
    def cellsG(par):
        p, q, r = special.expit(par[0]), special.expit(par[1]), np.tanh(par[2])
        return cells(p, q, C_gauss, r)

    def nll(par):
        pi = cellsG(par)
        return 1e10 if np.any(pi <= 0) else -(n * np.log(pi)).sum()

    N = n.sum()
    p, q = (n[2] + n[3]) / N, (n[1] + n[3]) / N
    t_hat = optimize.brentq(lambda t: cellsG([special.logit(p), special.logit(q), t])[0] - n[0] / N, -6, 6)
    x = np.array([special.logit(p), special.logit(q), t_hat])
    h, k = 1e-4, 3
    H = np.zeros((k, k))
    for i in range(k):
        for j in range(k):
            ei, ej = np.eye(k)[i] * h, np.eye(k)[j] * h
            H[i, j] = (nll(x + ei + ej) - nll(x + ei - ej) - nll(x - ei + ej) + nll(x - ei - ej)) / (4 * h * h)
    se = np.sqrt(np.linalg.inv(H)[2, 2])
    return np.tanh(t_hat), np.tanh(t_hat - 1.959964 * se), np.tanh(t_hat + 1.959964 * se)


# ----------------------------------------------------------------------------- tests and helpers
def zelen_exact(t_out, t_in):
    """Zelen's exact test of a common odds ratio in two 2x2 tables.

    Each table is given as (stranger with X, number of strangers, known with X, number of known offenders);
    the test conditions on all margins and on the total number of strangers with X."""
    def parts(t):
        a, n1, c, n0 = t
        m1 = a + c
        return a, n1, n0, m1, max(0, m1 - n0), min(n1, m1)

    a1, n11, n01, m11, lo1, hi1 = parts(t_out)
    a2, n12, n02, m12, lo2, hi2 = parts(t_in)
    S, probs = a1 + a2, {}
    for x in range(lo1, hi1 + 1):
        y = S - x
        if lo2 <= y <= hi2:
            probs[x] = (comb(n11, x, exact=True) * comb(n01, m11 - x, exact=True)
                        * comb(n12, y, exact=True) * comb(n02, m12 - y, exact=True))
    tot = sum(probs.values())
    pobs = probs[a1] / tot
    return sum(v / tot for v in probs.values() if v / tot <= pobs * (1 + 1e-7))


def wilson(x, n, z=1.959964):
    p = x / n
    c = (p + z ** 2 / (2 * n)) / (1 + z ** 2 / n)
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / (1 + z ** 2 / n)
    return p, c - h, c + h


def power_two_sided(b, se):
    t = np.abs(b) / se
    return stats.norm.cdf(t - Z975) + stats.norm.cdf(-t - Z975)


def poisson_binomial(ps):
    pmf = np.array([1.0])
    for p in ps:
        pmf = np.convolve(pmf, [1 - p, p])
    return pmf
