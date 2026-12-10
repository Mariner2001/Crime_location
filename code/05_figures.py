"""Figures 1 and 2 of the article, drawn from the result files written by scripts 01 to 04.

Figure 1: tetrachoric correlation with a stranger offender by location (a) and p-values of the
location-invariance tests under three copula families (b).
Figure 2: adjusted odds ratios in the three published models (a) and the distribution of the number of
significant predictors expected in each model if effects were equal in both settings (b).
"""
import matplotlib

matplotlib.use('Agg')
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # lets 'common' be found however the script is run
from common import FIGURES, MV_ORDER, ORDER, RESULTS, SHORT, load_table2, poisson_binomial

matplotlib.rcParams.update({
    'font.family': 'sans-serif', 'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9,
    'legend.fontsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.linewidth': 0.6,
    'xtick.direction': 'out', 'ytick.direction': 'out', 'xtick.major.size': 3, 'ytick.major.size': 3,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'axes.spines.top': False, 'axes.spines.right': False,
    'legend.frameon': False, 'savefig.dpi': 400, 'savefig.bbox': 'tight', 'axes.titleweight': 'normal',
    'axes.titlelocation': 'left', 'lines.linewidth': 1.5, 'patch.linewidth': 0.6,
    'pdf.fonttype': 42, 'ps.fonttype': 42})
C_OUT, C_IN, C_ALL = '#E69F00', '#0072B2', '#6b6b6b'


def panel_letter(ax, letter, dx):
    ax.text(dx, 1.02, letter, transform=ax.transAxes, fontweight='bold', fontsize=10, va='bottom', ha='left')


tet = pd.read_csv(RESULTS / 'tetrachoric_by_location.csv')
em = pd.read_csv(RESULTS / 'table1_bivariate_tests.csv').set_index('variable')
cmp = pd.read_csv(RESULTS / 'table2_location_comparison.csv', index_col=0)
t2 = load_table2()

# ----------------------------------------------------------------------------- Figure 1
fig, (ax, bx) = plt.subplots(1, 2, figsize=(5.3, 4.9), sharey=True,
                             gridspec_kw=dict(width_ratios=[1.5, 1], wspace=0.06))
y = np.arange(len(ORDER))[::-1]
for g, col, dy, lab in [('out', C_OUT, 0.17, 'Outdoor (n = 151)'), ('in', C_IN, -0.17, 'Indoor (n = 289)')]:
    d = tet[tet.group == g].set_index('variable').loc[ORDER]
    ax.errorbar(d.rho, y + dy, xerr=[d.rho - d.rho_lo, d.rho_hi - d.rho], fmt='o', ms=4, color=col, ecolor=col,
                elinewidth=1, capsize=0, label=lab)
ax.axvline(0, color='0.6', lw=0.8, zorder=0)
ax.set_yticks(y)
ax.set_yticklabels([SHORT.get(v, v) for v in ORDER])
ax.set_xlabel('Tetrachoric correlation with stranger')
ax.set_title('Association by location')
ax.set_xlim(-1.0, 1.0)
ax.set_xticks([-1, -0.5, 0, 0.5])
ax.margins(y=0.03)
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.14), ncol=1, handletextpad=0.3, borderaxespad=0)
for fam, mk, dy, lab in [('Plackett', 'o', 0.22, 'Plackett (= logistic interaction)'), ('Gaussian', 's', 0.0, 'Gaussian'),
                         ('Frank', 'x', -0.22, 'Frank')]:
    p = em.loc[ORDER, f'p_{fam}'].values
    if mk == 'x':
        bx.scatter(p, y + dy, marker=mk, s=24, color='k', linewidths=0.9, label=lab, zorder=3)
    else:
        bx.scatter(p, y + dy, marker=mk, s=18, facecolors='k' if mk == 'o' else 'none', edgecolors='k',
                   linewidths=0.9, label=lab, zorder=3)
bx.axvline(0.05, color='0.4', lw=0.8, ls='--', zorder=0)
bx.set_xscale('log')
bx.set_xlim(1.6, 5e-5)
bx.xaxis.set_major_locator(FixedLocator([1, 0.1, 0.01, 0.001, 0.0001]))
bx.xaxis.set_minor_locator(NullLocator())
bx.xaxis.set_major_formatter(FixedFormatter(['1', '0.1', '0.01', '0.001', '10⁻⁴']))
bx.set_xlabel('Invariance test p-value')
bx.set_title('Location-invariance tests')
bx.legend(loc='upper center', bbox_to_anchor=(0.45, -0.14), ncol=1, handletextpad=0.2, borderaxespad=0)
bx.tick_params(axis='y', length=0)
panel_letter(ax, 'a', -0.78)
panel_letter(bx, 'b', -0.14)
fig.savefig(FIGURES / 'Figure_1.pdf')
fig.savefig(FIGURES / 'Figure_1.png', dpi=600)
plt.close(fig)

# ----------------------------------------------------------------------------- Figure 2
fig, (ax, bx) = plt.subplots(1, 2, figsize=(5.55, 3.2), gridspec_kw=dict(width_ratios=[1.45, 1], wspace=0.4))
y = np.arange(len(MV_ORDER))[::-1]
for g, col, dy, mk, lab in [('out', C_OUT, 0.2, 'o', 'Outdoor model'), ('all', C_ALL, 0.0, 'D', 'All-cases model'),
                            ('in', C_IN, -0.2, 'o', 'Indoor model')]:
    d = t2[t2.group == g].set_index('variable').loc[MV_ORDER]
    o, lo, hi = np.exp(d.B), np.exp(d.B - 1.959964 * d.SE), np.exp(d.B + 1.959964 * d.SE)
    ax.errorbar(o, y + dy, xerr=[o - lo, hi - o], fmt=mk, ms=3.6 if mk == 'D' else 4, color=col, ecolor=col,
                elinewidth=1, capsize=0, label=lab, zorder=3 if g != 'all' else 2)
ax.axvline(1, color='0.6', lw=0.8, zorder=0)
ax.set_xscale('log')
ax.set_xlim(0.04, 20)
ax.xaxis.set_major_locator(FixedLocator([0.05, 0.1, 0.25, 0.5, 1, 2, 4, 10]))
ax.xaxis.set_minor_locator(NullLocator())
ax.xaxis.set_major_formatter(FixedFormatter(['0.05', '0.1', '0.25', '0.5', '1', '2', '4', '10']))
ax.set_yticks(y)
ax.set_yticklabels([SHORT.get(v, v) for v in MV_ORDER])
ax.set_xlabel('Adjusted odds ratio, stranger offender')
ax.set_title('Location estimates overlap')
ax.legend(loc='upper center', bbox_to_anchor=(0.3, -0.2), ncol=3, handletextpad=0.2, columnspacing=0.8, borderaxespad=0)
po, pi_ = poisson_binomial(cmp.loc[MV_ORDER, 'power_out'].values), poisson_binomial(cmp.loc[MV_ORDER, 'power_in'].values)
k = np.arange(9)
bx.bar(k - 0.2, po, width=0.38, color=C_OUT)
bx.bar(k + 0.2, pi_, width=0.38, color=C_IN)
obs_o, obs_i = int(cmp.sig_out_reported.sum()), int(cmp.sig_in_reported.sum())
bx.plot([obs_o - 0.2], [po[obs_o] + 0.03], marker='v', color=C_OUT, ms=6, ls='none')
bx.plot([obs_i + 0.2], [pi_[obs_i] + 0.03], marker='v', color=C_IN, ms=6, ls='none')
bx.set_xticks(k)
bx.set_xlim(-0.7, 8.7)
bx.set_ylim(0, 0.42)
bx.set_xlabel('Significant predictors (of 8)')
bx.set_ylabel('Probability if effects equal')
bx.set_title('Fewer outdoors, as $n$ predicts')
hand = [mpatches.Patch(color=C_OUT, label='Outdoor'), mpatches.Patch(color=C_IN, label='Indoor'),
        mlines.Line2D([], [], color='0.25', marker='v', ls='none', ms=6, label='Reported')]
bx.legend(handles=hand, loc='upper left', handletextpad=0.3, borderaxespad=0.2)
panel_letter(ax, 'a', -0.72)
panel_letter(bx, 'b', -0.34)
fig.savefig(FIGURES / 'Figure_2.pdf')
fig.savefig(FIGURES / 'Figure_2.png', dpi=600)
plt.close(fig)
print('written:', sorted(p.name for p in FIGURES.iterdir()))
