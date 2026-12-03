"""Figures for paper v2, drawn only from data/summary.json (and a fixed architecture sketch)."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
OUT = HERE / 'figures'; OUT.mkdir(exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
S = json.loads((HERE / 'data/summary.json').read_text())

SURFACE, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
SERIES = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']  # validated: scripts/validate_palette.js (light)
NAMES = {'KW': 'Keyword (BM25)', 'SEM': 'Semantic', 'HYB': 'Hybrid (RRF)', 'DEP': 'Hybrid + dependency',
         'GRAPH': 'Graph only', 'TS_LEX': 'Typesense lexical', 'DEP_noT': 'Dependency, no temporal',
         'DEP_noProp': 'Dependency, no Eq. 2', 'DEP_oracle': 'Dependency, true graph'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': GRID, 'axes.labelcolor': INK2,
                     'xtick.color': INK2, 'ytick.color': INK2, 'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE})


def clean(ax, axis='x'):
    for s in ('top', 'right', 'left' if axis == 'x' else 'bottom'):
        ax.spines[s].set_visible(False)
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


# Fig 1: architecture
fig, ax = plt.subplots(figsize=(7.2, 2.4))
ax.set_xlim(-1.5, 100.5); ax.set_ylim(0, 34); ax.axis('off')
BW = 17
boxes = {'ev': (0, 13, 'Order evidence\n(log, trace, ticket,\ndependency map)'),
         'kw': (20.5, 22, 'BM25 index'), 'sem': (20.5, 4, 'Vector index\n(MiniLM, Typesense)'),
         'rrf': (41, 13, 'Weighted RRF\n0.7 / 0.3, k = 60'), 'dep': (61.5, 13, 'Dependency check\npath + time order'),
         'dx': (82, 13, 'Diagnosis record\norigin, category,\nevidence, conflicts')}
for x, y, t in boxes.values():
    ax.add_patch(FancyBboxPatch((x, y), BW, 8, boxstyle='round,pad=0.4,rounding_size=1.2', fc='#eef3fb', ec='#2a78d6', lw=1))
    ax.text(x + BW / 2, y + 4, t, ha='center', va='center', fontsize=6.4, color=INK)
def arrow(a, b, ya=4, yb=4):
    (xa, ya0, _), (xb, yb0, _) = boxes[a], boxes[b]
    ax.annotate('', xy=(xb - 0.5, yb0 + yb), xytext=(xa + BW + 0.5, ya0 + ya), arrowprops=dict(arrowstyle='->', color=INK2, lw=1))
arrow('ev', 'kw'); arrow('ev', 'sem'); arrow('kw', 'rrf'); arrow('sem', 'rrf'); arrow('rrf', 'dep'); arrow('dep', 'dx')
ax.text(70, 30, 'case dependency graph\n(may be stale)', ha='center', fontsize=7, color=INK2)
ax.annotate('', xy=(70, 21.6), xytext=(70, 28.6), arrowprops=dict(arrowstyle='->', color=INK2, lw=1))
fig.savefig(OUT / 'fig1_architecture.png', dpi=200, bbox_inches='tight'); plt.close(fig)

# Fig 2: pooled joint accuracy with 95% CI, one series
arms = ['GRAPH', 'TS_LEX', 'KW', 'DEP_noT', 'SEM', 'HYB', 'DEP', 'DEP_noProp', 'DEP_oracle']
P = S['pooled']['arms']
fig, ax = plt.subplots(figsize=(6.4, 3.4))
for i, a in enumerate(arms):
    m = P[a]['joint_ok']; v = m['mean'] * 100; lo, hi = (c * 100 for c in m['ci95'])
    ax.barh(i, v, height=0.62, color=SERIES[0] if a in ('KW', 'SEM', 'HYB', 'DEP') else '#9db9e3')
    ax.plot([lo, hi], [i, i], color=INK, lw=1.2)
    ax.text(hi + 1, i, f'{v:.1f}%', va='center', fontsize=8, color=INK)
ax.set_yticks(range(len(arms)), [NAMES[a] for a in arms]); ax.set_xlim(0, 80)
ax.set_xlabel('Correct origin and category, % of 710 test cases (bars: 95% bootstrap CI)')
clean(ax)
fig.savefig(OUT / 'fig2_joint_accuracy.png', dpi=200, bbox_inches='tight'); plt.close(fig)

# Fig 3: per-category joint accuracy, four main arms
cats = [('inventory_mismatch', 'Inventory\nmismatch'), ('provisioning_rejection', 'Provisioning\nrejection'),
        ('dependency_timeout', 'Dependency\ntimeout'), ('identity_validation', 'Identity\nvalidation')]
main = ['KW', 'SEM', 'HYB', 'DEP']
B = S['by_category_pooled']
fig, ax = plt.subplots(figsize=(7.2, 3.2))
w = 0.2
for k, a in enumerate(main):
    xs, vs = [], []
    for i, (c, _) in enumerate(cats):
        v = 100 * B[c][a]['joint_ok'] / B[c]['n']; x = i + (k - 1.5) * w
        xs.append(x); vs.append(v)
        ax.text(x, v + 1, f'{v:.0f}', ha='center', fontsize=7, color=INK)
    ax.bar(xs, vs, width=w - 0.02, color=SERIES[k], label=NAMES[a])
ax.set_xticks(range(len(cats)), [f'{l}\n(n = {B[c]["n"]})' for c, l in cats]); ax.set_ylim(0, 85)
ax.set_ylabel('Correct origin and category (%)')
ax.legend(ncol=4, frameon=False, loc='upper center', bbox_to_anchor=(0.5, 1.13), fontsize=8)
clean(ax, 'y')
fig.savefig(OUT / 'fig3_by_category.png', dpi=200, bbox_inches='tight'); plt.close(fig)

# Fig 4: where the dependency step helps and hurts
conds = [('by_origin_visible', 'True', 'Origin event\nvisible'), ('by_origin_visible', 'False', 'Origin event\nnot visible'),
         ('by_stale_graph', 'False', 'Graph\ncurrent'), ('by_stale_graph', 'True', 'Graph\nstale')]
sub = ['HYB', 'DEP', 'DEP_oracle']
fig, ax = plt.subplots(figsize=(7.2, 3.0))
w = 0.26
for k, a in enumerate(sub):
    xs, vs = [], []
    for i, (f, g, _) in enumerate(conds):
        v = 100 * S[f][g][a]['joint_ok'] / S[f][g]['n']; x = i + (k - 1) * w
        xs.append(x); vs.append(v)
        ax.text(x, v + 1, f'{v:.0f}', ha='center', fontsize=7, color=INK)
    ax.bar(xs, vs, width=w - 0.02, color=['#1baf7a', '#eda100', '#e87ba4'][k], label=NAMES[a])
ax.set_xticks(range(len(conds)), [f'{l}\n(n = {S[f][g]["n"]})' for f, g, l in conds]); ax.set_ylim(0, 105)
ax.set_ylabel('Correct origin and category (%)')
ax.legend(ncol=3, frameon=False, loc='upper center', bbox_to_anchor=(0.5, 1.14), fontsize=8)
clean(ax, 'y')
fig.savefig(OUT / 'fig4_conditions.png', dpi=200, bbox_inches='tight'); plt.close(fig)
print('written to', OUT)
