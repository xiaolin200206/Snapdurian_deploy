"""Fig. 3: iWildCam retrospective replication (converged linear heads, 100 epochs, batch 1024).
a: per transition, swap - baseline for the preceding location (blue), the four other-chain locations (grey),
   and end-to-end fine-tuning (orange, first transition of each chain).
b: effect against species shared with the target location, all 30 linear swaps.
Usage: python fig_iwc.py RESULTS_DIR DESIGN_JSON OUT_PREFIX
"""
import sys, os, json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

res, design_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': '#9c9c9c', 'axes.linewidth': 0.6, 'xtick.color': '#555',
    'ytick.color': '#555', 'axes.labelcolor': '#333'})
BLUE, ORANGE, GREY, TXT = '#257de0', '#f47230', '#9a9a9a', '#222'

design = json.load(open(design_path))
loc = lambda c, p: design['chains'][c]['sites'][p]['location']
s = pd.read_csv(os.path.join(res, 'controls_edge_summary_e100_b1024.csv'))
ft = pd.read_csv(os.path.join(res, 'finetune_edge_summary.csv'))
edges = [(c, k) for c in (0, 1) for k in (0, 1, 2)]

fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={'width_ratios': [1.45, 1]})
for i, (c, k) in enumerate(edges):
    e = s[(s.chain == c) & (s.step == k)]
    o = e[e.condition != 'swap_source'].sort_values('condition')
    for j, r in enumerate(o.itertuples()):
        ax.scatter(i - 0.22 + j * 0.05, r.mean_difference, s=12, color=GREY, edgecolor='white', lw=0.4, zorder=2,
                   label='Other new location' if (i == 0 and j == 0) else None)
    r = e[e.condition == 'swap_source'].iloc[0]
    ax.plot([i] * 2, [r.ci_low, r.ci_high], color=BLUE, lw=1.2, solid_capstyle='round')
    ax.scatter(i, r.mean_difference, s=28, color=BLUE, edgecolor='white', lw=0.8, zorder=3,
               label='Preceding location' if i == 0 else None)
    f = ft[(ft.chain == c) & (ft.step == k)]
    if len(f):
        f = f.iloc[0]
        ax.plot([i + 0.2] * 2, [f.bootstrap_ci_low, f.bootstrap_ci_high], color=ORANGE, lw=1.2, solid_capstyle='round')
        ax.scatter(i + 0.2, f.mean_difference, s=26, marker='s', color=ORANGE, edgecolor='white', lw=0.8, zorder=3,
                   label='Preceding, fine-tuned' if c == 0 else None)
ax.axhline(0, color='#bbb', lw=0.6)
ax.axvline(2.5, color='#e3e3e3', lw=0.6)
ax.set_xticks(range(6))
ax.set_xticklabels([f"{loc(c, k)}→{loc(c, k + 1)}" for c, k in edges], fontsize=7)
ax.set_xlabel('Transition (location → next location)')
ax.set_ylabel('Swap − baseline, macro recall')
ax.grid(axis='y', color='#eee', lw=0.5); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=6.5, loc='upper left', ncol=1)
yl = ax.get_ylim()
ax.text(1, yl[1], 'Chain 1', ha='center', va='bottom', fontsize=7, color='#666')
ax.text(4, yl[1], 'Chain 2', ha='center', va='bottom', fontsize=7, color='#666')
ax.set_title('a', loc='left', fontweight='bold', color=TXT, pad=10)

oth = s[s.condition != 'swap_source']; src = s[s.condition == 'swap_source']
bx.scatter(oth.species_overlap_with_target, oth.mean_difference, s=16, color=GREY, edgecolor='white', lw=0.5, zorder=2)
bx.scatter(src.species_overlap_with_target, src.mean_difference, s=28, color=BLUE, edgecolor='white', lw=0.8, zorder=3)
bx.axhline(0, color='#bbb', lw=0.6)
bx.set_xlabel('Species shared with the next location')
bx.set_ylabel('Swap − baseline, macro recall')
bx.grid(axis='y', color='#eee', lw=0.5); bx.set_axisbelow(True)
bx.set_title('b', loc='left', fontweight='bold', color=TXT, pad=10)

fig.tight_layout()
fig.savefig(out + '.png', dpi=300); fig.savefig(out + '.pdf')
print('saved', out)
