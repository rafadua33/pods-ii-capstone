"""Q5 page 1 (workstream C): draw figures from saved results (no refitting).

Run after structure_workflow.py:   python questions_5/structure_figures.py

  figures/q5_structure_projections.png   THE page-1 figure: PCA | t-SNE of the shared axes,
                                         coloured by the shared label, DBSCAN outliers ringed
  figures/q5_structure_raw_pca_failed.png backup / video only: PCA of the 40 raw measures

Colours are page 2's type colours, so a type looks the same on both pages. The action
colours (green, cyan, orange, red) are never used here: on page 2, orange means "warn".
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import decisions as dec
import provisional_posteriors as pp

HERE = Path(__file__).resolve().parent
RES, FIG = HERE / 'output', HERE / 'figures'
TYPES = dec.TYPES
COLOR = {'normie': '#a6a6a6', 'pro': '#1f77b4', 'cheater': '#9467bd', 'griefer': '#8c564b'}  # page 2's
TEXT, MUTED = '#111111', '#666666'

plt.rcParams.update({
    'font.size': 9, 'axes.titlesize': 10, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': '#bbbbbb', 'legend.frameon': False, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
})


def read_csv(name):
    with (RES / name).open() as f:
        return list(csv.DictReader(f))


def num(key):
    return json.loads((RES / 'q5_structure.json').read_text())[key]['value']


def shared_labels():
    _, P = dec.load_posteriors(pp.POSTERIOR_FILE)
    return P.argmax(1)


def outlier_mask():
    return np.array([r['is_outlier'] == '1' for r in read_csv('q5_outliers.csv')])


def scatter(ax, xy, labels, outliers=None):
    for i, t in enumerate(TYPES):                       # normies first, rarer types on top
        m = labels == i
        ax.scatter(xy[m, 0], xy[m, 1], s=1.6 if t == 'normie' else 2.6, c=COLOR[t],
                   alpha=.35 if t == 'normie' else .75, linewidths=0, rasterized=True,
                   label=f'{t} ({m.sum():,})')
    if outliers is not None:
        ax.scatter(xy[outliers, 0], xy[outliers, 1], s=9, facecolors='none', edgecolors='#333333',
                   linewidths=.3, alpha=.55, rasterized=True, label=f'DBSCAN outlier ({outliers.sum()})')
    ax.set_xticks([]); ax.set_yticks([])


def label_groups(ax, xy, labels, toward=1.0):
    """Name each rare group beside its densest part: nudged toward the centre (toward=1) or outward (-1)."""
    centre = np.median(xy, axis=0)
    span = xy.max(0) - xy.min(0)
    for i, t in enumerate(TYPES):
        if t == 'normie':
            continue
        c = np.median(xy[labels == i], axis=0)
        d = toward * (centre - c) / (np.linalg.norm((centre - c) / span) + 1e-9)
        pos = c + 0.16 * d / np.linalg.norm(d / span)
        ax.annotate(t, c, xytext=pos, fontsize=8.5, fontweight='bold', color=TEXT, ha='center', va='center',
                    bbox=dict(boxstyle='round,pad=0.2', fc='white', ec=COLOR[t], lw=1.2, alpha=.92),
                    arrowprops=dict(arrowstyle='-', color=COLOR[t], lw=.8))


def fig_projections(labels, outliers):
    rows = read_csv('projections.csv')
    pca = np.array([[float(r['pca1']), float(r['pca2'])] for r in rows])
    ts = np.array([[float(r['tsne30_1']), float(r['tsne30_2'])] for r in rows])
    var = num('shared_pca_var_pc1_pc2')
    pur_p, pur_t = num('neighbour_purity_pca'), num('neighbour_purity_tsne30')
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.3))
    scatter(ax[0], pca, labels)
    label_groups(ax[0], pca, labels, toward=-1.0)
    ax[0].set_title(f'PCA (PC1 {var[0]:.0%}, PC2 {var[1]:.0%} of variance)', loc='left')
    ax[0].set_xlabel(f"cheaters' same-type neighbours: {pur_p['cheater']:.0%}", color=MUTED)
    scatter(ax[1], ts, labels, outliers)
    label_groups(ax[1], ts, labels)
    ax[1].set_title('t-SNE (perplexity 30), outliers ringed', loc='left')
    ax[1].set_xlabel(f"cheaters' same-type neighbours: {pur_t['cheater']:.0%}", color=MUTED)
    ax[1].legend(loc='upper center', bbox_to_anchor=(-.05, -.12), ncol=5, fontsize=7.5, markerscale=3,
                 handletextpad=.2, columnspacing=.9)
    fig.savefig(FIG / 'q5_structure_projections.png')
    plt.close(fig)


def fig_raw_pca(labels):
    xy = np.loadtxt(RES / 'raw_pca_coords.csv', delimiter=',', skiprows=1)
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    scatter(ax, xy, labels)
    ax.set_title(f'PCA of the 40 raw measures: PC1 ({num("raw_pc1_var"):.0%}) is volume', loc='left')
    ax.set_xlabel('PC1: km, hours, points, lobbies, races'); ax.set_ylabel('PC2')
    ax.legend(loc='upper right', fontsize=7, markerscale=3, handletextpad=.2)
    fig.savefig(FIG / 'q5_structure_raw_pca_failed.png')
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    labels = shared_labels()
    fig_projections(labels, outlier_mask())
    fig_raw_pca(labels)
    print('figures written to', FIG)


if __name__ == '__main__':
    main()
