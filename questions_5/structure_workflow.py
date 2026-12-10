"""Q5 page 1 (workstream C): the structure of the league, on the SHARED model.

Run from the repo root (about 4 minutes):
    python questions_5/provisional_posteriors.py   # D's shared model (only if its output is missing)
    python questions_5/structure_workflow.py       # this file
    python questions_5/structure_figures.py        # the page-1 figure (+ one backup figure)

Two models, two roles (agreed with workstream D, REPLY_TO_REVIEW.md section 5):
  * The SHARED model (D's league_axes.py + provisional_posteriors.py) is the one page 1
    and page 2 report. This script never refits or overwrites its posteriors; it only
    reads them, and it computes everything page 1 says about structure on its axes:
    PCA vs t-SNE, k-means vs DBSCAN, outliers, and the smoothing check.
  * The CROSS-CHECK model (league_features.py) is C's own, independently built mixture
    with its own axes, k rule and mapping rule. It exists only to be compared with the
    shared model.

Writes to questions_5/output/ (none of these names is D's):
  q5_structure.json              every number page 1 quotes, with a note
  q5_outliers.csv                player_id, dbscan_cluster, is_outlier (for page 2's example 13)
  q5_crosscheck_posteriors.csv   the cross-check model's probabilities
  q5_crosscheck_summary.json     agreement with the shared model, computed with decisions.py
  dbscan_grid.csv, kmeans_vs_shared.csv, smoothing_check.csv, raw_pca_*.csv, projections.csv
"""
import csv
import json
import time
from pathlib import Path

import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors

import decisions as dec
import league_axes as la
import league_features as lf
import provisional_posteriors as pp

HERE = Path(__file__).resolve().parent
RESULTS = HERE / 'output'
SHARED_POSTERIORS = pp.POSTERIOR_FILE                  # D's file: read, never written here
CROSSCHECK_POSTERIORS = RESULTS / 'q5_crosscheck_posteriors.csv'
CROSSCHECK_SUMMARY = RESULTS / 'q5_crosscheck_summary.json'
SEED = 112                                             # team seed (same as Q1/Q2 and D)
TYPES = dec.TYPES                                      # normie, pro, cheater, griefer
DBSCAN_MIN_SAMPLES = 2 * len(la.AXES)                  # rule of thumb: 2 x number of axes = 14
SMOOTHING = {'default': (None, None), 'doubled': (62, 12), 'token': (2, 0.3)}

NUMBERS = {}


def record(key, value, note=''):
    """Every number page 1 quotes goes through here (then into q5_structure.json)."""
    if isinstance(value, (np.floating, np.integer)):
        value = value.item()
    NUMBERS[key] = {'value': value, 'note': note}


def write_csv(name, header, rows):
    with (RESULTS / name).open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def r3(x):
    return float(np.round(x, 3))


def counts_by_label(mask, labels):
    return {t: int((mask & (labels == i)).sum()) for i, t in enumerate(TYPES)}


# ------------------------------------------------------------------ inputs ---
def load_shared():
    """League data, shared axes and the shared posteriors, checked to line up row by row."""
    ids, data = la.load_league()
    logic = lf.check_logic(data)
    if not all(logic.values()):
        raise ValueError(f'League logic checks failed: {logic}')
    if not SHARED_POSTERIORS.exists():
        raise FileNotFoundError(f'{SHARED_POSTERIORS} is missing. Run: python questions_5/provisional_posteriors.py')
    ids_p, P = dec.load_posteriors(SHARED_POSTERIORS)    # checks rows sum to 1, no duplicates
    if not np.array_equal(ids_p, ids):
        raise ValueError('Shared posteriors are not in League row order; page 1 cannot match players.')
    axes = la.build_axes(data)
    Z = la.axes_matrix(axes)
    record('n_players', len(ids), 'rows in PTB_VI_League.csv')
    record('logic_checks_passed', f'{sum(logic.values())}/{len(logic)}', '; '.join(logic))
    record('shared_axes', list(la.AXES), 'axes of the shared model (league_axes.AXES)')
    record('shared_smoothing_pseudo_exposure', {'encounters': r3(np.percentile(data['peer_encounters'], 5)),
                                                'lobbies': r3(np.percentile(data['shared_lobbies'], 5))},
           "league_axes default: 5th percentile of each exposure, added at the league's average rate")
    return ids, data, axes, Z, P


# ------------------------------------------------------- 1. failed approach ---
def failed_raw_pca(data, labels):
    """What we tried first: PCA and k-means on all 40 raw measures (log1p, z-scored)."""
    names = list(data)
    R = np.log1p(np.column_stack([data[c] for c in names]))
    R = (R - R.mean(0)) / R.std(0)
    pca = PCA(random_state=SEED).fit(R)
    evr = pca.explained_variance_ratio_
    load1 = pca.components_[0] * np.sign(pca.components_[0].sum())
    record('raw_pc1_var', r3(evr[0]), 'share of variance on PC1 of the 40 z-scored log1p League measures')
    record('raw_pc1_top_loadings', [names[i] for i in np.argsort(-load1)[:8]], 'largest PC1 loadings: volume counts')
    km = KMeans(4, n_init=10, random_state=SEED).fit(R)
    hours = sorted(round(float(np.median(data['hours_played'][km.labels_ == c])), 1) for c in range(4))
    record('raw_kmeans_cluster_median_hours', hours, 'k-means(4) on the raw measures: clusters differ by hours played')
    record('raw_kmeans_ari_vs_shared', r3(adjusted_rand_score(labels, km.labels_)),
           'agreement of raw k-means(4) with the shared most-likely labels (0 = chance)')
    np.savetxt(RESULTS / 'raw_pca_coords.csv', pca.transform(R)[:, :2], fmt='%.4f', delimiter=',',
               header='pc1,pc2', comments='')
    write_csv('raw_pca_variance.csv', ['component', 'explained_variance_ratio'],
              [[i + 1, r3(v)] for i, v in enumerate(evr[:10])])
    print(f'1. raw PCA: PC1 = {evr[0]:.3f}')


# ------------------------------------------------------------- 2. k-means ---
def kmeans_vs_shared(Z, labels):
    """k-means on the shared Z: hard labels only, and how pure are its clusters?"""
    rows = []
    for k in (4, 7):
        lab = KMeans(k, n_init=10, random_state=SEED).fit(Z).labels_
        for c in range(k):
            rows.append([k, c, *[int(((lab == c) & (labels == i)).sum()) for i in range(4)]])
        record(f'kmeans{k}_ari_vs_shared', r3(adjusted_rand_score(labels, lab)),
               f'adjusted Rand index, k-means(k={k}) on the shared Z vs the shared labels')
        cheat = labels == 2
        home = int(np.bincount(lab[cheat], minlength=k).argmax())
        in_home = lab == home
        record(f'kmeans{k}_cheater_cluster', {
            'cheaters_in_it': int((in_home & cheat).sum()), 'cheaters_total': int(cheat.sum()),
            'others_in_it': counts_by_label(in_home & ~cheat, labels),
            'cheater_share_of_cluster': r3((in_home & cheat).sum() / in_home.sum())},
            f'the k-means(k={k}) cluster holding most shared cheaters, and who else is in it')
    write_csv('kmeans_vs_shared.csv', ['k', 'cluster', *[f'n_{t}' for t in TYPES]], rows)
    print('2. k-means compared')


# -------------------------------------------------------------- 3. DBSCAN ---
def dbscan_outliers(ids, Z, labels, P):
    """DBSCAN on the shared Z: an outlier flag, plus the evidence of where density gaps are."""
    nn = NearestNeighbors(n_neighbors=DBSCAN_MIN_SAMPLES).fit(Z)
    kd = np.sort(nn.kneighbors(Z)[0][:, -1])
    x = np.linspace(0, 1, len(kd))
    y = (kd - kd[0]) / (kd[-1] - kd[0])
    eps = round(float(kd[int(np.argmax(x - y))]), 2)   # knee: farthest point below the chord
    grid, chosen = [], None
    for e in sorted({1.2, 1.3, 1.4, eps, 1.6, 1.8, 2.0}):
        lab = DBSCAN(eps=e, min_samples=DBSCAN_MIN_SAMPLES).fit(Z).labels_
        if e == eps:
            chosen = lab
        sizes = sorted(np.bincount(lab[lab >= 0]), reverse=True) if (lab >= 0).any() else []
        grid.append([e, int(lab.max() + 1), int((lab == -1).sum()), ';'.join(map(str, sizes)),
                     *counts_by_label(lab == -1, labels).values()])
    write_csv('dbscan_grid.csv', ['eps', 'n_clusters', 'n_noise', 'cluster_sizes',
                                  *[f'noise_{t}' for t in TYPES]], grid)
    noise = chosen == -1
    write_csv('q5_outliers.csv', ['player_id', 'dbscan_cluster', 'is_outlier'],
              [[ids[i], int(chosen[i]), int(noise[i])] for i in range(len(ids))])
    small = {}
    for c in range(1, chosen.max() + 1):                # cluster 0 is the main body
        m = chosen == c
        small[str(c)] = {'players': int(m.sum()), 'by_shared_label': counts_by_label(m, labels),
                         'mean_z': {a: r3(Z[m, j].mean()) for j, a in enumerate(la.AXES)}}
    top = P.max(1)
    record('dbscan', {
        'min_samples': DBSCAN_MIN_SAMPLES, 'eps': eps,
        'eps_rule': 'knee of the sorted distances to the 14th nearest neighbour (the point farthest below the chord)',
        'n_clusters': int(chosen.max() + 1), 'n_noise': int(noise.sum()),
        'noise_by_shared_label': counts_by_label(noise, labels),
        'noise_share_by_shared_label': {t: r3((noise & (labels == i)).sum() / (labels == i).sum()) for i, t in enumerate(TYPES)},
        'main_cluster_size': int((chosen == 0).sum()), 'smaller_clusters': small,
        'noise_range_over_grid': [min(g[2] for g in grid), max(g[2] for g in grid)],
        'eps_range_over_grid': [min(g[0] for g in grid), max(g[0] for g in grid)],
        'outliers_top_p_at_least_0_9': r3((top[noise] >= .9).mean()),
        'all_players_top_p_at_least_0_9': r3((top >= .9).mean()),
    }, 'DBSCAN on the shared Z; noise points are the outlier flag page 2 reads')
    print(f'3. DBSCAN eps {eps}: {int(chosen.max() + 1)} clusters, {int(noise.sum())} outliers')
    return chosen


# ---------------------------------------------------------- 4. projections ---
def projections(Z, labels):
    pca = PCA(random_state=SEED).fit(Z)
    E = pca.transform(Z)
    record('shared_pca_var_pc1_pc2', [r3(v) for v in pca.explained_variance_ratio_[:2]], 'PCA on the 7 shared axes')
    load = {a: [r3(pca.components_[j][i]) for j in range(3)] for i, a in enumerate(la.AXES)}
    record('shared_pca_loadings_pc1_pc3', load, 'loadings of each shared axis on PC1, PC2, PC3')
    sr = la.AXES.index('speed_residual')
    record('speed_residual_main_pc', int(np.argmax(np.abs(pca.components_[:, sr]))) + 1,
           'the principal component on which speed_residual loads most (1 = PC1)')
    t0 = time.time()
    T = TSNE(2, perplexity=30, init='pca', random_state=SEED).fit_transform(Z)
    T50 = TSNE(2, perplexity=50, init='pca', random_state=SEED + 1).fit_transform(Z)
    print(f'4. t-SNE in {time.time() - t0:.0f}s')

    def purity(Y):
        idx = NearestNeighbors(n_neighbors=16).fit(Y).kneighbors(Y)[1][:, 1:]
        same = labels[idx] == labels[:, None]
        return {t: r3(same[labels == i].mean()) for i, t in enumerate(TYPES)}
    for name, Y in (('pca', E[:, :2]), ('tsne30', T), ('tsne50', T50)):
        record(f'neighbour_purity_{name}', purity(Y),
               f'{name}: share of each player\'s 15 nearest 2-D neighbours with the same shared label')
    write_csv('projections.csv', ['row', 'pca1', 'pca2', 'tsne30_1', 'tsne30_2'],
              [[i, r3(E[i, 0]), r3(E[i, 1]), r3(T[i, 0]), r3(T[i, 1])] for i in range(len(Z))])


# ------------------------------------------------------- 5. smoothing check ---
def smoothing_check(data, labels):
    """Rebuild the shared axes with other smoothing, refit at k = 7 once each (D's fit_types)."""
    base, rows = None, []
    for name, (m_enc, m_lobby) in SMOOTHING.items():
        axes = la.build_axes(data, m_enc=m_enc, m_lobby=m_lobby)
        Z = la.axes_matrix(axes)
        try:
            P, profiles = pp.fit_types(Z, data, axes, 7)
        except RuntimeError as err:                     # a missing type is a finding, not a crash
            rows.append([name, m_enc, m_lobby, 0, '', '', '', '', '', '', str(err).splitlines()[0][:160]])
            continue
        lab = P.argmax(1)
        if name == 'default':
            base = lab
        rows.append([name, m_enc, m_lobby, 1, r3((lab == base).mean()) if base is not None else '',
                     r3((lab == labels).mean()), *[int((lab == i).sum()) for i in range(4)], ''])
    write_csv('smoothing_check.csv', ['setting', 'm_enc', 'm_lobby', 'all_types_found',
                                      'agreement_with_default_single_fit', 'agreement_with_shared_bagged',
                                      *[f'n_{t}' for t in TYPES], 'finding'], rows)
    record('smoothing_check', {r[0]: {'all_types_found': bool(r[3]), 'agree_default_single_fit': r[4],
                                      'agree_shared_bagged': r[5], 'counts': dict(zip(TYPES, r[6:10])),
                                      'finding': r[10]} for r in rows},
           'shared axes rebuilt with doubled (62/12) and token (2/0.3) smoothing; one k = 7 fit each')
    print('5. smoothing check done')


# ---------------------------------------------------------- 6. cross-check ---
def crosscheck_map(means):
    """C's own mapping rule, on component MEANS in z units (independent of D's rule)."""
    m = np.asarray(means)
    tox = [lf.AXES.index(a) for a in ('voluntary_exits', 'contact', 'blocking')]
    out = np.array(['normie'] * len(m), dtype=object)
    out[m[:, lf.AXES.index('technique')] > 1.0] = 'pro'
    out[m[:, lf.AXES.index('speed_excess')] > 1.0] = 'cheater'
    out[m[:, tox].mean(1) > 1.0] = 'griefer'
    return out


def crosscheck_model(ids, data):
    """C's independently built mixture: own axes, own k rule, own mapping, one full fit.

    k rule (C's own stability gate, independent of D's bag): start at the BIC choice and
    take the smallest k whose fit names all four types under each of three seeds. A single
    seed is not enough: at k = 5 the most skilled component sits right on the +1 SD pro
    cutoff, so whether k = 5 "has pros" depends on the random restarts.
    """
    X, _, fit = lf.build_axes(data)
    bic = {k: GaussianMixture(k, covariance_type='full', n_init=5, random_state=SEED).fit(X).bic(X)
           for k in range(1, 11)}
    k_bic = min(bic, key=bic.get)
    seeds = (SEED, SEED + 1, SEED + 2)
    ti = lf.AXES.index('technique')
    by_k, k = {}, k_bic
    while True:
        fits = [GaussianMixture(k, covariance_type='full', n_init=10, random_state=s).fit(X) for s in seeds]
        ok = [set(crosscheck_map(f.means_)) == set(TYPES) for f in fits]
        by_k[str(k)] = {'all_types_by_seed': ok,
                        'most_skilled_component_technique_by_seed': [r3(f.means_[:, ti].max()) for f in fits],
                        'its_weight_by_seed': [r3(f.weights_[f.means_[:, ti].argmax()]) for f in fits]}
        if all(ok):
            break
        k += 1
        if k > 10:
            raise RuntimeError(f'cross-check: no k up to 10 names all four types under every seed: {by_k}')
    g = fits[0]
    types = crosscheck_map(g.means_)
    comp = g.predict_proba(X)
    P = np.column_stack([comp[:, types == t].sum(1) for t in TYPES])
    with CROSSCHECK_POSTERIORS.open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['player_id', *[f'p_{t}' for t in TYPES], 'component'])
        for i in range(len(ids)):
            w.writerow([ids[i], *[f'{v:.6f}' for v in P[i]], int(comp[i].argmax())])
    record('crosscheck', {
        'axes': list(lf.AXES),
        'axis_formulas': lf.AXIS_FORMULAS,
        'smoothing': {'m_enc': lf.M_ENC, 'm_lobby': lf.M_LOBBY},
        'speed': 'median sprint only, robust quadratic on technique',
        'bic_best_k': int(k_bic), 'k': int(k),
        'k_rule': 'smallest k >= BIC choice whose fits under seeds 112, 113, 114 (10 restarts each) all name every type',
        'k_rule_trace': by_k,
        'mapping': 'component mean (z): griefer if mean of voluntary_exits, contact, blocking > 1; '
                   'else cheater if speed_excess > 1; else pro if technique > 1; else normie',
        'component_types': list(types), 'component_weights': [r3(w) for w in g.weights_],
        'n_left_out_of_speed_fit': fit['n_left_out_of_fit'],
    }, "C's cross-check mixture (league_features.py): built independently of the shared model")
    print(f'6. cross-check: BIC k = {k_bic}, used k = {k}')


def crosscheck_summary(data, axes):
    """Agreement between the two models, computed with D's decisions.py (spec 5.3)."""
    ids_s, Ps = dec.load_posteriors(SHARED_POSTERIORS)
    ids_c, Pc = dec.load_posteriors(CROSSCHECK_POSTERIORS)
    assert (ids_s == ids_c).all(), 'cross-check rows must be in League order'
    ls, lc = Ps.argmax(1), Pc.argmax(1)
    a_s, a_c = dec.choose_actions(Ps), dec.choose_actions(Pc)
    Es, Ec = dec.expected_costs(Ps), dec.expected_costs(Pc)
    i = np.arange(len(Ps))
    win = data['wins'] / data['races_finished']
    inv = data['repeat_invites'] / data['peer_encounters']
    practice = data['practice_minutes'] / (60 * data['hours_played'])
    tech = axes['technique']
    groups = {'pro in both': (ls == 1) & (lc == 1), 'crosscheck pro, shared normie': (ls == 0) & (lc == 1),
              'shared pro, crosscheck normie': (ls == 1) & (lc == 0), 'normie in both': (ls == 0) & (lc == 0)}
    summary = {
        'label_agreement': float((ls == lc).mean()),
        'action_agreement': float((a_s == a_c).mean()),
        'label_crosstab': {TYPES[s]: {TYPES[c]: int(((ls == s) & (lc == c)).sum()) for c in range(4)} for s in range(4)},
        'regret_shared_if_crosscheck_true': float(Ec[i, a_s].mean() - Ec[i, a_c].mean()),
        'regret_crosscheck_if_shared_true': float(Es[i, a_c].mean() - Es[i, a_s].mean()),
        'groups': {name: {'players': int(m.sum()),
                          'win_rate': float(win[m].mean()),
                          'repeat_invites_per_encounter': float(inv[m].mean()),
                          'practice_share': float(np.median(practice[m])),
                          'technique': float(np.median(tech[m])),
                          'shared_actions': {a: int(((a_s == j) & m).sum()) for j, a in enumerate(dec.ACTIONS)}}
                   for name, m in groups.items()},
        'note': 'Shared = D\'s bagged k = 7 model; crosscheck = C\'s independent mixture. Labels = argmax; '
                'actions = decisions.choose_actions. Regret = extra expected cost per player if the other model is true.',
    }
    CROSSCHECK_SUMMARY.write_text(json.dumps(summary, indent=2) + '\n')
    record('crosscheck_agreement', {'labels': r3(summary['label_agreement']), 'actions': r3(summary['action_agreement']),
                                    'crosscheck_pro_shared_normie': summary['groups']['crosscheck pro, shared normie']['players'],
                                    'regret_shared_if_crosscheck_true': r3(summary['regret_shared_if_crosscheck_true']),
                                    'regret_crosscheck_if_shared_true': r3(summary['regret_crosscheck_if_shared_true'])},
           'headline of q5_crosscheck_summary.json')
    print(f"7. cross-check agreement: labels {summary['label_agreement']:.3f}, actions {summary['action_agreement']:.3f}")


def main():
    RESULTS.mkdir(exist_ok=True)
    t0 = time.time()
    ids, data, axes, Z, P = load_shared()
    labels = P.argmax(1)
    record('shared_label_counts', {t: int((labels == i).sum()) for i, t in enumerate(TYPES)},
           'most-likely labels from the shared posteriors (same as page 2)')
    failed_raw_pca(data, labels)
    kmeans_vs_shared(Z, labels)
    dbscan_outliers(ids, Z, labels, P)
    projections(Z, labels)
    smoothing_check(data, labels)
    crosscheck_model(ids, data)
    crosscheck_summary(data, axes)
    (RESULTS / 'q5_structure.json').write_text(json.dumps(NUMBERS, indent=2) + '\n')
    print(f'done in {time.time() - t0:.0f}s; {len(NUMBERS)} entries in output/q5_structure.json')


if __name__ == '__main__':
    main()
