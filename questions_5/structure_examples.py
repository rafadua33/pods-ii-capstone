"""Q5 page 1 (workstream C): example players for the VIDEO, chosen by fixed rules.

Not a report table: page 2 owns the report's examples (P8). These use the shared
posteriors and page 1's outlier file, so every probability matches page 2.

Run after structure_workflow.py:  python questions_5/structure_examples.py
Writes questions_5/results/structure_examples.csv: one row per example with
the type probabilities and the raw League measures that explain them.
Used for the report's clear/ambiguous cases and the "walk me through this
player" moment in the video. Each rule takes the most typical player that
fits it (closest to the median on hours played), so examples are not freaks.
"""
import csv
from pathlib import Path

import numpy as np

import decisions as dec
import league_axes as la
import provisional_posteriors as pp

HERE = Path(__file__).resolve().parent
RES = HERE / 'output'
TYPES = ('normie', 'pro', 'cheater', 'griefer')
SHOW = ['hours_played', 'median_sprint_s', 'best_sprint_s', 'sprint_iqr_s', 'slalom_score', 'navigation_score',
        'braking_error_cm', 'clean_laps', 'practice_minutes', 'races_finished', 'wins', 'peer_encounters',
        'peer_early_exits', 'peer_disconnects', 'contact_events', 'shared_lobbies', 'blocked_deliveries',
        'reports_received', 'commendations', 'repeat_invites', 'latency_ms', 'bakery_visits']


def main():
    ids, raw = la.load_league()
    A = la.build_axes(raw)
    ids_p, P = dec.load_posteriors(pp.POSTERIOR_FILE)
    with (RES / 'q5_outliers.csv').open() as f:
        out = list(csv.DictReader(f))
    if not (np.array_equal(ids_p, ids) and [r['player_id'] for r in out] == list(ids)):
        raise ValueError('posterior and outlier files must be in League row order')
    outlier = np.array([int(r['is_outlier']) for r in out])
    hours = raw['hours_played']
    allx = raw['peer_early_exits'] / raw['peer_encounters']
    lat = raw['latency_ms']
    rules = {
        'clear normie': P[:, 0] > .99,
        'clear pro': P[:, 1] > .99,
        'clear cheater': P[:, 2] > .99,
        'clear griefer (rammer)': (P[:, 3] > .99) & (A['contact'] > np.quantile(A['contact'], .99)),
        'clear griefer (blocker)': (P[:, 3] > .99) & (A['blocked'] > np.quantile(A['blocked'], .99))
                                   & (A['contact'] < np.quantile(A['contact'], .9)),
        'ambiguous pro vs cheater': (P[:, 1] > .35) & (P[:, 2] > .35),
        'ambiguous normie vs cheater': (P[:, 0] > .35) & (P[:, 2] > .35),
        'laggy normie (looks like a griefer on raw exits)': (P[:, 0] > .9) & (lat > np.quantile(lat, .95))
                                                           & (allx > np.quantile(allx, .95)),
        'outlier that is not a griefer (DBSCAN noise)': (outlier == 1) & (P[:, 3] < .5),
    }
    rows = []
    for name, mask in rules.items():
        idx = np.flatnonzero(mask)
        if len(idx) == 0:
            print('no player for rule:', name)
            continue
        i = idx[np.argmin(np.abs(hours[idx] - np.median(hours)))]
        rows.append([name, int(mask.sum()), ids[i], *[f'{P[i, j]:.3f}' for j in range(4)], int(outlier[i]),
                     *[f'{A[a][i]:.2f}' for a in ('technique', 'speed_residual')],
                     *[f'{raw[c][i]:g}' for c in SHOW]])
    with (RES / 'structure_examples.csv').open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['example', 'n_matching_rule', 'player_id', *[f'p_{t}' for t in TYPES], 'is_outlier',
                    'technique_axis', 'speed_residual_axis', *SHOW])
        w.writerows(rows)
    print(f'wrote {len(rows)} examples')


if __name__ == '__main__':
    main()
