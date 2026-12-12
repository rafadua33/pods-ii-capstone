"""Q5 (workstream C): load the reunion-league file and build interpretable axes.

Spec p.5: use only the 40 measures in PTB_VI_League.csv; player_id only to
match results. Nothing here touches the Players, Weekly or Outcomes files.

Why axes instead of the 40 raw columns: most raw columns are counts that grow
with how much someone played (hours, races, encounters). Clustering them finds
"how much", not "what kind" (see structure_workflow.raw_pca). Each axis below
is a *rate* or a *skill score*, so it describes behaviour per unit of play.
Every axis is written as a formula in original column names (AXIS_FORMULAS).
"""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LEAGUE_CSV = ROOT / 'data' / 'PTB_VI_League.csv'

# Shrinkage for per-encounter rates (an empirical-Bayes "pseudo-count").
# A player with 1 report in 3 encounters is not 33% toxic: we add M_ENC
# encounters at the population-average rate to everyone's record. Players
# with hundreds of encounters barely move; players with a handful are pulled
# toward the average. Blocked deliveries are counted per lobby, and a lobby
# holds about 6 encounters, so M_LOBBY = 3 lobbies is roughly the same weight.
M_ENC = 20
M_LOBBY = 3

AXES = (
    'technique', 'speed_excess', 'inconsistency',
    'voluntary_exits', 'contact', 'blocking', 'commendations',
)

# Columns that must NEVER build a clustering axis. They are kept out so they
# can serve as outside checks on the types (workstream D notes, P2/P3/P5):
#   practice_minutes  - "earned skill" check; using it would assume Racing's answer
#   reports_received  - allegations: pros attract almost as many as cheaters
#   repeat_invites, wins - held-out evidence that pros are real
#   latency_ms        - network quality, a confound, not behaviour
#   bakery_visits     - the planted red herring
FORBIDDEN_AXIS_COLUMNS = ('practice_minutes', 'reports_received', 'repeat_invites',
                          'wins', 'latency_ms', 'bakery_visits')

# Which raw columns each axis is built from (checked by a unit test).
AXIS_COLUMNS = {
    'technique': ('slalom_score', 'navigation_score', 'braking_error_cm', 'clean_laps'),
    'speed_excess': ('median_sprint_s', 'slalom_score', 'navigation_score', 'braking_error_cm', 'clean_laps'),
    'inconsistency': ('sprint_iqr_s',),
    'voluntary_exits': ('peer_early_exits', 'peer_disconnects', 'peer_encounters'),
    'contact': ('contact_events', 'peer_encounters'),
    'blocking': ('blocked_deliveries', 'shared_lobbies'),
    'commendations': ('commendations', 'peer_encounters'),
}

AXIS_FORMULAS = {
    'technique': 'mean of z(slalom_score), z(navigation_score), z(-log braking_error_cm), z(clean_laps)',
    'speed_excess': 'z(-median_sprint_s) minus the speed predicted from technique by a robust quadratic '
                    '(a + b*technique + c*technique^2, refitted without points more than 2.5 SD away)',
    'inconsistency': 'log(sprint_iqr_s)',
    'voluntary_exits': f'log((peer_early_exits - peer_disconnects + {M_ENC}*p0) / (peer_encounters + {M_ENC}))',
    'contact': f'log((contact_events + {M_ENC}*p0) / (peer_encounters + {M_ENC}))',
    'blocking': f'log((blocked_deliveries + {M_LOBBY}*p0) / (shared_lobbies + {M_LOBBY}))',
    'commendations': f'log((commendations + {M_ENC}*p0) / (peer_encounters + {M_ENC}))',
}

AXIS_PLAIN = {
    'technique': 'How cleanly someone rides: slalom, navigation, stopping on the line, collision-free laps.',
    'speed_excess': 'How much faster their sprint is than riders with the same technique usually are.',
    'inconsistency': 'Spread of their own sprint times (a big spread = erratic).',
    'voluntary_exits': 'How often other riders leave the lobby early, NOT counting lost connections.',
    'contact': 'Collisions with other riders per encounter.',
    'blocking': "Other riders' deliveries interrupted, per lobby joined.",
    'commendations': 'Commendations received per encounter.',
}

ROBUST_CUT = 2.5   # SDs: points further out are left out of the speed curve fit


def zscore(x):
    return (x - x.mean()) / x.std()


def shrunk_rate(num, den, m):
    """(count + m*p0) / (denominator + m), p0 = pooled population rate."""
    p0 = num.sum() / den.sum()
    return (num + m * p0) / (den + m)


def load_league(path=LEAGUE_CSV):
    """Return player ids and a dict of the 40 League measures as float arrays."""
    with Path(path).open(newline='') as f:
        rows = list(csv.DictReader(f))
    measures = [c for c in rows[0] if c != 'player_id']
    if len(measures) != 40:
        raise ValueError(f'Expected 40 League measures, found {len(measures)}.')
    ids = np.array([r['player_id'] for r in rows])
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate player_id in League file.')
    raw = {c: np.array([float(r[c]) for r in rows]) for c in measures}
    if any(np.isnan(v).any() for v in raw.values()):
        raise ValueError('League file has missing values; the axes assume none.')
    return ids, raw


def check_logic(raw):
    """Logical constraints from the field guide (p.11-12). All must hold."""
    r = raw
    checks = {
        'wins<=podiums<=races_finished': np.all((r['wins'] <= r['podiums']) & (r['podiums'] <= r['races_finished'])),
        'disconnects<=early_exits<=encounters': np.all((r['peer_disconnects'] <= r['peer_early_exits']) & (r['peer_early_exits'] <= r['peer_encounters'])),
        'reports,commendations,invites<=encounters': np.all((r['reports_received'] <= r['peer_encounters']) & (r['commendations'] <= r['peer_encounters']) & (r['repeat_invites'] <= r['peer_encounters'])),
        'best_sprint<=median_sprint': np.all(r['best_sprint_s'] <= r['median_sprint_s']),
        'moving_hours<=hours_played': np.all(r['moving_hours'] <= r['hours_played']),
        'peer_encounters>0 and shared_lobbies>0': np.all((r['peer_encounters'] > 0) & (r['shared_lobbies'] > 0)),
    }
    return {k: bool(v) for k, v in checks.items()}


def robust_quadratic(x, y, cut=ROBUST_CUT, max_iter=20):
    """Quadratic fit of y on x that ignores outliers.

    Fit, drop points whose residual is more than `cut` SD from the curve,
    refit, and repeat until the kept set stops changing. Without this, the
    fast-for-skill tail (suspected cheaters) pulls the curve toward itself.
    """
    keep = np.ones(len(x), dtype=bool)
    for _ in range(max_iter):
        coef = np.polyfit(x[keep], y[keep], 2)
        resid = y - np.polyval(coef, x)
        new_keep = np.abs(resid) <= cut * resid[keep].std()
        if (new_keep == keep).all():
            break
        keep = new_keep
    return coef, keep


def build_axes(raw, m_enc=M_ENC, m_lobby=M_LOBBY):
    """Return (axes matrix z-scored, unscaled axes dict, speed-fit details)."""
    r = raw
    enc, lobbies = r['peer_encounters'], r['shared_lobbies']
    tech = (zscore(r['slalom_score']) + zscore(r['navigation_score'])
            + zscore(-np.log(r['braking_error_cm'])) + zscore(r['clean_laps'])) / 4
    speed = zscore(-r['median_sprint_s'])  # median, not best: one lucky run should not decide
    coef, kept = robust_quadratic(tech, speed)
    voluntary = r['peer_early_exits'] - r['peer_disconnects']  # removes lag-caused exits
    a = {
        'technique': tech,
        'speed_excess': speed - np.polyval(coef, tech),
        'inconsistency': np.log(r['sprint_iqr_s']),
        'voluntary_exits': np.log(shrunk_rate(voluntary, enc, m_enc)),
        'contact': np.log(shrunk_rate(r['contact_events'], enc, m_enc)),
        'blocking': np.log(shrunk_rate(r['blocked_deliveries'], lobbies, m_lobby)),
        'commendations': np.log(shrunk_rate(r['commendations'], enc, m_enc)),
    }
    for k, v in a.items():
        if not np.isfinite(v).all():
            raise ValueError(f'Axis {k} has non-finite values; check the formula.')
    Z = np.column_stack([zscore(a[k]) for k in AXES])
    fit = {'quad_c': float(coef[0]), 'quad_b': float(coef[1]), 'quad_a': float(coef[2]),
           'n_left_out_of_fit': int((~kept).sum())}
    return Z, a, fit


def straight_line_residual(raw):
    """The OLD speed_excess (straight line), kept only to show why we changed it."""
    tech = (zscore(raw['slalom_score']) + zscore(raw['navigation_score'])
            + zscore(-np.log(raw['braking_error_cm'])) + zscore(raw['clean_laps'])) / 4
    speed = zscore(-raw['median_sprint_s'])
    return tech, speed - np.polyval(np.polyfit(tech, speed, 1), tech)


def descriptors(raw):
    """Quantities we describe players with but do NOT cluster on."""
    r = raw
    return {
        'hours_played': r['hours_played'],  # volume: "how much", not "what kind"
        'latency_ms': r['latency_ms'],      # network quality: a control, not misconduct
        'disconnect_share': r['peer_disconnects'] / np.maximum(r['peer_early_exits'], 1),
        'bakery_per_hour': r['bakery_visits'] / r['hours_played'],  # tested red herring
        'win_rate': r['wins'] / r['races_finished'],  # includes riders outside the sample
        'report_rate': r['reports_received'] / r['peer_encounters'],  # trap + check, not an axis
        'practice_share': r['practice_minutes'] / (60 * r['hours_played']),  # check, not an axis
        'invites_per_encounter': r['repeat_invites'] / r['peer_encounters'],  # held-out check
        'median_sprint_s': r['median_sprint_s'],
    }
