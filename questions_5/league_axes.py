"""Question 5: turn the 40 league measures into a few interpretable axes.

Why not cluster the 40 raw measures directly? Most of them count how much someone played
(hours, km, races, encounters), so the biggest direction in the raw data is volume, not
behaviour. Cheaters and griefers are a few percent of players and would be absorbed into
normies. Each axis below answers one question about *how* a player plays, independent of
how much:

* technique  - can they ride? (slalom, navigation, braking, clean laps)
* speed_residual - are they faster than their technique explains? (cheating signature)
* contact, blocked, voluntary_exit - do they spoil the game for others? (griefing signature;
  voluntary exits are early exits minus disconnects, so lag is not counted)
* commendation - do other riders like playing with them?
* inconsistency - how variable are their sprint times? (log interquartile range; higher
  means LESS consistent, hence the name)

Rates use smoothed denominators (see `smoothed_rate`) so a player seen in very few
encounters is not judged as harshly as one seen in hundreds.

The four rate axes (contact, blocked, voluntary_exit, commendation) are logged. Why log:
we compared log, square root and no transform by fitting the mixture on each and scoring
it on the ORIGINAL rate scale (BIC plus the log-Jacobian of the transform, the Box-Cox
argument), so every variant is judged on the same data. Log fits best by a wide margin;
square root, which an earlier version used, fits worse and needs more components to
cover the long tails. That earlier fit happened to carve out a pro component at the BIC
choice, which is not a reason to prefer a worse fit: under the better-fitting log, pros
appear only once enough components are allowed (see `provisional_posteriors.choose_k`),
because they are the top of a skill continuum, not a separate group. Evidence:
`questions_5/transform_check.py` writes `output/q5_transform_check.json`. Smoothing keeps
every rate above zero, so the log is always defined.

`practice_share` (log share of playing time spent on training courses) is computed but is
NOT a mixture axis. Management describes pros as "exceptionally skilled, entirely
legitimate"; practice is not part of that. When practice was an axis, the mixture split
equally skilled riders by how much they trained, and the riders it pushed out of the pro
group were as pro-like as the rest on measures the model never saw (win rate, repeat
invitations). Among top-decile riders, practice share is unrelated to those measures.
Kept out of the model, practice becomes an independent check instead: if the riders the
model calls pros practise far more than everyone else and the fast "cheaters" practise
no more than normies, that supports "earned skill" versus "unexplained speed".
`PRACTICE_SPEC_AXES` keeps the old specification for the sensitivity analysis.

Deliberately left out: `reports_received` (pros attract as many allegations as cheaters,
so reports cannot separate them), `latency_ms` and `peer_disconnects` (network problems,
not misconduct), and the flavour measures such as `bakery_visits` (no signal; checked in
`questions_5/decisions_analysis.py`).
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LEAGUE_CSV = ROOT / "data" / "PTB_VI_League.csv"
N_MEASURES = 40

AXES = (
    "technique",
    "speed_residual",
    "contact",
    "blocked",
    "voluntary_exit",
    "commendation",
    "inconsistency",
)
# The earlier specification, with practice share as an eighth axis: sensitivity analysis only.
PRACTICE_SPEC_AXES = AXES + ("practice_share",)


def load_league(path: Path = LEAGUE_CSV) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Return (player_ids, {measure: float array}) and check the file is what we expect."""
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run from the repository with data/ checked out.")
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fields = [c for c in (reader.fieldnames or []) if c != "player_id"]
    if len(fields) != N_MEASURES:
        raise ValueError(f"Expected {N_MEASURES} league measures, found {len(fields)}.")
    ids = np.array([r["player_id"] for r in rows])
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Duplicate player_id in the league file.")
    data = {c: np.array([float(r[c]) for r in rows]) for c in fields}
    for c, v in data.items():
        if not np.all(np.isfinite(v)):
            raise ValueError(f"League measure {c} has missing or non-finite values.")
    return ids, data


def zscore(v: np.ndarray) -> np.ndarray:
    return (v - v.mean()) / v.std()


def smoothed_rate(count: np.ndarray, exposure: np.ndarray, pseudo_exposure: float) -> np.ndarray:
    """Rate with `pseudo_exposure` extra observations at the population rate.

    A player with 2 contacts in 3 encounters has a raw rate of 0.67, more than four times
    the typical rate, on almost no evidence. Adding the same small amount of "average"
    exposure to everyone pulls thin records toward the middle and barely moves players
    with hundreds of encounters.
    """
    population_rate = count.sum() / exposure.sum()
    return (count + pseudo_exposure * population_rate) / (exposure + pseudo_exposure)


def robust_curve(x: np.ndarray, y: np.ndarray, degree: int = 2, cutoff: float = 2.5, rounds: int = 10) -> tuple[np.ndarray, float]:
    """Fit y = polynomial(x) on the bulk of players, ignoring outliers.

    Returns (polynomial coefficients for np.polyval, residual SD of the kept players).

    Why a curve: speed rises faster than linearly at the top of the technique scale, so
    a straight line would call the best legitimate riders "faster than expected" and push
    gifted pros toward the cheater pattern. A quadratic follows the bend.

    Why robust: ordinary least squares would let the cheaters (fast for their technique)
    pull the curve up and hide themselves. We refit after dropping points more than
    `cutoff` residual SDs away until the kept set stops changing.
    """
    keep = np.ones(len(x), dtype=bool)
    for _ in range(rounds):
        coef = np.polyfit(x[keep], y[keep], degree)
        resid = y - np.polyval(coef, x)
        sd = resid[keep].std()
        new_keep = np.abs(resid) < cutoff * sd
        if np.array_equal(new_keep, keep):
            break
        keep = new_keep
    return coef, float(sd)


def smoothed_rates(
    data: dict[str, np.ndarray], m_enc: float | None = None, m_lobby: float | None = None
) -> dict[str, np.ndarray]:
    """The four smoothed rates behind the rate axes, before any transform.

    `m_enc` and `m_lobby` are the pseudo-exposures used to smooth the per-encounter and
    per-lobby rates. Leave them as None for the reported model (5th percentile of each
    exposure, currently 31 encounters and 6 lobbies). They exist so the structure page can
    rerun its smoothing-strength check on the shared axes (e.g. token or doubled smoothing)
    without copying this function. Exposed separately so the transform check scores
    alternatives on exactly these rates.
    """
    for name, value in (("m_enc", m_enc), ("m_lobby", m_lobby)):
        if value is not None and not (np.isfinite(value) and value > 0):
            # Zero smoothing would put log of raw 0/n rates back in; negative is meaningless.
            raise ValueError(f"{name} must be a positive number or None, got {value!r}.")
    encounters = data["peer_encounters"]
    lobbies = data["shared_lobbies"]
    # Pseudo-exposure ~ the 5th percentile of exposure: enough to tame tiny records.
    enc_k = float(np.percentile(encounters, 5)) if m_enc is None else float(m_enc)
    lob_k = float(np.percentile(lobbies, 5)) if m_lobby is None else float(m_lobby)
    # Disconnects are a subset of early exits; removing them leaves exits riders chose.
    voluntary = data["peer_early_exits"] - data["peer_disconnects"]
    return {
        "contact": smoothed_rate(data["contact_events"], encounters, enc_k),
        "blocked": smoothed_rate(data["blocked_deliveries"], lobbies, lob_k),
        "voluntary_exit": smoothed_rate(voluntary, encounters, enc_k),
        "commendation": smoothed_rate(data["commendations"], encounters, enc_k),
    }


def build_axes(
    data: dict[str, np.ndarray], m_enc: float | None = None, m_lobby: float | None = None
) -> dict[str, np.ndarray]:
    """Compute the interpretable axes (unscaled) from the raw league measures.

    `m_enc` and `m_lobby` set the rate smoothing; see `smoothed_rates`.
    """
    rates = smoothed_rates(data, m_enc, m_lobby)
    technique = np.mean(
        [
            zscore(data["slalom_score"]),
            zscore(data["navigation_score"]),
            zscore(-np.log(data["braking_error_cm"])),
            zscore(data["clean_laps"]),
        ],
        axis=0,
    )
    # Faster means fewer seconds, hence the minus signs.
    speed = np.mean([zscore(-data["median_sprint_s"]), zscore(-data["best_sprint_s"])], axis=0)
    coef, sd = robust_curve(technique, speed)
    speed_residual = (speed - np.polyval(coef, technique)) / sd

    return {
        "technique": technique,
        "speed_residual": speed_residual,
        # Log: the best fit on the original rate scale (module docstring, transform_check.py).
        **{name: np.log(rate) for name, rate in rates.items()},
        # Not a mixture axis (see module docstring); used for the sensitivity spec and as a check.
        # A share, not minutes: minutes grow with total play (r = 0.74 with hours); the share does not.
        "practice_share": np.log(data["practice_minutes"] / (60 * data["hours_played"])),
        "inconsistency": np.log(data["sprint_iqr_s"]),
    }


def axes_matrix(axes: dict[str, np.ndarray], names: tuple[str, ...] = AXES) -> np.ndarray:
    """Stack the named axes (default: the mixture axes) and z-score each so no unit dominates."""
    missing = set(names) - set(axes)
    if missing:
        raise KeyError(f"Unknown axes {sorted(missing)}; build_axes provides {sorted(axes)}.")
    return np.column_stack([zscore(axes[name]) for name in names])
