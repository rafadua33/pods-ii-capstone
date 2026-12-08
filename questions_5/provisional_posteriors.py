"""Question 5: provisional type probabilities, so the decision work can run on real data.

This is workstream D's stand-in for the structure work's posteriors. It fits a Gaussian
mixture on the interpretable axes from `league_axes.py`, chooses the number of components
by BIC, and maps each component to one of the four types with explicit rules stated in
original league measures. A type's probability is the sum of the probabilities of its
components. When the structure work delivers its own posteriors in the same format, the
decision code reads that file instead; until then, and afterwards as an independent check,
this file stands in.

Why a Gaussian mixture: it gives each player a probability for every component, which is
exactly what an expected-cost decision needs, and its clusters may be elongated and of
different sizes (normies are broad, cheaters are a small tight group). k-means would give
hard assignments only and prefers equal-sized round clusters.

Run: python questions_5/provisional_posteriors.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.mixture import GaussianMixture

import league_axes as la

SEED = 112
K_RANGE = range(4, 12)
N_INIT = 10  # EM restarts per fit; a mixture can settle in a poor local optimum
OUTPUT = Path(__file__).resolve().parent / "output"
POSTERIOR_FILE = OUTPUT / "q5_posteriors_provisional.csv"

TYPES = ("normie", "pro", "cheater", "griefer")

# Mapping rules, applied to each component's median player. Thresholds are deliberately
# far from where components actually sit, so small changes do not flip a component.
CHEATER_MIN_SPEED_RESIDUAL = 2.0  # faster than technique explains by > 2 residual SDs
GRIEFER_MIN_EXIT_RATIO = 3.0  # riders walk out voluntarily >= 3x as often as on a typical player
GRIEFER_MIN_HARM_RATIO = 3.0  # and contact or blocking >= 3x the typical rate
PRO_MIN_TECHNIQUE_QUANTILE = 0.90  # technique in the top 10% of all players
PRO_MIN_PRACTICE_RATIO = 2.0  # and at least twice the typical share of play time spent practising


def fit_mixture(Z: np.ndarray, k: int, seed: int = SEED) -> GaussianMixture:
    return GaussianMixture(
        n_components=k, covariance_type="full", n_init=N_INIT, random_state=seed
    ).fit(Z)


def select_k(Z: np.ndarray) -> tuple[int, dict[int, float]]:
    """Number of components with the lowest BIC (fit penalised by parameter count)."""
    bic = {k: float(fit_mixture(Z, k).bic(Z)) for k in K_RANGE}
    return min(bic, key=bic.get), bic


def component_profiles(labels: np.ndarray, data: dict[str, np.ndarray], axes: dict[str, np.ndarray]) -> list[dict]:
    """Median player of each component, in original league measures where possible."""
    enc = data["peer_encounters"]
    raw_rates = {
        "contact_per_encounter": data["contact_events"] / enc,
        "blocked_per_lobby": data["blocked_deliveries"] / data["shared_lobbies"],
        "voluntary_exit_per_encounter": (data["peer_early_exits"] - data["peer_disconnects"]) / enc,
        "reports_per_encounter": data["reports_received"] / enc,
        "commendations_per_encounter": data["commendations"] / enc,
        "win_rate": data["wins"] / data["races_finished"],
    }
    shown = {
        "technique": axes["technique"],
        "speed_residual": axes["speed_residual"],
        "slalom_score": data["slalom_score"],
        "clean_laps": data["clean_laps"],
        "braking_error_cm": data["braking_error_cm"],
        "median_sprint_s": data["median_sprint_s"],
        "sprint_iqr_s": data["sprint_iqr_s"],
        "practice_minutes": data["practice_minutes"],
        "practice_share": data["practice_minutes"] / (60 * data["hours_played"]),
        "hours_played": data["hours_played"],
        **raw_rates,
    }
    profiles = []
    for c in np.unique(labels):
        member = labels == c
        row = {"component": int(c), "players": int(member.sum())}
        row.update({name: float(np.median(v[member])) for name, v in shown.items()})
        profiles.append(row)
    overall = {name: float(np.median(v)) for name, v in shown.items()}
    overall["technique_q90"] = float(np.quantile(axes["technique"], PRO_MIN_TECHNIQUE_QUANTILE))
    return profiles, overall


def map_component(p: dict, overall: dict) -> tuple[str, str]:
    """Assign one component to a type and say why, checking misconduct first.

    Order matters: griefing and cheating are defined by behaviour that ordinary or
    skilled play does not produce, so they are checked before skill.
    """
    exit_ratio = p["voluntary_exit_per_encounter"] / overall["voluntary_exit_per_encounter"]
    harm_ratio = max(
        p["contact_per_encounter"] / overall["contact_per_encounter"],
        p["blocked_per_lobby"] / overall["blocked_per_lobby"],
    )
    if exit_ratio >= GRIEFER_MIN_EXIT_RATIO and harm_ratio >= GRIEFER_MIN_HARM_RATIO:
        return "griefer", f"voluntary exits x{exit_ratio:.1f}, contact/blocking x{harm_ratio:.1f} the typical rate"
    if p["speed_residual"] >= CHEATER_MIN_SPEED_RESIDUAL:
        return "cheater", f"{p['speed_residual']:.1f} SD faster than technique predicts"
    practice_ratio = p["practice_share"] / overall["practice_share"]
    if p["technique"] >= overall["technique_q90"] and practice_ratio >= PRO_MIN_PRACTICE_RATIO:
        return "pro", f"technique in top 10%, practice share x{practice_ratio:.1f} the typical player"
    return "normie", "no misconduct or elite-skill signature"


def type_posteriors(component_post: np.ndarray, component_types: list[str]) -> np.ndarray:
    """P(type) = sum of P(component) over the components mapped to that type."""
    P = np.zeros((component_post.shape[0], len(TYPES)))
    for c, t in enumerate(component_types):
        P[:, TYPES.index(t)] += component_post[:, c]
    return P


def fit_types(
    Z: np.ndarray, data: dict, axes: dict, k: int, seed: int = SEED, fit_rows: np.ndarray | None = None
) -> tuple[np.ndarray, list[dict]]:
    """Fit a k-component mixture and return (type posteriors, component profiles with types).

    `fit_rows` (e.g. a bootstrap resample) selects the players the mixture is fitted on;
    posteriors and profiles are always computed for all players, so refits can be
    compared player by player.
    """
    gm = fit_mixture(Z if fit_rows is None else Z[fit_rows], k, seed)
    post = gm.predict_proba(Z)
    profiles, overall = component_profiles(post.argmax(axis=1), data, axes)
    # A component can end up with no hard-assigned players; it then carries ~no probability.
    types = ["normie"] * k
    for p in profiles:
        types[p["component"]], p["reason"] = map_component(p, overall)
        p["type"] = types[p["component"]]
    missing = set(TYPES) - set(types)
    if missing:
        raise RuntimeError(
            f"k={k}: no component matched {sorted(missing)}. Inspect the profiles before "
            "changing a mapping threshold; a missing type is a finding, not a bug to hide."
        )
    return type_posteriors(post, types), profiles


def write_posteriors(path: Path, ids: np.ndarray, P: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["player_id"] + [f"p_{t}" for t in TYPES])
        for pid, row in zip(ids, P):
            w.writerow([pid] + [f"{x:.6f}" for x in row])


def main() -> None:
    ids, data = la.load_league()
    axes = la.build_axes(data)
    Z = la.axes_matrix(axes)

    k, bic = select_k(Z)
    P, profiles = fit_types(Z, data, axes, k)
    P = P / P.sum(axis=1, keepdims=True)  # remove float drift before the row-sum check
    write_posteriors(POSTERIOR_FILE, ids, P)

    summary = {
        "axes": list(la.AXES),
        "bic_by_k": bic,
        "chosen_k": k,
        "components": profiles,
        "expected_type_counts": {t: float(P[:, i].sum()) for i, t in enumerate(TYPES)},
    }
    (OUTPUT / "q5_structure_provisional.json").write_text(json.dumps(summary, indent=2))

    print("BIC by k: " + ", ".join(f"{kk}: {v:,.0f}" for kk, v in bic.items()) + f"  -> k = {k}")
    for p in sorted(profiles, key=lambda p: TYPES.index(p["type"])):
        print(f"  component {p['component']} ({p['players']:>5} players) -> {p['type']:<8} {p['reason']}")
    print("Expected players per type: " + ", ".join(f"{t} {P[:, i].sum():,.0f}" for i, t in enumerate(TYPES)))
    print(f"Wrote {POSTERIOR_FILE.relative_to(la.ROOT)}")


if __name__ == "__main__":
    main()
