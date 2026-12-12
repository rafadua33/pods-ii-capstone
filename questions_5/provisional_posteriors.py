"""Question 5: provisional type probabilities, so the decision work can run on real data.

This is the shared model for both Q5 pages. It fits Gaussian mixtures on the
interpretable axes from `league_axes.py`, chooses the number of components with the rule in
`choose_k`, and maps each component to one of the four types with explicit rules stated in
original league measures. A type's probability is the sum of the probabilities of its
components.

Why not simply the BIC choice: on the log-rate axes BIC prefers very few components, and
none of them is a pro group; the most skilled one is a broad "better half" of the league.
Pros are the top of a skill continuum, not a separate cluster, so a mixture only shows them
once it has enough components. We therefore start at the BIC choice and take the smallest
number of components whose fit, and at least three quarters of whose bootstrap refits, name
all four types. The rule does not look at how many pros result.

This file is the shared source of posteriors for both Q5 pages, as agreed with the
structure team. Page 1's own mixture, fitted separately on the same axes, serves as a cross-check of the fit.

Why a Gaussian mixture: it gives each player a probability for every component, which is
exactly what an expected-cost decision needs, and its clusters may be elongated and of
different sizes (normies are broad, cheaters are a small tight group). k-means would give
hard assignments only and prefers equal-sized round clusters.

Why the reported probabilities are an average of bootstrap refits ("bagging"): a single
mixture fit is overconfident near boundaries. The same borderline player can be 0.79
griefer in one fit and 0.14 in a fit that differs only in one axis, and an expected-cost
decision acts on those numbers directly. Refitting on resampled players and averaging the
type probabilities keeps the clear cases clear and lets boundary cases show their doubt.
A refit whose components miss a type cannot give four probabilities; it is left out and
reported, and too many such refits stop the run.

Run: python questions_5/provisional_posteriors.py
"""

from __future__ import annotations

import csv
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.mixture import GaussianMixture

import league_axes as la

SEED = 112
K_RANGE = range(1, 12)  # BIC scan; the stability rule then starts at max(BIC choice, 4)
N_INIT = 10  # EM restarts per fit; a mixture can settle in a poor local optimum
N_BAG = 20  # bootstrap refits averaged into the reported probabilities
BAG_SEED = SEED + 200
MAX_BAG_FAILURES = N_BAG // 4  # more lost types than this and the structure is not stable enough
OUTPUT = Path(__file__).resolve().parent / "output"
POSTERIOR_FILE = OUTPUT / "q5_posteriors_provisional.csv"
STRUCTURE_FILE = OUTPUT / "q5_structure_provisional.json"
JSON_DIGITS = 6  # decimals kept in JSON outputs; see rounded()

TYPES = ("normie", "pro", "cheater", "griefer")

# Mapping rules, applied to each component's median player, misconduct first.
CHEATER_MIN_SPEED_RESIDUAL = 2.0  # faster than technique explains by > 2 residual SDs
GRIEFER_MIN_EXIT_RATIO = 3.0  # riders walk out voluntarily >= 3x as often as on a typical player
GRIEFER_MIN_HARM_RATIO = 3.0  # and contact or blocking >= 3x the typical rate
# Pro = exceptional skill with no misconduct signature, management's own description.
# Practice is deliberately not required (see league_axes docstring).
PRO_MIN_TECHNIQUE_QUANTILE = 0.90  # component's median technique in the top 10% of all players


def fit_mixture(Z: np.ndarray, k: int, seed: int = SEED) -> GaussianMixture:
    return GaussianMixture(
        n_components=k, covariance_type="full", n_init=N_INIT, random_state=seed
    ).fit(Z)


def select_k(Z: np.ndarray) -> tuple[int, dict[int, float]]:
    """Number of components with the lowest BIC (fit penalised by parameter count)."""
    bic = {k: float(fit_mixture(Z, k).bic(Z)) for k in K_RANGE}
    return min(bic, key=bic.get), bic


def component_profiles(labels: np.ndarray, data: dict[str, np.ndarray], axes: dict[str, np.ndarray]) -> tuple[list[dict], dict]:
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
    skilled play does not produce, so they are checked before skill. The ratios are stored
    on the profile so the margins to each threshold can be reported.
    """
    p["exit_ratio"] = p["voluntary_exit_per_encounter"] / overall["voluntary_exit_per_encounter"]
    p["harm_ratio"] = max(
        p["contact_per_encounter"] / overall["contact_per_encounter"],
        p["blocked_per_lobby"] / overall["blocked_per_lobby"],
    )
    p["technique_q90"] = overall["technique_q90"]
    if p["exit_ratio"] >= GRIEFER_MIN_EXIT_RATIO and p["harm_ratio"] >= GRIEFER_MIN_HARM_RATIO:
        return "griefer", f"voluntary exits x{p['exit_ratio']:.1f}, contact/blocking x{p['harm_ratio']:.1f} the typical rate"
    if p["speed_residual"] >= CHEATER_MIN_SPEED_RESIDUAL:
        return "cheater", f"{p['speed_residual']:.1f} SD faster than technique predicts"
    if p["technique"] >= overall["technique_q90"]:
        return "pro", f"technique {p['technique']:.2f}, in the top 10% (cutoff {overall['technique_q90']:.2f}), no misconduct signature"
    if p["harm_ratio"] >= GRIEFER_MIN_HARM_RATIO:  # rough play that riders tolerate is not griefing
        return "normie", (f"contact/blocking x{p['harm_ratio']:.1f} the typical rate, but voluntary exits only "
                          f"x{p['exit_ratio']:.1f}: riders stay")
    return "normie", "no misconduct or elite-skill signature"


def mapping_margins(profiles: list[dict]) -> dict:
    """How far each rule's threshold sits from the components on either side of it.

    A wide empty gap means the exact threshold does not matter; a narrow one means the
    mapping hinges on it. "Inside" = components mapped to the type, "outside" = the rest
    that the rule had to reject (for pros: the normie components only, since cheater and
    griefer components are decided before skill is looked at).
    """
    def values(key: str, types: set[str]) -> list[float]:
        return [p[key] for p in profiles if p["type"] in types]

    others = set(TYPES)
    return {
        "cheater_speed_residual_inside_min": min(values("speed_residual", {"cheater"})),
        "cheater_speed_residual_outside_max": max(values("speed_residual", others - {"cheater"})),
        "griefer_exit_ratio_inside_min": min(values("exit_ratio", {"griefer"})),
        "griefer_exit_ratio_outside_max": max(values("exit_ratio", others - {"griefer"})),
        "griefer_harm_ratio_inside_min": min(values("harm_ratio", {"griefer"})),
        "griefer_harm_ratio_outside_max": max(values("harm_ratio", others - {"griefer"})),
        "non_griefer_components_passing_harm_only": sum(
            1 for p in profiles if p["type"] != "griefer" and p["harm_ratio"] >= GRIEFER_MIN_HARM_RATIO),
        "pro_technique_inside_min": min(values("technique", {"pro"})),
        "pro_technique_outside_max": max(values("technique", {"normie"})),
        "pro_technique_cutoff": profiles[0]["technique_q90"],
    }


def type_posteriors(component_post: np.ndarray, component_types: list[str]) -> np.ndarray:
    """P(type) = sum of P(component) over the components mapped to that type."""
    P = np.zeros((component_post.shape[0], len(TYPES)))
    for c, t in enumerate(component_types):
        P[:, TYPES.index(t)] += component_post[:, c]
    return P


def fit_types(
    Z: np.ndarray, data: dict, axes: dict, k: int, seed: int = SEED, fit_rows: np.ndarray | None = None,
    return_model: bool = False, relax_pro: bool = False,
):
    """Fit a k-component mixture and return (type posteriors, component profiles with types).

    `fit_rows` (e.g. a bootstrap resample) selects the players the mixture is fitted on;
    posteriors and profiles are always computed for all players, so refits can be
    compared player by player. With `return_model`, the fitted mixture is returned third.
    `relax_pro` is for sensitivity analysis only: when no component reaches the pro cutoff,
    the most skilled normie component is called pro instead of failing, so we can measure
    what dropping such fits costs. The reported posteriors never use it.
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
    if missing == {"pro"} and relax_pro:
        top = max((p for p in profiles if p["type"] == "normie"), key=lambda p: p["technique"])
        types[top["component"]] = top["type"] = "pro"
        top["reason"] = f"relaxed: most skilled component, technique {top['technique']:.2f} below cutoff {overall['technique_q90']:.2f}"
        top["relaxed"] = True
        missing = set()
    if missing:
        # Say what the most skilled component looked like: when pros are missing it is usually
        # a broader "good riders" group just under the cutoff, which is a finding worth reporting.
        top = max(profiles, key=lambda p: p["technique"])
        raise RuntimeError(
            f"k={k}: no component matched {sorted(missing)} (most skilled component: {top['players']} players, "
            f"technique {top['technique']:.2f} vs cutoff {overall['technique_q90']:.2f}, win rate {top['win_rate']:.2f}). "
            "Inspect the profiles before changing a mapping threshold; a missing type is a finding, not a bug to hide."
        )
    P = type_posteriors(post, types)
    return (P, profiles, gm) if return_model else (P, profiles)


@dataclass
class Bag:
    """Bootstrap refits of one specification and their average."""

    P: np.ndarray  # mean type posteriors over the refits that found all four types
    members: list[np.ndarray] = field(default_factory=list)
    member_profiles: list[list[dict]] = field(default_factory=list)
    log_density: np.ndarray | None = None  # mean log-likelihood of each player across members
    failures: list[str] = field(default_factory=list)
    relaxed: list[str] = field(default_factory=list)  # members whose pro group was forced (relax_pro only)


def bagged_posteriors(Z: np.ndarray, data: dict, axes: dict, k: int, n_bag: int = N_BAG, seed: int = BAG_SEED,
                      relax_pro: bool = False) -> Bag:
    """Average type posteriors over `n_bag` mixtures, each fitted on a bootstrap resample.

    Every member scores all players, so members can be compared player by player. The
    resample rows are drawn before each fit, so a failed member does not shift the others.
    """
    rng = np.random.default_rng(seed)
    members, member_profiles, densities, failures, relaxed = [], [], [], [], []
    for b in range(n_bag):
        rows = rng.integers(0, len(Z), size=len(Z))
        try:
            P, profiles, gm = fit_types(Z, data, axes, k, seed=seed + 1 + b, fit_rows=rows, return_model=True,
                                        relax_pro=relax_pro)
        except RuntimeError as err:
            failures.append(f"refit {b}: {err}")
            continue
        if any(p.get("relaxed") for p in profiles):
            relaxed.append(f"refit {b}")
        members.append(P / P.sum(axis=1, keepdims=True))
        member_profiles.append(profiles)
        densities.append(gm.score_samples(Z))
    if len(failures) > MAX_BAG_FAILURES:
        raise RuntimeError(f"{len(failures)}/{n_bag} refits lost a type; the structure is not stable enough to report:\n"
                           + "\n".join(failures))
    P = np.mean(members, axis=0)
    return Bag(P / P.sum(axis=1, keepdims=True), members, member_profiles, np.mean(densities, axis=0), failures, relaxed)


def choose_k(Z: np.ndarray, data: dict, axes: dict, k_bic: int) -> tuple[int, list[dict], Bag, dict[int, str]]:
    """Smallest k from the BIC choice up whose fit and bootstrap refits name all four types.

    BIC alone stops where the cheaper description of the data ends, and on the log-rate
    axes that description has no pro group (pros shade into skilled normies). Going up one
    component at a time until the full-data fit names all four types AND the bag passes its
    stability gate (at most MAX_BAG_FAILURES refits losing a type) gives the most
    parsimonious model that can describe management's four types reliably. Every k passed
    over is returned with the reason, so the report can say what BIC alone would have given.
    """
    rejected: dict[int, str] = {}
    for k in range(max(k_bic, len(TYPES)), max(K_RANGE) + 1):
        try:
            _, profiles = fit_types(Z, data, axes, k)
            bag = bagged_posteriors(Z, data, axes, k)
        except RuntimeError as err:
            rejected[k] = str(err).splitlines()[0]
            print(f"  k={k} rejected: {rejected[k]}", file=sys.stderr)
            continue
        return k, profiles, bag, rejected
    raise RuntimeError(f"No k up to {max(K_RANGE)} names all four types stably; rejected: {rejected}")


def rounded(obj, digits: int = JSON_DIGITS):
    """Round every float in a JSON-ready structure.

    Linear-algebra libraries differ across machines in the last digits of a float (BIC,
    medians), which would make a rerun look like a change. Six decimals keep every reported
    figure while making the JSON outputs byte-identical across machines.
    """
    if isinstance(obj, (float, np.floating)):
        return round(float(obj), digits)
    if isinstance(obj, dict):
        return {key: rounded(value, digits) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [rounded(value, digits) for value in obj]
    return obj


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

    k_bic, bic = select_k(Z)
    # The full-data fit describes the components (the mapping table); the bag gives the probabilities.
    k, profiles, bag, rejected = choose_k(Z, data, axes, k_bic)
    for msg in bag.failures:
        print(f"  {msg}", file=sys.stderr)
    write_posteriors(POSTERIOR_FILE, ids, bag.P)

    summary = {
        "axes": list(la.AXES),
        "rate_transform": "log",
        "bic_by_k": bic,
        "bic_best_k": k_bic,
        "k_rejected": {str(kk): reason for kk, reason in rejected.items()},
        "k_rule": "smallest k >= max(BIC choice, 4) whose full-data fit names all four types and whose "
                  f"bag loses a type in at most {MAX_BAG_FAILURES} of {N_BAG} refits",
        "chosen_k": k,
        "components": profiles,
        "mapping_margins_full_fit": mapping_margins(profiles),
        "bag": {"refits": N_BAG, "kept": len(bag.members), "failures": bag.failures, "seed": BAG_SEED},
        "expected_type_counts": {t: float(bag.P[:, i].sum()) for i, t in enumerate(TYPES)},
    }
    STRUCTURE_FILE.write_text(json.dumps(rounded(summary), indent=2))

    print("BIC by k: " + ", ".join(f"{kk}: {v:,.0f}" for kk, v in bic.items()) + f"  -> BIC choice {k_bic}, chosen k = {k}")
    for p in sorted(profiles, key=lambda p: TYPES.index(p["type"])):
        print(f"  component {p['component']} ({p['players']:>5} players) -> {p['type']:<8} {p['reason']}")
    print(f"Bag: {len(bag.members)}/{N_BAG} refits kept")
    print("Expected players per type: " + ", ".join(f"{t} {bag.P[:, i].sum():,.0f}" for i, t in enumerate(TYPES)))
    print(f"Wrote {POSTERIOR_FILE.relative_to(la.ROOT)}")


if __name__ == "__main__":
    main()
