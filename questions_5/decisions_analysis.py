"""Question 5 decisions: every number, table and figure for the decisions page.

Reads a posterior file (player_id, p_normie, p_pro, p_cheater, p_griefer), then:

1. labels each player (most likely type; a macro-F1 reweighting is checked, not used)
   and chooses an action (lowest expected cost);
2. breaks the expected cost down by (true type, action) and ranks players by how much
   knowing their true type would save, which is where a manual review pays off;
3. when the posterior file is ours, rebuilds the bagged model from its refits to measure,
   per player, how many refits agree with the ensemble's label and action, and fits an
   independent replicate plus neighbouring specifications (k-1, k+1, practice as an axis);
4. scores our actions and simpler policies under every one of those models and reports
   regret (cost above the best rule for that model), because scoring a policy only under
   the model that chose it is circular;
5. checks the types against league measures the model never saw, practice included;
6. stress-tests the survey claim, prior shifts, overconfidence and stricter cheater rules;
7. lists overlap and outlier players, the skilled players we sanction, how far each mapping
   threshold sits from the components, example players, and the checks behind what we
   ignored (complaints, latency, bakery visits);
8. writes output/q5_decisions.json, output/q5_actions.csv, output/q5_report_tables.md and
   figures/q5_decisions_*.png.

Run: python questions_5/decisions_analysis.py [--posteriors PATH] [--skip-refits]

Every expected cost or mistake count is a model's estimate: we have no true types.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # scripts write files; no window needed
import matplotlib.pyplot as plt
from matplotlib import patheffects
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

import decisions as dec
import league_axes as la
import provisional_posteriors as pp

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "output"
OUTLIER_FILE = OUTPUT / "q5_outliers.csv"  # page 1 (structure) writes it; read-only here
FIGURES = HERE / "figures"

TYPES, ACTIONS = dec.TYPES, dec.ACTIONS
NORMIE, PRO, CHEATER, GRIEFER = range(4)
ENCOURAGE, RETAIN, WARN, TERMINATE = range(4)
# Two palettes that share no colour, so no reader links "cheater" to "terminate".
TYPE_COLORS = {"normie": "#a6a6a6", "pro": "#1f77b4", "cheater": "#9467bd", "griefer": "#8c564b"}
ACTION_COLORS = {"encourage": "#2ca02c", "retain": "#17becf", "warn": "#ff7f0e", "terminate": "#d62728"}

SETTLED_MIN = 0.90  # share of refits that must give the same action for it to be "settled"
LEANING_MIN = 0.60
REPLICATE_SEED = pp.BAG_SEED + 1000  # fresh resamples for an independent copy of our model
SURVEY_CHEATER_SHARE = 0.002  # spec p.5: 99.8% of survey respondents said they never cheated
OVERLAP_TOP_P = 0.6  # a label whose best type has < 60% is reported as overlap
# A "clear" example needs this probability and every refit agreeing. Averaging refits rarely
# leaves anyone at 0.99 (no pro reaches it), so 0.95 is the highest bar every type can meet.
CLEAR_MIN = 0.95
OUTLIER_SHARE = 0.01  # lowest 1% of mixture density are reported as outliers
REVIEW_SIZES = (500, 1000)  # manual-review batch sizes for the value-of-information table

# What-if, not the spec's table: a studio that treats cheating as harshly as griefing, so a
# cheater's row copies the griefer's (terminate 0, warn 10, encourage 24, retain 30). Readers
# who weigh fair races more than MetalMoon's own numbers do can see what that would change.
ZERO_TOLERANCE_COSTS = dec.COSTS.copy()
ZERO_TOLERANCE_COSTS[CHEATER] = dec.COSTS[GRIEFER]
# Lower warning bars tried when asking "what would catching more cheaters cost?"
WARN_CUTOFFS = (0.3, 0.1)


# ------------------------------------------------------------------------- helpers


def raw_view(data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Original league measures and simple rates, as a reader of the report would see them."""
    enc = data["peer_encounters"]
    exits = data["peer_early_exits"]
    with np.errstate(invalid="ignore", divide="ignore"):
        disconnect_share = np.where(exits > 0, data["peer_disconnects"] / exits, np.nan)
    return {
        "slalom_score": data["slalom_score"],
        "navigation_score": data["navigation_score"],
        "clean_laps": data["clean_laps"],
        "braking_error_cm": data["braking_error_cm"],
        "median_sprint_s": data["median_sprint_s"],
        "best_sprint_s": data["best_sprint_s"],
        "sprint_iqr_s": data["sprint_iqr_s"],
        "practice_minutes": data["practice_minutes"],
        "practice_share": data["practice_minutes"] / (60 * data["hours_played"]),
        "hours_played": data["hours_played"],
        "contact_per_encounter": data["contact_events"] / enc,
        "blocked_per_lobby": data["blocked_deliveries"] / data["shared_lobbies"],
        "voluntary_exit_per_encounter": (exits - data["peer_disconnects"]) / enc,
        "early_exit_per_encounter": exits / enc,
        "disconnect_share_of_exits": disconnect_share,
        "commendations_per_encounter": data["commendations"] / enc,
        "latency_ms": data["latency_ms"],
        "win_rate": data["wins"] / data["races_finished"],
        "podium_rate": data["podiums"] / data["races_finished"],
        "km_per_moving_hour": data["riding_km"] / data["moving_hours"],
        "reports_per_encounter": data["reports_received"] / enc,
        "repeat_invites_per_encounter": data["repeat_invites"] / enc,
        "bakery_per_hour": data["bakery_visits"] / data["hours_played"],
    }


# Measures that define or describe the types (the mixture saw them, directly or as parts of an axis) ...
PROFILE_MEASURES = (
    "slalom_score", "navigation_score", "clean_laps", "braking_error_cm", "median_sprint_s", "best_sprint_s",
    "sprint_iqr_s", "hours_played", "contact_per_encounter", "blocked_per_lobby",
    "voluntary_exit_per_encounter", "commendations_per_encounter",
)
# ... and measures the mixture never saw. Win rate and km per moving hour largely follow
# from sprint speed (an axis input), so they show the speed is real in races, not that it
# is legitimate. Repeat invitations, complaints and practice share are the independent ones.
HELD_OUT_MEASURES = ("win_rate", "podium_rate", "km_per_moving_hour", "reports_per_encounter",
                     "repeat_invites_per_encounter", "practice_share")


def by_label(labels: np.ndarray, raw: dict, names: tuple[str, ...]) -> dict[str, dict[str, float]]:
    out = {"all players": {m: float(np.nanmedian(raw[m])) for m in names}}
    for i, t in enumerate(TYPES):
        out[t] = {m: float(np.nanmedian(raw[m][labels == i])) for m in names}
    return out


def counts(values: np.ndarray, names: tuple[str, ...]) -> dict[str, int]:
    return {n: int(np.sum(values == i)) for i, n in enumerate(names)}


def crosstab(labels: np.ndarray, actions: np.ndarray) -> dict[str, dict[str, int]]:
    return {t: {a: int(np.sum((labels == i) & (actions == j))) for j, a in enumerate(ACTIONS)} for i, t in enumerate(TYPES)}


def flips(base: np.ndarray, other: np.ndarray) -> int:
    return int(np.sum(base != other))


def pair_counts(base: np.ndarray, other: np.ndarray, names: tuple[str, ...]) -> dict[str, int]:
    """How changes break down, e.g. {'retain -> encourage': 243}: which boundary moved."""
    out: dict[str, int] = {}
    for a, b in zip(base[base != other], other[base != other]):
        key = f"{names[a]} -> {names[b]}"
        out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def cost_gap(P: np.ndarray) -> np.ndarray:
    """Expected-cost gap between the best and second-best action: how much the choice matters."""
    ec = np.sort(dec.expected_costs(P), axis=1)
    return ec[:, 1] - ec[:, 0]


def complaints_policy(raw: dict[str, np.ndarray]) -> np.ndarray:
    """Illustrative only: act on complaints alone (warn top 5% by reports/encounter, terminate top 1%).

    The cutoffs are arbitrary, so we never present this as a serious alternative; it shows
    the direction of the damage when allegations are taken as evidence.
    """
    r = raw["reports_per_encounter"]
    warn_cut, term_cut = np.quantile(r, [0.95, 0.99])
    actions = np.full(len(r), ENCOURAGE)
    actions[r >= warn_cut] = WARN
    actions[r >= term_cut] = TERMINATE
    return actions


# ------------------------------------------------------------------------ refits


def refit_models(data: dict, axes: dict, k: int, P_reported: np.ndarray) -> dict:
    """Rebuild our bagged model and fit the alternatives it is compared with.

    The rebuild must reproduce the posterior file; otherwise the file is stale and every
    agreement number would describe a different model. Alternatives that cannot find all
    four types are recorded as findings instead of stopping the run.
    """
    Z = la.axes_matrix(axes)
    bag = pp.bagged_posteriors(Z, data, axes, k)
    drift = float(np.abs(bag.P - P_reported).max())
    if drift > 1e-5:  # the file stores 6 decimals
        raise RuntimeError(f"Rebuilt model differs from the posterior file by {drift:.2g}; rerun provisional_posteriors.py first.")
    # Only the replicate draws new resamples; the others reuse ours so that each isolates one
    # change of specification. All share our axes and mapping rules, so together they measure
    # sensitivity to our own choices, not closeness to the truth.
    specs = {
        "independent replicate": (Z, k, REPLICATE_SEED, False),
        f"k={k - 1}": (Z, k - 1, pp.BAG_SEED, False),
        f"k={k + 1}": (Z, k + 1, pp.BAG_SEED, False),
        "practice share as an axis": (la.axes_matrix(axes, la.PRACTICE_SPEC_AXES), k, pp.BAG_SEED, False),
    }
    if bag.failures:
        # Our bag dropped refits with no pro group; this keeps them, calling their most skilled
        # component pro, to show what the dropping costs. With no dropped refit it would only
        # repeat our own model, so it is left out rather than reported as a trivial zero.
        specs[f"all {pp.N_BAG} refits (pro forced where missing)"] = (Z, k, pp.BAG_SEED, True)
    alts, errors = {}, {}
    for name, (Zs, ks, seed, relax) in specs.items():
        try:
            alts[name] = pp.bagged_posteriors(Zs, data, axes, ks, seed=seed, relax_pro=relax)
        except RuntimeError as err:
            errors[name] = str(err)
            print(f"  alternative '{name}' not usable: {err}", file=sys.stderr)
    return {"bag": bag, "alts": alts, "errors": errors}


def member_votes(members: list[np.ndarray], actions: np.ndarray, labels: np.ndarray) -> dict:
    """Per player: share of refits whose own label/action matches the ensemble's."""
    member_actions = np.array([dec.choose_actions(Q) for Q in members])
    member_labels = np.array([Q.argmax(axis=1) for Q in members])
    return {
        "action": (member_actions == actions).mean(axis=0),
        "label": (member_labels == labels).mean(axis=0),
        "member_labels": member_labels,
    }


def action_tiers(vote: np.ndarray) -> np.ndarray:
    tiers = np.where(vote >= SETTLED_MIN, "settled", np.where(vote >= LEANING_MIN, "leaning", "contested"))
    return np.where(np.isnan(vote), "unknown", tiers)


def margins_across(member_profiles: list[list[dict]]) -> dict:
    """Worst case of each mapping margin over refits: the inside minimum, the outside maximum."""
    rows = [pp.mapping_margins(p) for p in member_profiles]
    out = {}
    for key in rows[0]:
        vals = [r[key] for r in rows]
        out[key] = float(max(vals)) if ("outside" in key or "passing" in key) else float(min(vals))
    out["refits_where_a_non_griefer_passed_the_harm_cutoff"] = int(sum(r["non_griefer_components_passing_harm_only"] > 0 for r in rows))
    return out


# ------------------------------------------------------------------------ analyses


def sensitivity(P: np.ndarray, labels: np.ndarray, actions: np.ndarray) -> list[dict]:
    """How many labels and actions change, and what it costs to ignore the change (regret).

    Regret = expected cost of keeping today's actions minus the best achievable, both
    under the scenario's probabilities. Small regret means the decisions are robust even
    if the scenario is true. Each row also reports how many players of each type the
    scenario implies, which is what exposes the survey scenario as incompatible with the data.
    """
    # Bayes: posterior odds scale with prior odds. Multiplying P(cheater) by f and renormalising
    # moves the cheater share from s0 to f*s0 / (f*s0 + 1 - s0); solving for the survey share
    # gives the odds ratio below. The mean posterior estimates today's prior share s0.
    s0 = P[:, CHEATER].mean()
    survey_factor = (SURVEY_CHEATER_SHARE / (1 - SURVEY_CHEATER_SHARE)) / (s0 / (1 - s0))
    # Prior odds halved or doubled: for rare types that is close to halving or doubling their share.
    scenarios = [(f"{t} {f:g}x as common", dec.reweight_priors(P, {t: f})) for t in ("pro", "cheater", "griefer") for f in (0.5, 2.0)]
    scenarios.append((f"cheater prior cut {1 / survey_factor:.0f}x (survey: {SURVEY_CHEATER_SHARE:.1%})",
                      dec.reweight_priors(P, {"cheater": survey_factor})))
    scenarios += [(f"model less sure (temperature {T:g})", dec.temper(P, T)) for T in (1.5, 2.0, 3.0)]
    rows = []
    for name, Q in scenarios:
        new_actions = dec.choose_actions(Q)
        keep = dec.evaluate_policy(Q, actions)["expected_mean_cost"]
        best = dec.evaluate_policy(Q, new_actions)["expected_mean_cost"]
        rows.append({
            "scenario": name,
            "action_flips": flips(actions, new_actions),
            "label_flips": flips(labels, Q.argmax(axis=1)),
            "action_flip_pairs": pair_counts(actions, new_actions, ACTIONS),
            "n_warn_after": int(np.sum(new_actions == WARN)),
            "n_terminate_after": int(np.sum(new_actions == TERMINATE)),
            "expected_type_counts_after": {t: float(Q[:, i].sum()) for i, t in enumerate(TYPES)},
            "label_counts_after": counts(Q.argmax(axis=1), TYPES),
            "expected_cost_keep_actions": keep,
            "regret": keep - best,
        })
    return rows


def cheater_tradeoff(P: np.ndarray, labels: np.ndarray, actions: np.ndarray) -> dict:
    """Missed cheaters versus innocent players punished, for stricter alternatives to our rule.

    Two levers are kept apart on purpose. Lowering the warning bar catches more cheaters
    (fewer false negatives) at the price of warning more pros and normies. Terminating
    instead of warning, for the same players warned for cheating, changes only how hard
    they are punished, so it catches no extra cheaters. The zero-tolerance row re-solves the Bayes rule under
    ZERO_TOLERANCE_COSTS. Every row is scored under both tables, so the reader sees what
    each policy costs by MetalMoon's numbers and by the stricter ones.

    Counts are expectations under our own posteriors (no true types exist), so they
    illustrate the trade-off rather than measure it.
    """
    sanctioned = np.isin(actions, [WARN, TERMINATE])
    policies = {"expected-cost rule (ours)": actions}
    for cutoff in WARN_CUTOFFS:
        stricter = actions.copy()
        stricter[~sanctioned & (P[:, CHEATER] >= cutoff)] = WARN
        policies[f"also warn if P(cheater) >= {cutoff:g}"] = stricter
    harsher = actions.copy()
    harsher[(actions == WARN) & (P[:, CHEATER] >= P[:, GRIEFER])] = TERMINATE
    policies["terminate instead of warning (cheating)"] = harsher
    policies["zero-tolerance table (Bayes rule)"] = dec.choose_actions(P, ZERO_TOLERANCE_COSTS)

    rows = []
    for name, a in policies.items():
        spec = dec.evaluate_policy(P, a)
        c = spec["expected_counts"]
        rows.append({
            "policy": name,
            "expected_cheaters_missed": spec["expected_cheaters_unwarned"],
            "expected_cheaters_sanctioned": c["cheater"]["warn"] + c["cheater"]["terminate"],
            "expected_pros_warned": c["pro"]["warn"],
            "expected_pros_terminated": c["pro"]["terminate"],
            "expected_normies_warned": c["normie"]["warn"],
            "expected_normies_terminated": c["normie"]["terminate"],
            "n_warn": spec["n_warn"],
            "n_terminate": spec["n_terminate"],
            "expected_mean_cost_spec_table": spec["expected_mean_cost"],
            "expected_mean_cost_zero_tolerance_table": dec.evaluate_policy(P, a, ZERO_TOLERANCE_COSTS)["expected_mean_cost"],
        })
    bands = []
    for low, high in [(0.0, 0.1), (0.1, 0.3), (0.3, 1.0)]:
        in_band = ~sanctioned & (P[:, CHEATER] >= low) & (P[:, CHEATER] < high)
        bands.append({"p_cheater_from": low, "p_cheater_to": high, "players": int(in_band.sum()),
                      "expected_cheaters": float(P[in_band, CHEATER].sum())})
    zero_tol = policies["zero-tolerance table (Bayes rule)"]
    return {
        "rows": rows,
        "missed_cheaters_by_probability": bands,
        "zero_tolerance_cheater_costs": dict(zip(ACTIONS, map(float, ZERO_TOLERANCE_COSTS[CHEATER]))),
        "zero_tolerance_labelled_cheaters_by_action": {a: int(np.sum((labels == CHEATER) & (zero_tol == j))) for j, a in enumerate(ACTIONS)},
        "zero_tolerance_switch_points": {
            f"{x} vs cheater": [(float(s.low), float(s.high), s.action) for s in dec.pairwise_policy(x, "cheater", ZERO_TOLERANCE_COSTS)]
            for x in ("pro", "normie")},
    }


def label_confidence(P: np.ndarray, label_vote: np.ndarray) -> dict:
    top = P.max(axis=1)
    return {
        "top_p_at_least_0.99": int(np.sum(top >= 0.99)),
        "top_p_at_least_0.9": int(np.sum(top >= 0.9)),
        "top_p_below_0.6": int(np.sum(top < 0.6)),
        "top_p_below_0.5": int(np.sum(top < 0.5)),
        "label_same_in_every_refit": None if np.isnan(label_vote).all() else int(np.sum(label_vote >= 1.0)),
    }


def overlap_and_outliers(P: np.ndarray, labels: np.ndarray, actions: np.ndarray, log_density: np.ndarray | None) -> dict:
    """The spec's 'overlap, outliers and unassigned', decision-side view.

    Overlap = no type above OVERLAP_TOP_P, grouped by the two types in doubt. Outliers =
    lowest-density players under the mixture. Every player still receives a label and an
    action; these lists say whose label to trust least.
    """
    top = P.max(axis=1)
    second = np.argsort(P, axis=1)[:, -2]
    low = top < OVERLAP_TOP_P
    pairs: dict[str, int] = {}
    for a, b in zip(labels[low], second[low]):
        key = " / ".join(sorted((TYPES[a], TYPES[b])))
        pairs[key] = pairs.get(key, 0) + 1
    out = {
        "overlap_players": int(low.sum()),
        "overlap_pairs": dict(sorted(pairs.items(), key=lambda kv: -kv[1])),
        "overlap_actions": counts(actions[low], ACTIONS),
        "no_majority_type": int(np.sum(top < 0.5)),
    }
    if log_density is not None:
        outlier = log_density <= np.quantile(log_density, OUTLIER_SHARE)
        out["outliers"] = {
            "players": int(outlier.sum()),
            "labels": counts(labels[outlier], TYPES),
            "actions": counts(actions[outlier], ACTIONS),
            "share_terminated": float(np.mean(actions[outlier] == TERMINATE)),
            "share_terminated_all_players": float(np.mean(actions == TERMINATE)),
            "share_top_p_at_least_0.99": float(np.mean(top[outlier] >= 0.99)),
            "share_top_p_at_least_0.99_all_players": float(np.mean(top >= 0.99)),
        }
    return out


def value_of_information(P: np.ndarray, actions: np.ndarray) -> dict:
    """Where a manual review pays off.

    Every type has a zero-cost action, so a player's expected cost under our action is
    exactly what learning their true type would save. Sorting players by it ranks them for
    review; the share of all expected cost held by the top few hundred is the payoff.
    """
    ec = dec.expected_costs(P)[np.arange(len(P)), actions]
    order = np.argsort(-ec)
    total = float(ec.sum())
    not_sanctioned = np.isin(actions, [ACTIONS.index("encourage"), ACTIONS.index("retain")])
    cheater = TYPES.index("cheater")

    def batch(n: int) -> dict:
        top = order[:n]
        lenient = top[not_sanctioned[top]]
        return {"share_of_expected_cost": float(ec[top].sum() / total),
                "actions": counts(actions[top], ACTIONS),
                "labels": counts(P[top].argmax(axis=1), TYPES),
                # How much of the cheating we let through a review of this batch could catch.
                "expected_cheaters_among_not_sanctioned": float(P[lenient, cheater].sum()),
                "expected_cheaters_not_sanctioned_overall": float(P[not_sanctioned, cheater].sum())}

    return {"total_expected_points": total, **{f"top_{n}": batch(n) for n in REVIEW_SIZES}}


def skilled_players(ids, axes, raw, P, labels, actions, vote) -> dict:
    """The feared mistake in concrete terms: what happens to riders with pro-level skill.

    Skilled = technique in the top 10% (the pro rule's cutoff). We list every skilled
    player we warn or terminate with the evidence behind it, and check that rough play on
    its own (contact or blocking >= 3x typical) does not get a skilled rider sanctioned.
    """
    skilled = axes["technique"] >= np.quantile(axes["technique"], pp.PRO_MIN_TECHNIQUE_QUANTILE)
    typical = {m: float(np.median(raw[m])) for m in ("contact_per_encounter", "blocked_per_lobby", "voluntary_exit_per_encounter")}
    rough = skilled & ((raw["contact_per_encounter"] >= 3 * typical["contact_per_encounter"])
                       | (raw["blocked_per_lobby"] >= 3 * typical["blocked_per_lobby"]))
    # Pro-level skill plus heavy blocking while riders do not walk out: no component describes it.
    blockers = skilled & (raw["blocked_per_lobby"] >= 3 * typical["blocked_per_lobby"]) & (
        raw["voluntary_exit_per_encounter"] < 1.5 * typical["voluntary_exit_per_encounter"])
    sanctioned = np.flatnonzero(skilled & np.isin(actions, [WARN, TERMINATE]))
    listed = [{
        "player_id": str(ids[i]), "label": TYPES[labels[i]], "action": ACTIONS[actions[i]],
        "action_agreement": None if np.isnan(vote[i]) else float(vote[i]),
        **{f"p_{t}": float(P[i, j]) for j, t in enumerate(TYPES)},
        **{f"{m}_x_typical": float(raw[m][i] / typical[m]) for m in typical},
        "reports_per_encounter": float(raw["reports_per_encounter"][i]),
        "win_rate": float(raw["win_rate"][i]),
    } for i in sanctioned[np.argsort(-P[sanctioned, GRIEFER])]]
    return {
        "skilled_players": int(skilled.sum()),
        "skilled_by_label": counts(labels[skilled], TYPES),
        "skilled_by_action": counts(actions[skilled], ACTIONS),
        "skilled_rough_players": int(rough.sum()),
        "skilled_rough_by_action": counts(actions[rough], ACTIONS),
        "skilled_blockers_riders_stay": int(blockers.sum()),
        "skilled_blockers_by_label": counts(labels[blockers], TYPES),
        "skilled_blockers_by_action": counts(actions[blockers], ACTIONS),
        "skilled_blockers_median_top_p": float(np.median(P[blockers].max(axis=1))) if blockers.any() else None,
        "skilled_sanctioned": listed,
    }


def held_out_discrimination(raw: dict, labels: np.ndarray) -> dict:
    """AUC of single held-out measures between two labelled groups (0.5 = no separation)."""
    def auc(measure: str, high: int, low: int) -> float:
        m = (labels == high) | (labels == low)
        return float(roc_auc_score(labels[m] == high, raw[measure][m]))
    return {
        "complaints: cheater above pro": auc("reports_per_encounter", CHEATER, PRO),
        "complaints: griefer above normie": auc("reports_per_encounter", GRIEFER, NORMIE),
        "repeat invites: pro above cheater": auc("repeat_invites_per_encounter", PRO, CHEATER),
        "practice share: pro above cheater": auc("practice_share", PRO, CHEATER),
        "practice share: pro above normie": auc("practice_share", PRO, NORMIE),
        "win rate: cheater above pro": auc("win_rate", CHEATER, PRO),
    }


def action_drivers(P: np.ndarray, labels: np.ndarray, actions: np.ndarray) -> dict:
    """What the headline counts actually contain (who is warned, who gets a perk)."""
    warn = actions == WARN
    retained = actions == RETAIN
    return {
        "warnings_driven_by_cheating": int(np.sum(warn & (P[:, CHEATER] >= P[:, GRIEFER]))),
        "warnings_driven_by_griefing": int(np.sum(warn & (P[:, GRIEFER] > P[:, CHEATER]))),
        "warned_by_label": counts(labels[warn], TYPES),
        "retained_by_label": counts(labels[retained], TYPES),
        "min_p_pro_among_retained": float(P[retained, PRO].min()) if retained.any() else None,
        "terminated_by_label": counts(labels[actions == TERMINATE], TYPES),
    }


def sprint_extremes(raw: dict, labels: np.ndarray) -> dict:
    """Share of each label whose best sprint beats 99% of pros: speed no pro reaches."""
    cut = float(np.quantile(raw["best_sprint_s"][labels == PRO], 0.01))
    return {"pro_best_sprint_1st_percentile_s": cut,
            **{f"share_{t}_faster": float(np.mean(raw["best_sprint_s"][labels == i] < cut)) for i, t in enumerate(TYPES)}}


def spec_comparison(labels: np.ndarray, actions: np.ndarray, Q: np.ndarray, raw: dict) -> dict:
    """Ours (no practice axis) against the practice-axis specification, on the players they dispute.

    The disputed pros are the evidence for dropping practice: whichever group looks more
    pro-like on measures neither model saw (wins, repeat invitations) was classified better.
    """
    other_labels, other_actions = Q.argmax(axis=1), dec.choose_actions(Q)
    groups = {
        "pro in both": (labels == PRO) & (other_labels == PRO),
        "pro only without practice (ours)": (labels == PRO) & (other_labels != PRO),
        "pro only with practice": (labels != PRO) & (other_labels == PRO),
        "griefer in both": (labels == GRIEFER) & (other_labels == GRIEFER),
        "griefer only without practice (ours)": (labels == GRIEFER) & (other_labels != GRIEFER),
        "griefer only with practice": (labels != GRIEFER) & (other_labels == GRIEFER),
    }
    measures = ("win_rate", "repeat_invites_per_encounter", "reports_per_encounter", "practice_share", "commendations_per_encounter")
    return {
        "label_flips": pair_counts(labels, other_labels, TYPES),
        "action_flips": pair_counts(actions, other_actions, ACTIONS),
        "groups": {g: {"players": int(m.sum()), "our_actions": counts(actions[m], ACTIONS),
                       **{x: float(np.nanmedian(raw[x][m])) if m.any() else None for x in measures}} for g, m in groups.items()},
    }


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Rank correlation with tied values given their average rank.

    Some measures are heavily tied (win rate takes about 1,500 distinct values over 12,000
    players), and breaking ties by sort order would make the result depend on the machine.
    """
    rho = spearmanr(x, y).statistic
    if not np.isfinite(rho):
        raise ValueError("Rank correlation is undefined (a constant input)")
    return float(rho)


def practice_evidence(axes: dict, raw: dict, labels: np.ndarray) -> dict:
    """How independent is the held-out evidence really?

    Practice share tracks technique, so pros (picked on technique) practise more almost by
    construction; the honest test removes technique first. The question that matters for
    cheating is different: do fast-for-their-technique players practise more? If not,
    practice cannot help separate cheaters from pros beyond what technique already does.
    Win rate and repeat invitations get the same scrutiny: one follows speed, the other
    overlaps commendations, which is a mixture axis.
    """
    log_share = np.log(raw["practice_share"])  # all shares are positive (minimum 0.002)
    t = axes["technique"]
    X = np.column_stack([np.ones_like(t), t, t ** 2])
    beyond = log_share - X @ np.linalg.lstsq(X, log_share, rcond=None)[0]

    def auc(x: np.ndarray, high: int, low: int) -> float:
        m = (labels == high) | (labels == low)
        return float(roc_auc_score(labels[m] == high, x[m]))

    return {
        "spearman_practice_vs_technique": spearman(raw["practice_share"], t),
        "spearman_practice_vs_speed_residual": spearman(raw["practice_share"], axes["speed_residual"]),
        "spearman_win_rate_vs_sprint_speed": spearman(raw["win_rate"], -raw["median_sprint_s"]),
        "spearman_invites_vs_commendations": spearman(raw["repeat_invites_per_encounter"], raw["commendations_per_encounter"]),
        "auc_practice_pro_vs_cheater": auc(raw["practice_share"], PRO, CHEATER),
        "auc_practice_beyond_technique_pro_vs_cheater": auc(beyond, PRO, CHEATER),
        "auc_practice_pro_vs_normie": auc(raw["practice_share"], PRO, NORMIE),
        "auc_practice_beyond_technique_pro_vs_normie": auc(beyond, PRO, NORMIE),
        "auc_commendations_pro_vs_cheater": auc(raw["commendations_per_encounter"], PRO, CHEATER),
    }


def gifted_and_accused(P: np.ndarray, labels: np.ndarray, actions: np.ndarray, raw: dict) -> dict:
    """The spec's warning, as a population: riders who win a lot and draw many complaints.

    Top 5% win rate and at least 5x the typical complaint rate. Whoever we warn here should
    be warned for cheating evidence, not for winning; the expected pros among them say how often
    we would be warning a gifted rider.
    """
    g = (raw["win_rate"] >= np.quantile(raw["win_rate"], 0.95)) & (
        raw["reports_per_encounter"] >= 5 * np.median(raw["reports_per_encounter"]))
    warned = g & (actions == WARN)
    return {
        "players": int(g.sum()),
        "by_action": counts(actions[g], ACTIONS),
        "by_label": counts(labels[g], TYPES),
        "warned_by_label": counts(labels[warned], TYPES),
        "expected_pros_among_warned": float(P[warned, PRO].sum()),
        "max_p_pro_among_warned": float(P[warned, PRO].max()) if warned.any() else None,
        "terminated_by_label": counts(labels[g & (actions == TERMINATE)], TYPES),
    }


def cost_breakdown(contribution: dict) -> dict:
    """Group the expected cost by kind of mistake, summed before rounding."""
    c = contribution
    groups = {
        "under-reaction": c["cheater"]["encourage"] + c["cheater"]["retain"] + c["griefer"]["encourage"]
        + c["griefer"]["retain"] + c["griefer"]["warn"],
        "misplaced perks": c["pro"]["encourage"] + c["normie"]["retain"],
        "false accusation": c["normie"]["warn"] + c["normie"]["terminate"] + c["pro"]["warn"] + c["pro"]["terminate"],
    }
    total = sum(sum(row.values()) for row in c.values())
    return {k: {"points_per_player": v, "share": v / total} for k, v in groups.items()} | {"total": total}


def reconsider_counts(P: np.ndarray, labels: np.ndarray, raw: dict) -> dict:
    """How many labelled players already show the evidence that would overturn their label."""
    pro_iqr = np.median(raw["sprint_iqr_s"][labels == PRO])
    pro_share = np.median(raw["practice_share"][labels == PRO])
    cheat = labels == CHEATER
    pro_like = cheat & (raw["sprint_iqr_s"] <= pro_iqr) & (raw["practice_share"] >= pro_share)
    grief = labels == GRIEFER
    laggy = grief & (raw["disconnect_share_of_exits"] > 0.5)
    return {
        "cheaters_with_pro_consistency_and_practice": int(pro_like.sum()),
        "cheaters_total": int(cheat.sum()),
        "pro_median_sprint_iqr_s": float(pro_iqr),
        "pro_median_practice_share": float(pro_share),
        "griefers_whose_exits_are_mostly_disconnects": int(laggy.sum()),
        "griefers_total": int(grief.sum()),
    }


def load_outlier_flags(ids: np.ndarray) -> np.ndarray | None:
    """Page 1's DBSCAN outlier flags (output/q5_outliers.csv), aligned to our player order.

    Returns None, with a note, when page 1 has not produced the file yet; the example that
    needs it is then left out. A file that exists but does not match the League rows is an
    error, because a misaligned flag would silently describe the wrong player.
    """
    if not OUTLIER_FILE.exists():
        print(f"  note: {OUTLIER_FILE.name} not found (page 1 writes it); the outlier example is left out", file=sys.stderr)
        return None
    with OUTLIER_FILE.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if [r["player_id"] for r in rows] != [str(i) for i in ids]:
        raise ValueError(f"{OUTLIER_FILE} is not in League row order; rerun page 1's structure_workflow.py")
    return np.array([r["is_outlier"] == "1" for r in rows])


def pick_examples(ids, P, labels, actions, vote_action, vote_label, axes, raw, log_density) -> list[dict]:
    """Clear and ambiguous player per type, plus the cases the spec hints at.

    Clear examples avoid the top latency decile so a reader cannot blame a bad connection,
    and need every refit to agree (when refits exist).
    """
    p_label = P[np.arange(len(P)), labels]
    feats = la.axes_matrix(axes)
    calm_net = raw["latency_ms"] < np.quantile(raw["latency_ms"], 0.9)
    unanimous = np.isnan(vote_action) | ((vote_action >= 1.0) & (vote_label >= 1.0))
    picks: list[tuple[str, int]] = []
    for i, t in enumerate(TYPES):
        members = labels == i
        sure = members & (p_label >= CLEAR_MIN) & unanimous & calm_net
        if sure.any():
            centre = np.median(feats[sure], axis=0)  # most typical sure member
            picks.append((f"clear {t}", int(np.flatnonzero(sure)[np.argmin(np.linalg.norm(feats[sure] - centre, axis=1))])))
        unsure = np.flatnonzero(members & (p_label < 0.65) & calm_net)
        if unsure.size:
            picks.append((f"ambiguous {t}", int(unsure[np.argmin(np.abs(p_label[unsure] - 0.5))])))
    # The televised-final case: torn between pro and cheater, little else in play.
    pc = P[:, CHEATER] / (P[:, CHEATER] + P[:, PRO] + 1e-12)
    torn = np.flatnonzero((P[:, CHEATER] + P[:, PRO] > 0.8) & (pc > 0.5) & (pc < 0.7))
    if torn.size:
        picks.append(("pro or cheater? (hedge zone)", int(torn[np.argmin(np.abs(pc[torn] - 0.6))])))
    # "A particularly gifted player may look suspicious": a confident pro, many wins and complaints.
    gifted = np.flatnonzero((labels == PRO) & (P[:, PRO] >= 0.9) & (raw["win_rate"] >= np.quantile(raw["win_rate"], 0.95)))
    if gifted.size:
        picks.append(("gifted pro with complaints", int(gifted[np.argmax(raw["reports_per_encounter"][gifted])])))
    # A combination no component represents: pro-level skill plus heavy blocking, while other
    # riders do not walk out. No component is built for them, so their label is our judgement call.
    typical_blocked = np.median(raw["blocked_per_lobby"])
    typical_exit = np.median(raw["voluntary_exit_per_encounter"])
    skilled_blocker = np.flatnonzero((axes["technique"] >= np.quantile(axes["technique"], pp.PRO_MIN_TECHNIQUE_QUANTILE))
                                     & (raw["blocked_per_lobby"] >= 3 * typical_blocked)
                                     & (raw["voluntary_exit_per_encounter"] < 1.5 * typical_exit) & calm_net)
    if skilled_blocker.size:  # the most extreme blocker, so the case is unmistakable
        picks.append(("skilled rider who blocks", int(skilled_blocker[np.argmax(raw["blocked_per_lobby"][skilled_blocker])])))
    # A normie on a bad connection: many riders leave, but mostly through disconnects.
    laggy = np.flatnonzero((labels == NORMIE) & (raw["latency_ms"] >= np.quantile(raw["latency_ms"], 0.9))
                           & (raw["disconnect_share_of_exits"] >= 0.5))
    if laggy.size:
        picks.append(("laggy normie, many exits", int(laggy[np.argmax(raw["early_exit_per_encounter"][laggy])])))
    # Page 1's DBSCAN outlier who is nonetheless a certain cheater: shows that "outlier" means
    # "unlike everyone else", not "hard to classify". The flag comes from page 1's file.
    outlier = load_outlier_flags(ids)
    if outlier is not None:
        sure_outlier_cheater = np.flatnonzero(outlier & (labels == CHEATER) & (P[:, CHEATER] >= 0.9) & calm_net)
        if sure_outlier_cheater.size:  # the most extreme one, so the case is unmistakable
            picks.append(("outlier, yet certain", int(sure_outlier_cheater[np.argmax(axes["speed_residual"][sure_outlier_cheater])])))

    gaps = cost_gap(P)
    density_pct = None if log_density is None else np.argsort(np.argsort(log_density)) / (len(P) - 1) * 100
    examples = []
    for n, (case, idx) in enumerate(picks, start=1):
        row = {"n": n, "case": case, "player_id": str(ids[idx]), "row": idx, "label": TYPES[labels[idx]],
               "action": ACTIONS[actions[idx]],
               "action_agreement": None if np.isnan(vote_action[idx]) else float(vote_action[idx]),
               "label_agreement": None if np.isnan(vote_label[idx]) else float(vote_label[idx]),
               "cost_gap_to_next_action": float(gaps[idx]),
               "density_percentile": None if density_pct is None else float(density_pct[idx]),
               "technique": float(axes["technique"][idx]), "speed_residual": float(axes["speed_residual"][idx])}
        row.update({f"p_{t}": float(P[idx, i]) for i, t in enumerate(TYPES)})
        row.update({k: float(v[idx]) for k, v in raw.items()})
        examples.append(row)
    return examples


def trap_checks(P: np.ndarray, labels: np.ndarray, raw: dict[str, np.ndarray]) -> dict:
    """Evidence for what we chose not to use."""
    lat = raw["latency_ms"]
    decile = np.clip(np.searchsorted(np.quantile(lat, np.linspace(0, 1, 11)), lat, side="right") - 1, 0, 9)
    latency_rows = [
        {
            "decile": d + 1,
            "median_latency_ms": float(np.median(lat[decile == d])),
            "disconnect_share_of_exits": float(np.nanmean(raw["disconnect_share_of_exits"][decile == d])),
            "early_exit_per_encounter": float(np.median(raw["early_exit_per_encounter"][decile == d])),
            "reports_per_encounter_mean": float(np.mean(raw["reports_per_encounter"][decile == d])),
            "share_labelled_griefer": float(np.mean(labels[decile == d] == GRIEFER)),
            "mean_p_cheater": float(np.mean(P[decile == d, CHEATER])),
        }
        for d in range(10)
    ]
    return {
        "reports_per_encounter_mean_by_label": {t: float(raw["reports_per_encounter"][labels == i].mean()) for i, t in enumerate(TYPES)},
        "bakery_per_hour_median_by_label": {t: float(np.median(raw["bakery_per_hour"][labels == i])) for i, t in enumerate(TYPES)},
        "latency_deciles": latency_rows,
    }


# -------------------------------------------------------------------- report tables


def _fmt(v, digits: int = 2) -> str:
    return "–" if v is None else f"{v:.{digits}f}"


def report_tables(examples: list[dict], structure: dict | None) -> str:
    """Markdown tables for the report, regenerated on every run so numbers never go stale."""
    lines = ["# Q5 decisions: generated tables", "",
             "Generated by questions_5/decisions_analysis.py. Do not edit by hand; rerun instead.", ""]
    if structure is not None:
        lines += ["## Mixture components and the type each was mapped to (full-data fit)", "",
                  "| Component | Players | Type | Technique | Speed vs technique (SD) | Slalom | Median sprint (s) "
                  "| Practice share | Contact / encounter | Blocked / lobby | Voluntary exits / encounter | Rule that decided it |",
                  "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
        for p in sorted(structure["components"], key=lambda p: (TYPES.index(p["type"]), -p["players"])):
            lines.append(f"| {p['component']} | {p['players']:,} | {p['type']} | {p['technique']:.2f} | {p['speed_residual']:.2f} "
                         f"| {p['slalom_score']:.0f} | {p['median_sprint_s']:.1f} | {p['practice_share']:.3f} "
                         f"| {p['contact_per_encounter']:.3f} | {p['blocked_per_lobby']:.3f} | {p['voluntary_exit_per_encounter']:.3f} "
                         f"| {p['reason']} |")
        lines.append("")
    lines += ["## Example players", "",
              "| # | Case | Player | P(normie / pro / cheater / griefer) | Label | Action | Label agreement | Action agreement "
              "| Cost gap to next action | Slalom | Clean laps | Median sprint (s) | Practice share | Contact / enc. "
              "| Blocked / lobby | Voluntary exits / enc. | Share of exits that are disconnects | Complaints / enc. | Win rate | Latency (ms) |",
              "|---:|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for e in examples:
        probs = " / ".join(f"{e['p_' + t]:.2f}" for t in TYPES)
        lines.append(f"| {e['n']} | {e['case']} | {e['player_id']} | {probs} | {e['label']} | {e['action']} "
                     f"| {_fmt(e['label_agreement'])} | {_fmt(e['action_agreement'])} | {e['cost_gap_to_next_action']:.2f} "
                     f"| {e['slalom_score']:.1f} | {e['clean_laps']:.0f} | {e['median_sprint_s']:.1f} | {e['practice_share']:.3f} "
                     f"| {e['contact_per_encounter']:.3f} | {e['blocked_per_lobby']:.2f} | {e['voluntary_exit_per_encounter']:.3f} "
                     f"| {_fmt(None if np.isnan(e['disconnect_share_of_exits']) else e['disconnect_share_of_exits'])} "
                     f"| {e['reports_per_encounter']:.3f} | {e['win_rate']:.2f} | {e['latency_ms']:.0f} |")
    lines += ["", "Agreement = share of the bootstrap refits that give the same label or action as the averaged model. "
              "Cost gap = expected points saved by our action over the next-best one; near 0 means the choice barely matters.", ""]
    return "\n".join(lines)


# ------------------------------------------------------------------------- figures


# Sized for a figure printed at page width (about 6.5 in): an 11 in figure shrinks by about 0.6,
# so 12 pt here prints near 7 pt, the smallest comfortable size.
FIGURE_STYLE = {"font.size": 12, "axes.titlesize": 13, "legend.fontsize": 11}
LABEL_PT = 11  # example numbers
# Cases whose evidence is griefing; only these are numbered on the contact/blocking panel,
# because every other example sits inside the same crowded grey corner there.
GRIEFING_CASES = ("griefer", "block", "exits")
# The examples the report's table shows. The figures mark only these, so the text, the table
# and the figures always name the same players; the generated tables still list all of them.
REPORT_EXAMPLES = (5, 8, 9, 10, 13)


def _inside(ax, pixel: np.ndarray, margin: float) -> bool:
    """True if a screen position lies inside the plot area (labels outside collide with tick labels)."""
    box = ax.bbox
    return box.x0 + margin <= pixel[0] <= box.x1 - margin and box.y0 + margin <= pixel[1] <= box.y1 - margin


def _annotate_without_overlap(ax, xs, ys, examples, avoid=()) -> None:
    """Number each example next to its point, moving a label outward until it clears the others.

    Many examples sit in the same dense cloud, so fixed offsets stack the numbers on top of
    each other. Greedy search: for each player try eight directions at growing distances
    (in points) and keep the first spot inside the plot area, outside the `avoid` boxes
    (legends, notes), and clear of labels already placed and of the other example points.
    If no spot is clear, the label takes the candidate with the most room. A thin leader
    line links each label to its point.
    """
    px_per_pt = ax.figure.dpi / 72
    points = ax.transData.transform(np.column_stack([xs, ys]))
    directions = np.deg2rad([45, 135, -45, -135, 90, -90, 0, 180])
    candidates = [np.array([np.cos(d), np.sin(d)]) * r for r in (11, 19, 28, 39, 52) for d in directions]
    placed: list[np.ndarray] = []

    def room(here: np.ndarray, offset: np.ndarray) -> float:
        """>= 1 means clear: distance to the nearest label or point, in units of the required gap."""
        pos = here + offset * px_per_pt
        if not _inside(ax, pos, margin=7 * px_per_pt) or any(b.contains(*pos) for b in avoid):
            return -np.inf
        to_label = min((np.linalg.norm(pos - q) for q in placed), default=np.inf) / (14 * px_per_pt)
        to_point = min(np.linalg.norm(pos - q) for q in points) / (7 * px_per_pt)
        return min(to_label, to_point)

    for (x, y), here, e in zip(zip(xs, ys), points, examples):
        scores = [room(here, o) for o in candidates]
        clear = [o for o, sc in zip(candidates, scores) if sc >= 1]
        offset = clear[0] if clear else candidates[int(np.argmax(scores))]
        placed.append(here + offset * px_per_pt)
        ax.annotate(str(e["n"]), (x, y), xytext=tuple(offset), textcoords="offset points", fontsize=LABEL_PT,
                    weight="bold", ha="center", va="center",
                    path_effects=[patheffects.withStroke(linewidth=3, foreground="white")],
                    arrowprops=dict(arrowstyle="-", lw=0.7, color="black", shrinkA=5, shrinkB=1))


def figure_type_map(labels, axes, raw, examples, path: Path) -> None:
    """Where each type sits: skill vs speed (cheaters, pros) and the two griefing styles.

    Numbers are the rows of the examples table; the report caption names the cases.
    """
    with plt.rc_context(FIGURE_STYLE):
        # Wide and short (10 x 3.8 in): the report prints it at about 6 in, where this keeps the
        # 11-12 pt labels at about 7 pt on paper while taking less page height than 11 x 5 did.
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
        griefer = labels == GRIEFER
        for t in ("normie", "pro", "cheater", "griefer"):  # rare types drawn last, on top
            m = labels == TYPES.index(t)
            ax[0].scatter(axes["technique"][m], -raw["median_sprint_s"][m], s=3, alpha=0.5, c=TYPE_COLORS[t],
                          label=f"{t} ({m.sum():,})")
        for m, colour, name in [(~griefer, TYPE_COLORS["normie"], "everyone else"), (griefer, TYPE_COLORS["griefer"], "griefer")]:
            ax[1].scatter(raw["contact_per_encounter"][m], raw["blocked_per_lobby"][m], s=3, alpha=0.5, c=colour, label=name)

        # Short labels: the caption gives the technique formula; "0 = league average" is enough to read the axis.
        ax[0].set(xlabel="Technique (0 = league average)", ylabel="Sprint time (s)", title="Cheaters")
        ticks = ax[0].get_yticks()
        ax[0].set_yticks(ticks, [f"{-t:.0f}" for t in ticks])
        # Square-root axes keep the crowded corner readable without hiding zeros (log would).
        for setter in (ax[1].set_xscale, ax[1].set_yscale):
            setter("function", functions=(np.sqrt, np.square))
        # The "√" stays: tick spacing is uneven, and without it distances would be misread.
        ax[1].set(xlabel="Collisions per encounter (√)", ylabel="Blocks per lobby (√)", title="Griefers")
        ax[1].set_xticks([0, 0.1, 0.5, 1, 2, 4, 6], ["0", "0.1", "0.5", "1", "2", "4", "6"])
        ax[1].set_yticks([0, 0.2, 1, 2, 5, 10, 20], ["0", "0.2", "1", "2", "5", "10", "20"])
        ax[0].legend(markerscale=4, loc="lower right")
        ax[1].legend(markerscale=4, loc="upper right")
        # Only griefing cases are numbered on the right; the others sit in the crowded corner,
        # and a note listing them made the panel harder to read than leaving them unnumbered.
        shown = [e for e in examples if any(w in e["case"] for w in GRIEFING_CASES)]
        for a in ax:
            a.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()  # fix the layout first: label placement works in screen space
        fig.canvas.draw()
        keep_clear = [[a.get_legend().get_window_extent().expanded(1.05, 1.15)] for a in ax]
        rows = [e["row"] for e in examples]
        _annotate_without_overlap(ax[0], axes["technique"][rows], -raw["median_sprint_s"][rows], examples, keep_clear[0])
        rows = [e["row"] for e in shown]
        _annotate_without_overlap(ax[1], raw["contact_per_encounter"][rows], raw["blocked_per_lobby"][rows], shown, keep_clear[1])
        fig.savefig(path, dpi=300)
        plt.close(fig)


# The doubts that matter most for the decision, as (left type, right type) on each strip.
STRIP_PAIRS = (("normie", "pro"), ("pro", "cheater"), ("normie", "cheater"), ("normie", "griefer"))
STRIP_STEP = 1.35  # vertical room per strip: switch points sit below a bar, example markers above it
# An example is drawn on a strip only if almost all its probability is on that strip's two types;
# otherwise the third type can move its action and the strip would show the wrong one.
STRIP_MIN_PAIR_MASS = 0.8
STRIP_MIN_SIDE = 0.25  # and only if it is genuinely in doubt between the two
ACTION_TEXT = {"encourage": "white", "retain": "black", "warn": "black", "terminate": "white"}  # readable on each fill


def _strip_panel(ax, examples) -> None:
    """One bar per two-type doubt, coloured by the cheapest action as the right-hand type grows likelier.

    This draws the switch-point table directly: a reader sees the action change at each
    threshold without having to compare crossing cost lines.
    """
    for row, (ta, tb) in enumerate(STRIP_PAIRS):
        y = (len(STRIP_PAIRS) - 1 - row) * STRIP_STEP
        segments = dec.pairwise_policy(ta, tb)
        for s in segments:
            low, high = float(s.low), float(s.high)
            ax.barh(y, high - low, left=low, height=0.55, color=ACTION_COLORS[s.action], edgecolor="white", lw=1.5)
            # 10 pt: "encourage" must fit inside a 20%-wide bar at the 11 in figure width.
            ax.text((low + high) / 2, y, s.action, ha="center", va="center", fontsize=10,
                    color=ACTION_TEXT[s.action], weight="bold")
        for s in segments[1:]:
            ax.text(float(s.low), y - 0.36, f"{float(s.low):.0%}", ha="center", va="top", fontsize=10, color="0.25")
        ax.text(-0.015, y, ta, ha="right", va="center", fontsize=12)
        ax.text(1.015, y, tb, ha="left", va="center", fontsize=12)
        for e in examples:
            pa, pb = e["p_" + ta], e["p_" + tb]
            if pa + pb < STRIP_MIN_PAIR_MASS or min(pa, pb) < STRIP_MIN_SIDE:
                continue
            q = pb / (pa + pb)
            on_strip = next(s for s in segments if float(s.low) <= q <= float(s.high))
            if on_strip.action != e["action"]:
                continue  # the other two types moved this player's action; leave it off rather than mislead
            ax.plot(q, y + 0.36, marker="v", color="black", ms=7, clip_on=False)
            ax.text(q, y + 0.45, str(e["n"]), ha="center", va="bottom", fontsize=LABEL_PT, weight="bold")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.75, (len(STRIP_PAIRS) - 1) * STRIP_STEP + 0.75)
    ax.set_yticks([])
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("P(right-hand type)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_title("Cheapest action, two-type doubt", pad=26)  # same pad as the grid, so the titles align


def _count_grid(ax, labels: np.ndarray, actions: np.ndarray) -> None:
    """Players by most-likely type (rows) and action (columns); off-diagonal cells are the hedges."""
    grid = np.zeros((len(TYPES), len(ACTIONS)), dtype=int)
    np.add.at(grid, (labels, actions), 1)
    for i in range(len(TYPES)):
        row_total = grid[i].sum()
        for j, act in enumerate(ACTIONS):
            n = int(grid[i, j])
            share = n / row_total if row_total else 0.0
            if n:  # shade by share of the row, so small rows (griefers) read as clearly as normies
                ax.add_patch(plt.Rectangle((j, -i - 1), 1, 1, color=ACTION_COLORS[act], alpha=0.12 + 0.75 * share))
            dark_fill = share > 0.6 and ACTION_TEXT[act] == "white"
            ax.text(j + 0.5, -i - 0.5, f"{n:,}" if n else "-", ha="center", va="center", fontsize=11,
                    color="white" if dark_fill else "black")
    ax.set_xlim(0, len(ACTIONS))
    ax.set_ylim(-len(TYPES), 0)
    ax.set_xticks(np.arange(len(ACTIONS)) + 0.5, ACTIONS, fontsize=10)
    ax.xaxis.tick_top()
    ax.set_yticks(-np.arange(len(TYPES)) - 0.5, [f"{t} ({int(grid[i].sum()):,})" for i, t in enumerate(TYPES)])
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("Action by most likely type", pad=26)


def figure_decision_rule(labels, actions, examples, path: Path) -> None:
    """Left: the decision rule along each two-type doubt. Right: what it does to the 12,000 players."""
    with plt.rc_context(FIGURE_STYLE):
        # 11 in wide, not 14: the report prints it at the 6.5 in text width, and at 14 in the
        # 10-12 pt labels shrank to about 5 pt on paper; at 11 in they print at about 6-7 pt.
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.0), gridspec_kw={"width_ratios": [1.7, 1.15]})
        _strip_panel(ax[0], examples)
        _count_grid(ax[1], labels, actions)
        fig.subplots_adjust(left=0.075, right=0.99, top=0.80, bottom=0.15, wspace=0.55)
        fig.savefig(path, dpi=300)
        plt.close(fig)


def write_actions(path: Path, ids, P, labels, actions, vote_label, vote_action, tiers) -> None:
    ec = dec.expected_costs(P)[np.arange(len(P)), actions]
    gaps = cost_gap(P)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["player_id", "label", "action", "label_agreement", "action_agreement", "action_tier",
                    "cost_gap_to_next_action"] + [f"p_{t}" for t in TYPES] + ["expected_cost"])
        for i in range(len(P)):
            agree = ["" if np.isnan(v[i]) else f"{v[i]:.3f}" for v in (vote_label, vote_action)]
            w.writerow([ids[i], TYPES[labels[i]], ACTIONS[actions[i]], *agree, tiers[i], f"{gaps[i]:.3f}"]
                       + [f"{x:.4f}" for x in P[i]] + [f"{ec[i]:.3f}"])


# ---------------------------------------------------------------------------- main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--posteriors", type=Path, default=pp.POSTERIOR_FILE)
    parser.add_argument("--skip-refits", action="store_true", help="skip refitting the model and its alternatives (faster)")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="write outputs here instead of questions_5/output and questions_5/figures; required for "
                             "runs without refits, so a partial run never overwrites the report's files")
    args = parser.parse_args()
    posterior_path = args.posteriors.resolve()

    ids, P = dec.load_posteriors(posterior_path)
    league_ids, data = la.load_league()
    if not np.array_equal(ids, league_ids):
        raise ValueError("Posterior rows must be in league-file order; sort by the league file's player_id order.")
    axes = la.build_axes(data)
    raw = raw_view(data)

    labels = P.argmax(axis=1)
    weighted_labels, weights, f1_weighted = dec.choose_labels(P)
    actions = dec.choose_actions(P)
    policies = {
        "expected-cost rule (ours)": actions,
        "act on label": dec.label_zero_cost_actions(labels),
        "complaints only (illustrative)": complaints_policy(raw),
        "encourage everyone": np.zeros(len(P), dtype=int),
    }

    # Refits exist only for our own provisional posteriors; for another team's file we can
    # still decide, but stability must come from that team's own checks.
    ours = posterior_path == pp.POSTERIOR_FILE.resolve()
    structure = json.loads(pp.STRUCTURE_FILE.read_text()) if ours and pp.STRUCTURE_FILE.exists() else None
    refit = not args.skip_refits and structure is not None
    if not refit and args.out_dir is None:
        # Without refits the agreement columns are blank, the tiers "unknown" and the example
        # picks change, so silently replacing the full run's files would break the draft's numbers.
        raise SystemExit("This run has no refits (other posterior file or --skip-refits). Pass --out-dir DIR so it "
                         "does not overwrite the full run's outputs in questions_5/output and questions_5/figures.")
    output_dir = args.out_dir.resolve() if args.out_dir else OUTPUT
    figure_dir = output_dir / "figures" if args.out_dir else FIGURES
    if not refit:
        print("Note: no refits (other posterior file or --skip-refits); agreement, alternatives and outliers omitted.", file=sys.stderr)

    nan = np.full(len(P), np.nan)
    vote_action, vote_label, log_density = nan, nan, None
    scenarios: dict[str, np.ndarray] = {"our model": P}
    model_rows, refit_info = [], {}
    if refit:
        fits = refit_models(data, axes, structure["chosen_k"], P)
        bag = fits["bag"]
        votes = member_votes(bag.members, actions, labels)
        vote_action, vote_label, log_density = votes["action"], votes["label"], bag.log_density
        member_label_counts = np.array([[np.sum(m == i) for i in range(len(TYPES))] for m in votes["member_labels"]])
        member_type_f1 = np.array([dec.per_type_f1(m, labels) for m in votes["member_labels"]])
        refit_info = {
            "refits_kept": len(bag.members),
            "refits_failed": bag.failures,
            "label_count_range_over_refits": {t: [int(member_label_counts[:, i].min()), int(member_label_counts[:, i].max())]
                                              for i, t in enumerate(TYPES)},
            "per_type_f1_vs_refits_min": dict(zip(TYPES, map(float, member_type_f1.min(axis=0)))),
            "mapping_margins_over_refits": margins_across(bag.member_profiles),
            "alternatives_not_usable": fits["errors"],
        }
        for name, alt in fits["alts"].items():
            Q = alt.P
            scenarios[name] = Q
            model_rows.append({
                "model": name,
                "refits_kept": len(alt.members),
                "refits_with_pro_forced": alt.relaxed,
                "label_count_range_over_refits": {t: [int(min(np.sum(m.argmax(axis=1) == i) for m in alt.members)),
                                                      int(max(np.sum(m.argmax(axis=1) == i) for m in alt.members))]
                                                  for i, t in enumerate(TYPES)},
                "label_counts": counts(Q.argmax(axis=1), TYPES),
                "label_flips": flips(labels, Q.argmax(axis=1)),
                "action_flips": flips(actions, dec.choose_actions(Q)),
                "label_flip_pairs": pair_counts(labels, Q.argmax(axis=1), TYPES),
                "action_flip_pairs": pair_counts(actions, dec.choose_actions(Q), ACTIONS),
                "agreement_macro_f1": dec.macro_f1(Q.argmax(axis=1), labels),
                "agreement_per_type_f1": dict(zip(TYPES, dec.per_type_f1(Q.argmax(axis=1), labels))),
                "expected_type_counts": {t: float(Q[:, i].sum()) for i, t in enumerate(TYPES)},
            })
        if "practice share as an axis" in fits["alts"]:
            refit_info["practice_spec_comparison"] = spec_comparison(labels, actions, fits["alts"]["practice share as an axis"].P, raw)
    scenarios["model less sure (temperature 2)"] = dec.temper(P, 2.0)
    tiers = action_tiers(vote_action)

    # Every policy scored under every model; regret = cost above the best rule for that model.
    cross = {}
    for s, Q in scenarios.items():
        best = dec.evaluate_policy(Q, dec.choose_actions(Q))["expected_mean_cost"]
        row = {name: dec.evaluate_policy(Q, a)["expected_mean_cost"] for name, a in policies.items()}
        cross[s] = {"best possible": best, **row, "regret of ours": row["expected-cost rule (ours)"] - best}

    examples = pick_examples(ids, P, labels, actions, vote_action, vote_label, axes, raw, log_density)
    results = {
        "posterior_file": str(posterior_path.relative_to(la.ROOT)) if posterior_path.is_relative_to(la.ROOT) else str(posterior_path),
        "n_players": int(len(P)),
        "expected_type_counts": {t: float(P[:, i].sum()) for i, t in enumerate(TYPES)},
        "label_counts": counts(labels, TYPES),
        "label_rule_check": {
            "rule_used": "argmax",
            "best_reweighting": dict(zip(TYPES, map(float, weights))),
            "labels_changed_by_reweighting": flips(labels, weighted_labels),
            "model_implied_macro_f1_argmax": dec.expected_macro_f1(P, labels),
            "model_implied_macro_f1_reweighted": f1_weighted,
            "model_implied_per_type": dec.expected_per_type(P, labels),
            "note": "Model-implied scores assume the posteriors are exactly right: an optimistic upper bound.",
        },
        "label_confidence": label_confidence(P, vote_label),
        "label_profile_original_measures": by_label(labels, raw, PROFILE_MEASURES),
        "held_out_measures_by_label": by_label(labels, raw, HELD_OUT_MEASURES),
        "held_out_discrimination_auc": held_out_discrimination(raw, labels),
        "sprint_extremes": sprint_extremes(raw, labels),
        "practice_evidence": practice_evidence(axes, raw, labels),
        "our_policy": dec.evaluate_policy(P, actions),
        "cost_breakdown": cost_breakdown(dec.evaluate_policy(P, actions)["cost_contribution"]),
        "gifted_and_accused": gifted_and_accused(P, labels, actions, raw),
        "action_drivers": action_drivers(P, labels, actions),
        "policies_under_own_model": {name: dec.evaluate_policy(P, a) for name, a in policies.items()},
        "policies_cross_scored": cross,
        "label_by_action": crosstab(labels, actions),
        "actions_differ_from_label_action": flips(actions, policies["act on label"]),
        "stability": {
            **refit_info,
            "action_tiers": {t: int(np.sum(tiers == t)) for t in ("settled", "leaning", "contested", "unknown")},
            "action_tier_by_action": {a: {t: int(np.sum((tiers == t) & (actions == j))) for t in ("settled", "leaning", "contested")}
                                      for j, a in enumerate(ACTIONS)},
            "action_same_in_every_refit": None if not refit else int(np.sum(vote_action >= 1.0)),
        },
        "model_alternatives": model_rows,
        "sensitivity": sensitivity(P, labels, actions),
        "cheater_tradeoff": cheater_tradeoff(P, labels, actions),
        "value_of_information": value_of_information(P, actions),
        "overlap_and_outliers": overlap_and_outliers(P, labels, actions, log_density),
        "skilled_players": skilled_players(ids, axes, raw, P, labels, actions, vote_action),
        "reconsider": reconsider_counts(P, labels, raw),
        "doubt_pairs": {
            f"{a} vs {b} (both above 0.2)": int(np.sum(np.minimum(P[:, TYPES.index(a)], P[:, TYPES.index(b)]) > 0.2))
            for a, b in [("normie", "pro"), ("normie", "cheater"), ("normie", "griefer"), ("pro", "cheater"), ("pro", "griefer"), ("cheater", "griefer")]
        },
        "switch_points": {f"{a} vs {b}": [(float(s.low), float(s.high), s.action) for s in dec.pairwise_policy(a, b)]
                          for a, b in [("normie", "pro"), ("pro", "cheater"), ("normie", "cheater"), ("normie", "griefer"),
                                       ("pro", "griefer"), ("cheater", "griefer")]},
        "examples": examples,
        "checks": trap_checks(P, labels, raw),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "q5_decisions.json").write_text(json.dumps(pp.rounded(results), indent=2, default=str))
    write_actions(output_dir / "q5_actions.csv", ids, P, labels, actions, vote_label, vote_action, tiers)
    (output_dir / "q5_report_tables.md").write_text(report_tables(examples, structure))
    shown = [e for e in examples if e["n"] in REPORT_EXAMPLES]
    if len(shown) != len(REPORT_EXAMPLES):  # a renumbered example list would silently mislabel the figures
        raise ValueError(f"report examples {REPORT_EXAMPLES} not all found; got {[e['n'] for e in shown]}")
    figure_type_map(labels, axes, raw, shown, figure_dir / "q5_decisions_type_map.png")
    figure_decision_rule(labels, actions, shown, figure_dir / "q5_decisions_rule.png")
    print_summary(results)


def print_summary(r: dict) -> None:
    f = lambda x: f"{x:.3f}"
    print(f"Posteriors: {r['posterior_file']}  ({r['n_players']:,} players)")
    print("Labels: " + ", ".join(f"{t} {n:,}" for t, n in r["label_counts"].items())
          + " | expected: " + ", ".join(f"{t} {v:,.0f}" for t, v in r["expected_type_counts"].items()))
    lc = r["label_rule_check"]
    print(f"Label reweighting check: changes {lc['labels_changed_by_reweighting']} labels, model-implied F1 "
          f"{f(lc['model_implied_macro_f1_argmax'])} -> {f(lc['model_implied_macro_f1_reweighted'])}")
    print("Model-implied per type: " + "; ".join(f"{t} P {v['precision']:.2f} R {v['recall']:.2f} F1 {v['f1']:.2f}"
                                                 for t, v in lc["model_implied_per_type"].items()))
    print(f"Label confidence: {r['label_confidence']}")
    o = r["our_policy"]
    print("Our actions: " + ", ".join(f"{a} {o['n_' + a]}" for a in ACTIONS) + f"; expected cost {f(o['expected_mean_cost'])}")
    print(f"Action drivers: {r['action_drivers']}")
    print("Where the expected cost comes from (points per player, true type x action):")
    for t, row in o["cost_contribution"].items():
        print(f"  {t:<8} " + "  ".join(f"{a[:4]} {v:.3f}" for a, v in row.items()))
    print("Policies cross-scored (expected cost per player):")
    names = list(next(iter(r["policies_cross_scored"].values())))
    print(f"  {'model':<34}" + "".join(f"{n[:16]:>18}" for n in names))
    for s, row in r["policies_cross_scored"].items():
        print(f"  {s:<34}" + "".join(f"{row[n]:>18.3f}" for n in names))
    st = r["stability"]
    print(f"Stability: {st.get('refits_kept')} refits kept, failed {len(st.get('refits_failed', []))}; tiers {st['action_tiers']}; "
          f"same action in every refit {st['action_same_in_every_refit']}")
    for msg in st.get("refits_failed", []):
        print(f"  failed: {msg[:160]}")
    print(f"  label count range over refits: {st.get('label_count_range_over_refits')}")
    print(f"  per-type F1 vs refits (min): {st.get('per_type_f1_vs_refits_min')}")
    print(f"  mapping margins over refits: {st.get('mapping_margins_over_refits')}")
    if st.get("alternatives_not_usable"):
        print(f"  alternatives not usable: {list(st['alternatives_not_usable'])}")
    for m in r["model_alternatives"]:
        print(f"  model {m['model']:<28} kept {m['refits_kept']:>2} labels {m['label_counts']} label flips {m['label_flips']:>4} "
              f"action flips {m['action_flips']:>4} per-type F1 { {k: round(v, 2) for k, v in m['agreement_per_type_f1'].items()} }")
    if "practice_spec_comparison" in st:
        print("  practice-spec comparison:")
        for g, v in st["practice_spec_comparison"]["groups"].items():
            print(f"    {g:<38} {v}")
    print("Sensitivity (actions flipped, regret):")
    for s in r["sensitivity"]:
        print(f"  {s['scenario']:<44} flips {s['action_flips']:>5}  warn {s['n_warn_after']:>4} term {s['n_terminate_after']:>4}  "
              f"regret {s['regret']:.4f} keep-cost {s['expected_cost_keep_actions']:.3f} expected cheaters {s['expected_type_counts_after']['cheater']:.0f}")
    ct = r["cheater_tradeoff"]
    print("Cheater trade-off (expected players; cost under spec / zero-tolerance table):")
    for row in ct["rows"]:
        print(f"  {row['policy']:<36} missed {row['expected_cheaters_missed']:6.1f} pros W/T {row['expected_pros_warned']:5.1f}/"
              f"{row['expected_pros_terminated']:4.1f} normies W/T {row['expected_normies_warned']:6.1f}/{row['expected_normies_terminated']:5.1f} "
              f"cost {row['expected_mean_cost_spec_table']:.3f}/{row['expected_mean_cost_zero_tolerance_table']:.3f}")
    print(f"Value of information: {r['value_of_information']}")
    print(f"Overlap and outliers: {r['overlap_and_outliers']}")
    sk = r["skilled_players"]
    print(f"Skilled players: {sk['skilled_players']} by label {sk['skilled_by_label']} by action {sk['skilled_by_action']}; "
          f"rough {sk['skilled_rough_players']} -> {sk['skilled_rough_by_action']}; blockers riders tolerate "
          f"{sk['skilled_blockers_riders_stay']} labels {sk['skilled_blockers_by_label']} actions {sk['skilled_blockers_by_action']} "
          f"median top P {sk['skilled_blockers_median_top_p']}")
    for p in sk["skilled_sanctioned"]:
        print(f"    {p['player_id']} {p['label']:<8} {p['action']:<9} agree {p['action_agreement']} pg {p['p_griefer']:.2f} pc {p['p_cheater']:.2f} "
              f"contact x{p['contact_per_encounter_x_typical']:.1f} blocked x{p['blocked_per_lobby_x_typical']:.1f} "
              f"exits x{p['voluntary_exit_per_encounter_x_typical']:.1f} win {p['win_rate']:.2f}")
    print(f"Held-out AUC: { {k: round(v, 3) for k, v in r['held_out_discrimination_auc'].items()} }")
    print(f"Sprint extremes: {r['sprint_extremes']}")
    print(f"Practice evidence: { {k: round(v, 3) for k, v in r['practice_evidence'].items()} }")
    print(f"Cost breakdown: {r['cost_breakdown']}")
    print(f"Gifted and accused: {r['gifted_and_accused']}")
    print("Profile (medians, original measures):   " + " ".join(r["label_profile_original_measures"]))
    for m in PROFILE_MEASURES:
        print(f"  {m:<30}" + "".join(f"{r['label_profile_original_measures'][g][m]:>10.3f}" for g in r["label_profile_original_measures"]))
    print("Held-out measures (medians):")
    for m in HELD_OUT_MEASURES:
        print(f"  {m:<30}" + "".join(f"{r['held_out_measures_by_label'][g][m]:>10.3f}" for g in r["held_out_measures_by_label"]))
    print(f"Reconsider: {r['reconsider']}")
    print(f"Doubt pairs: {r['doubt_pairs']}")
    c = r["checks"]
    print("Reports/encounter (mean): " + ", ".join(f"{t} {v:.4f}" for t, v in c["reports_per_encounter_mean_by_label"].items()))
    print("Bakery/hour (median): " + ", ".join(f"{t} {v:.3f}" for t, v in c["bakery_per_hour_median_by_label"].items()))
    for d in c["latency_deciles"]:
        print(f"  latency decile {d['decile']:>2} {d['median_latency_ms']:>6.1f} ms  disconnect share {d['disconnect_share_of_exits']:.3f}  "
              f"griefer {d['share_labelled_griefer']:.3f}  mean P(cheater) {d['mean_p_cheater']:.3f}")
    print("Examples:")
    for e in r["examples"]:
        probs = " ".join(f"{t[:4]} {e['p_' + t]:.2f}" for t in TYPES)
        print(f"  {e['n']:>2}. {e['case']:<30} {e['player_id']} -> {e['label']:<8} {e['action']:<9} agree L {e['label_agreement']} "
              f"A {e['action_agreement']} gap {e['cost_gap_to_next_action']:.2f} dens% {e['density_percentile']} [{probs}]")


if __name__ == "__main__":
    main()
