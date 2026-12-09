"""Question 5 decisions: every number, table and figure for the decisions page.

Reads a posterior file (player_id, p_normie, p_pro, p_cheater, p_griefer), then:

1. labels each player (most likely type; a macro-F1 reweighting is checked, not used)
   and chooses an action (lowest expected cost);
2. breaks the expected cost down by (true type, action) to show where it comes from;
3. scores our actions and simpler policies under *other* plausible models (neighbouring
   mixtures, a bootstrap average, a less confident model), because scoring a policy under
   the model that chose it is circular;
4. measures how stable each player's action is across 20 bootstrap refits and the
   neighbouring models, and turns that into a confidence tier;
5. checks the types against league measures the model never saw;
6. stress-tests the survey claim that only 0.2% of players cheat;
7. picks example players and runs the checks behind what we chose to ignore
   (complaints, latency, bakery visits);
8. writes output/q5_decisions.json, output/q5_actions.csv and figures/q5_decisions_*.png.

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
import numpy as np

import decisions as dec
import league_axes as la
import provisional_posteriors as pp

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "output"
FIGURES = HERE / "figures"

TYPES, ACTIONS = dec.TYPES, dec.ACTIONS
# Two palettes that share no colour, so no reader links "cheater" to "terminate".
TYPE_COLORS = {"normie": "#a6a6a6", "pro": "#1f77b4", "cheater": "#9467bd", "griefer": "#8c564b"}
ACTION_COLORS = {"encourage": "#2ca02c", "retain": "#17becf", "warn": "#ff7f0e", "terminate": "#d62728"}

N_BOOTSTRAP = 20
SETTLED_MIN = 0.90  # share of refits that must give the same action for it to be "settled"
LEANING_MIN = 0.60
SURVEY_CHEATER_SHARE = 0.002  # spec p.5: 99.8% of survey respondents said they never cheated

# What-if, not the spec's table: a studio that treats cheating as harshly as griefing, so a
# cheater's row copies the griefer's (terminate 0, warn 10, encourage 24, retain 30). Readers
# who weigh fair races more than MetalMoon's own numbers do can see what that would change.
ZERO_TOLERANCE_COSTS = dec.COSTS.copy()
ZERO_TOLERANCE_COSTS[TYPES.index("cheater")] = dec.COSTS[TYPES.index("griefer")]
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
        # Never used to fit the model: available to check it.
        "win_rate": data["wins"] / data["races_finished"],
        "podium_rate": data["podiums"] / data["races_finished"],
        "km_per_moving_hour": data["riding_km"] / data["moving_hours"],
        "reports_per_encounter": data["reports_received"] / enc,
        "repeat_invites_per_encounter": data["repeat_invites"] / enc,
        "bakery_per_hour": data["bakery_visits"] / data["hours_played"],
    }


# Measures shown to explain the mapping (they define or describe the types) ...
PROFILE_MEASURES = (
    "slalom_score", "navigation_score", "clean_laps", "braking_error_cm", "median_sprint_s", "best_sprint_s",
    "sprint_iqr_s", "practice_share", "hours_played", "contact_per_encounter", "blocked_per_lobby",
    "voluntary_exit_per_encounter", "commendations_per_encounter",
)
# ... and measures the mixture never saw, used as an outside check.
HELD_OUT_MEASURES = ("win_rate", "podium_rate", "km_per_moving_hour", "reports_per_encounter", "repeat_invites_per_encounter")


def by_label(labels: np.ndarray, raw: dict, names: tuple[str, ...]) -> dict[str, dict[str, float]]:
    out = {"all players": {m: float(np.nanmedian(raw[m])) for m in names}}
    for i, t in enumerate(TYPES):
        out[t] = {m: float(np.nanmedian(raw[m][labels == i])) for m in names}
    return out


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


def complaints_policy(raw: dict[str, np.ndarray]) -> np.ndarray:
    """Illustrative only: act on complaints alone (warn top 5% by reports/encounter, terminate top 1%).

    The cutoffs are arbitrary, so we never present this as a serious alternative; it shows
    the direction of the damage when allegations are taken as evidence.
    """
    r = raw["reports_per_encounter"]
    warn_cut, term_cut = np.quantile(r, [0.95, 0.99])
    actions = np.full(len(r), ACTIONS.index("encourage"))
    actions[r >= warn_cut] = ACTIONS.index("warn")
    actions[r >= term_cut] = ACTIONS.index("terminate")
    return actions


# ------------------------------------------------------------------------ refits


def refit_models(data: dict, axes: dict, chosen_k: int) -> tuple[dict[str, np.ndarray], list[np.ndarray], int]:
    """Posteriors from neighbouring models and from bootstrap refits of the chosen model.

    Bootstrap: refit the mixture on a resample of players (with replacement), then score
    every player. If the same player keeps getting the same action, the data, not the luck
    of one fit, supports it. A refit whose components miss a type cannot produce four
    probabilities; we count it and fail if that happens often.
    """
    Z = la.axes_matrix(axes)
    alts = {f"k={k}": pp.fit_types(Z, data, axes, k)[0] for k in (chosen_k - 1, chosen_k + 1)}
    alts[f"k={chosen_k}, seed {pp.SEED + 1}"] = pp.fit_types(Z, data, axes, chosen_k, seed=pp.SEED + 1)[0]

    rng = np.random.default_rng(pp.SEED)
    boots, failed = [], 0
    for b in range(N_BOOTSTRAP):
        rows = rng.integers(0, len(Z), size=len(Z))
        try:
            boots.append(pp.fit_types(Z, data, axes, chosen_k, seed=pp.SEED + 100 + b, fit_rows=rows)[0])
        except RuntimeError as err:
            failed += 1
            print(f"  bootstrap {b}: {err}", file=sys.stderr)
    if failed > N_BOOTSTRAP // 4:
        raise RuntimeError(f"{failed}/{N_BOOTSTRAP} bootstrap refits lost a type; the structure is not stable enough to report.")
    return alts, boots, failed


def stability(actions: np.ndarray, labels: np.ndarray, refits: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Share of refits that give each player the same action / the same label as ours."""
    same_action = np.mean([dec.choose_actions(Q) == actions for Q in refits], axis=0)
    same_label = np.mean([Q.argmax(axis=1) == labels for Q in refits], axis=0)
    return same_action, same_label


def action_tiers(same_action: np.ndarray) -> np.ndarray:
    return np.where(same_action >= SETTLED_MIN, "settled", np.where(same_action >= LEANING_MIN, "leaning", "contested"))


# ------------------------------------------------------------------------ analyses


def sensitivity(P: np.ndarray, labels: np.ndarray, actions: np.ndarray) -> list[dict]:
    """How many labels and actions change, and what it costs to ignore the change (regret).

    Regret = expected cost of keeping today's actions minus the best achievable, both
    under the scenario's probabilities. Small regret means the decisions are robust even
    if the scenario is true.
    """
    cheater = TYPES.index("cheater")
    survey_factor = SURVEY_CHEATER_SHARE / P[:, cheater].mean()
    scenarios = [(f"{t} {f:g}x as common", dec.reweight_priors(P, {t: f})) for t in ("pro", "cheater", "griefer") for f in (0.5, 2.0)]
    scenarios.append((f"cheaters only {SURVEY_CHEATER_SHARE:.1%} (survey), {1 / survey_factor:.0f}x rarer", dec.reweight_priors(P, {"cheater": survey_factor})))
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
            "n_warn_after": int(np.sum(new_actions == ACTIONS.index("warn"))),
            "n_terminate_after": int(np.sum(new_actions == ACTIONS.index("terminate"))),
            "expected_cost_keep_actions": keep,
            "regret": keep - best,
        })
    return rows


def cheater_tradeoff(P: np.ndarray, labels: np.ndarray, actions: np.ndarray) -> dict:
    """Missed cheaters versus innocent players punished, for stricter alternatives to our rule.

    Two levers are kept apart on purpose. Lowering the warning bar catches more cheaters
    (fewer false negatives) at the price of warning more pros and normies. Terminating
    instead of warning changes only how hard the same players are punished, so it should
    catch almost no extra cheaters. The zero-tolerance row re-solves the Bayes rule under
    ZERO_TOLERANCE_COSTS. Every row is scored under both tables, so the reader sees what
    each policy costs by MetalMoon's numbers and by the stricter ones.

    Counts are expectations under our own posteriors (no true types exist), so they
    illustrate the trade-off rather than measure it.
    """
    cheater = TYPES.index("cheater")
    warn, term = ACTIONS.index("warn"), ACTIONS.index("terminate")
    sanctioned = np.isin(actions, [warn, term])

    policies = {"expected-cost rule (ours)": actions}
    for cutoff in WARN_CUTOFFS:
        stricter = actions.copy()
        stricter[~sanctioned & (P[:, cheater] >= cutoff)] = warn
        policies[f"also warn if P(cheater) >= {cutoff:g}"] = stricter
    terminate_cheaters = actions.copy()
    terminate_cheaters[labels == cheater] = term
    policies["terminate every labelled cheater"] = terminate_cheaters
    policies["zero-tolerance table (Bayes rule)"] = dec.choose_actions(P, ZERO_TOLERANCE_COSTS)

    rows = []
    for name, a in policies.items():
        spec = dec.evaluate_policy(P, a)
        counts = spec["expected_counts"]
        rows.append({
            "policy": name,
            "expected_cheaters_missed": spec["expected_cheaters_unwarned"],
            "expected_cheaters_sanctioned": counts["cheater"]["warn"] + counts["cheater"]["terminate"],
            "expected_pros_warned": counts["pro"]["warn"],
            "expected_pros_terminated": counts["pro"]["terminate"],
            "expected_normies_warned": counts["normie"]["warn"],
            "expected_normies_terminated": counts["normie"]["terminate"],
            "n_warn": spec["n_warn"],
            "n_terminate": spec["n_terminate"],
            "expected_mean_cost_spec_table": spec["expected_mean_cost"],
            "expected_mean_cost_zero_tolerance_table": dec.evaluate_policy(P, a, ZERO_TOLERANCE_COSTS)["expected_mean_cost"],
        })

    # Where the cheaters our rule leaves alone sit: thinly spread mass cannot be caught
    # without warning many innocent players.
    bands = []
    for low, high in [(0.0, 0.1), (0.1, 0.3), (0.3, 1.0)]:
        in_band = ~sanctioned & (P[:, cheater] >= low) & (P[:, cheater] < high)
        bands.append({"p_cheater_from": low, "p_cheater_to": high, "players": int(in_band.sum()),
                      "expected_cheaters": float(P[in_band, cheater].sum())})

    zero_tol = policies["zero-tolerance table (Bayes rule)"]
    return {
        "rows": rows,
        "missed_cheaters_by_probability": bands,
        "zero_tolerance_cheater_costs": dict(zip(ACTIONS, map(float, ZERO_TOLERANCE_COSTS[cheater]))),
        "zero_tolerance_labelled_cheaters_by_action": {
            act: int(np.sum((labels == cheater) & (zero_tol == j))) for j, act in enumerate(ACTIONS)},
        "zero_tolerance_switch_points": {
            f"{x} vs cheater": [(float(s.low), float(s.high), s.action) for s in dec.pairwise_policy(x, "cheater", ZERO_TOLERANCE_COSTS)]
            for x in ("pro", "normie")},
    }


def reconsider_counts(P: np.ndarray, labels: np.ndarray, raw: dict) -> dict:
    """How many labelled players already show the evidence that would overturn their label."""
    pro, cheater, griefer = (TYPES.index(t) for t in ("pro", "cheater", "griefer"))
    pro_iqr = np.median(raw["sprint_iqr_s"][labels == pro])
    pro_share = np.median(raw["practice_share"][labels == pro])
    cheat = labels == cheater
    pro_like = cheat & (raw["sprint_iqr_s"] <= pro_iqr) & (raw["practice_share"] >= pro_share)
    grief = labels == griefer
    laggy = grief & (raw["disconnect_share_of_exits"] > 0.5)
    return {
        "cheaters_with_pro_consistency_and_practice": int(pro_like.sum()),
        "cheaters_total": int(cheat.sum()),
        "pro_median_sprint_iqr_s": float(pro_iqr),
        "pro_median_practice_share": float(pro_share),
        "griefers_whose_exits_are_mostly_disconnects": int(laggy.sum()),
        "griefers_total": int(grief.sum()),
    }


def pick_examples(ids, P, labels, actions, same_action, axes, raw) -> list[dict]:
    """Clear and ambiguous player per type, plus the cases the spec hints at.

    Clear examples avoid the top latency decile so a reader cannot blame a bad connection.
    """
    p_label = P[np.arange(len(P)), labels]
    feats = la.axes_matrix(axes)
    calm_net = raw["latency_ms"] < np.quantile(raw["latency_ms"], 0.9)
    picks: list[tuple[str, int]] = []
    for i, t in enumerate(TYPES):
        members = labels == i
        sure = members & (p_label >= 0.99) & (same_action >= 1.0) & calm_net
        if sure.any():
            centre = np.median(feats[sure], axis=0)  # most typical sure member
            picks.append((f"clear {t}", int(np.flatnonzero(sure)[np.argmin(np.linalg.norm(feats[sure] - centre, axis=1))])))
        unsure = np.flatnonzero(members & (p_label < 0.65))
        if unsure.size:
            picks.append((f"ambiguous {t}", int(unsure[np.argmin(np.abs(p_label[unsure] - 0.5))])))

    pro, normie, cheater = (TYPES.index(t) for t in ("pro", "normie", "cheater"))
    # The televised-final case: torn between pro and cheater, little else in play.
    pc = P[:, cheater] / (P[:, cheater] + P[:, pro] + 1e-12)
    torn = np.flatnonzero((P[:, cheater] + P[:, pro] > 0.8) & (pc > 0.5) & (pc < 0.7))
    if torn.size:
        picks.append(("pro or cheater? (hedge zone)", int(torn[np.argmin(np.abs(pc[torn] - 0.6))])))
    # "A particularly gifted player may look suspicious": a confident pro, many wins and complaints.
    gifted = np.flatnonzero((labels == pro) & (P[:, pro] >= 0.9) & (raw["win_rate"] >= np.quantile(raw["win_rate"], 0.95)))
    if gifted.size:
        picks.append(("gifted pro with complaints", int(gifted[np.argmax(raw["reports_per_encounter"][gifted])])))
    # A normie on a bad connection: many riders leave, but mostly through disconnects.
    laggy = np.flatnonzero((labels == normie) & (raw["latency_ms"] >= np.quantile(raw["latency_ms"], 0.9)))
    if laggy.size:
        picks.append(("laggy normie, many exits", int(laggy[np.argmax(raw["early_exit_per_encounter"][laggy])])))

    examples = []
    for n, (case, idx) in enumerate(picks, start=1):
        row = {"n": n, "case": case, "player_id": str(ids[idx]), "row": idx, "label": TYPES[labels[idx]],
               "action": ACTIONS[actions[idx]], "action_agreement": float(same_action[idx])}
        row.update({f"p_{t}": float(P[idx, i]) for i, t in enumerate(TYPES)})
        row.update({k: float(v[idx]) for k, v in raw.items()})
        examples.append(row)
    return examples


def trap_checks(P: np.ndarray, labels: np.ndarray, raw: dict[str, np.ndarray]) -> dict:
    """Evidence for what we chose not to use."""
    lat = raw["latency_ms"]
    decile = np.clip(np.searchsorted(np.quantile(lat, np.linspace(0, 1, 11)), lat, side="right") - 1, 0, 9)
    griefer, cheater = TYPES.index("griefer"), TYPES.index("cheater")
    latency_rows = [
        {
            "decile": d + 1,
            "median_latency_ms": float(np.median(lat[decile == d])),
            "disconnect_share_of_exits": float(np.nanmean(raw["disconnect_share_of_exits"][decile == d])),
            "early_exit_per_encounter": float(np.median(raw["early_exit_per_encounter"][decile == d])),
            "reports_per_encounter_mean": float(np.mean(raw["reports_per_encounter"][decile == d])),
            "share_labelled_griefer": float(np.mean(labels[decile == d] == griefer)),
            "mean_p_cheater": float(np.mean(P[decile == d, cheater])),
        }
        for d in range(10)
    ]
    return {
        "reports_per_encounter_mean_by_label": {t: float(raw["reports_per_encounter"][labels == i].mean()) for i, t in enumerate(TYPES)},
        "bakery_per_hour_median_by_label": {t: float(np.median(raw["bakery_per_hour"][labels == i])) for i, t in enumerate(TYPES)},
        "latency_deciles": latency_rows,
    }


# ------------------------------------------------------------------------- figures


def _example_key(examples: list[dict]) -> str:
    return "Numbered players: " + "  ".join(f"{e['n']} {e['case']}" for e in examples)


def figure_type_map(labels, axes, raw, examples, path: Path) -> None:
    """Where each type sits: skill vs speed (cheaters, pros) and the two griefing styles."""
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.9))
    griefer = labels == TYPES.index("griefer")
    for t in ("normie", "pro", "cheater", "griefer"):  # rare types drawn last, on top
        m = labels == TYPES.index(t)
        ax[0].scatter(axes["technique"][m], -raw["median_sprint_s"][m], s=3, alpha=0.5, c=TYPE_COLORS[t], label=f"{t} ({m.sum():,})")
    for m, colour, name in [(~griefer, TYPE_COLORS["normie"], "everyone else"), (griefer, TYPE_COLORS["griefer"], "griefer")]:
        ax[1].scatter(raw["contact_per_encounter"][m], raw["blocked_per_lobby"][m], s=3, alpha=0.5, c=colour, label=name)

    ax[0].set(xlabel="Technique (slalom, navigation, braking, clean laps; z-score)", ylabel="Median sprint time (s, faster up)",
              title="Cheaters are fast for their technique")
    ticks = ax[0].get_yticks()
    ax[0].set_yticks(ticks, [f"{-t:.0f}" for t in ticks])
    # Square-root axes keep the crowded corner readable without hiding zeros (log would).
    for setter in (ax[1].set_xscale, ax[1].set_yscale):
        setter("function", functions=(np.sqrt, np.square))
    ax[1].set(xlabel="Contact events per encounter (square-root scale)", ylabel="Blocked deliveries per lobby (square-root scale)",
              title="Griefers ram or block")
    ax[1].set_xticks([0, 0.1, 0.5, 1, 2, 4, 6], ["0", "0.1", "0.5", "1", "2", "4", "6"])
    ax[1].set_yticks([0, 0.2, 1, 2, 5, 10, 20], ["0", "0.2", "1", "2", "5", "10", "20"])

    for e in examples:
        i = e["row"]
        offset = (4, 4) if e["n"] % 2 else (-10, -10)  # alternate sides so neighbours don't collide
        ax[0].annotate(str(e["n"]), (axes["technique"][i], -raw["median_sprint_s"][i]), fontsize=8, weight="bold",
                       xytext=offset, textcoords="offset points")
        if "griefer" in e["case"] or "laggy" in e["case"]:  # griefing is only visible on the right
            ax[1].annotate(str(e["n"]), (raw["contact_per_encounter"][i], raw["blocked_per_lobby"][i]), fontsize=8,
                           weight="bold", xytext=(3, 3), textcoords="offset points")
    ax[0].legend(markerscale=4, fontsize=8, loc="lower right")
    ax[1].legend(markerscale=4, fontsize=8, loc="upper right")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, 0.01, _example_key(examples), fontsize=7, wrap=True)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=300)
    plt.close(fig)


def figure_cost_lines(path: Path) -> None:
    """Expected cost of each action as doubt shifts between two types."""
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    q = np.linspace(0, 1, 401)
    for a_ax, (ta, tb) in zip(ax, [("pro", "cheater"), ("normie", "griefer")]):
        ia, ib = TYPES.index(ta), TYPES.index(tb)
        for j, act in enumerate(ACTIONS):
            a_ax.plot(q, (1 - q) * dec.COSTS[ia, j] + q * dec.COSTS[ib, j], color=ACTION_COLORS[act], label=act)
        for s in dec.pairwise_policy(ta, tb):
            a_ax.axvspan(float(s.low), float(s.high), color=ACTION_COLORS[s.action], alpha=0.10)
            a_ax.text((float(s.low) + float(s.high)) / 2, 0.97, s.action, transform=a_ax.get_xaxis_transform(),
                      ha="center", va="top", fontsize=8, color=ACTION_COLORS[s.action])
        a_ax.set(xlabel=f"P({tb}) when the player is either {ta} or {tb}", ylabel="Expected cost (points)",
                 title=f"{ta.capitalize()} or {tb}?", ylim=(0, 32 if tb == "griefer" else 22))
        a_ax.spines[["top", "right"]].set_visible(False)
    ax[0].text(0.99, 0.80, "terminate: 100 -> 20,\nmostly off the chart", transform=ax[0].transAxes, ha="right",
               fontsize=8, color=ACTION_COLORS["terminate"])
    handles, names = ax[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------- main


def write_actions(path: Path, ids, P, labels, actions, same_action, tiers) -> None:
    exp = dec.expected_costs(P)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["player_id", "label", "action", "action_agreement", "action_tier"] + [f"p_{t}" for t in TYPES] + ["expected_cost"])
        for i, pid in enumerate(ids):
            w.writerow([pid, TYPES[labels[i]], ACTIONS[actions[i]], f"{same_action[i]:.2f}", tiers[i]]
                       + [f"{x:.4f}" for x in P[i]] + [f"{exp[i, actions[i]]:.4f}"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--posteriors", type=Path, default=pp.POSTERIOR_FILE)
    parser.add_argument("--skip-refits", action="store_true", help="skip refitting alternative mixtures (faster)")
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
    refit = not args.skip_refits and posterior_path == pp.POSTERIOR_FILE.resolve()
    if not refit:
        print("Note: no refits (other posterior file or --skip-refits); stability and cross-model scores omitted.", file=sys.stderr)
    scenarios: dict[str, np.ndarray] = {"chosen model": P}
    model_rows, agreement_f1, same_action, same_label, boot_failed = [], {}, np.ones(len(P)), np.ones(len(P)), 0
    if refit:
        chosen_k = json.loads((OUTPUT / "q5_structure_provisional.json").read_text())["chosen_k"]
        alts, boots, boot_failed = refit_models(data, axes, chosen_k)
        scenarios.update(alts)
        scenarios[f"bootstrap average ({len(boots)} refits)"] = np.mean(boots, axis=0)
        same_action, same_label = stability(actions, labels, boots + list(alts.values()))
        for name, Q in alts.items():
            model_rows.append({
                "model": name,
                "label_flips": flips(labels, Q.argmax(axis=1)),
                "action_flips": flips(actions, dec.choose_actions(Q)),
                "label_flip_pairs": pair_counts(labels, Q.argmax(axis=1), TYPES),
                "action_flip_pairs": pair_counts(actions, dec.choose_actions(Q), ACTIONS),
                "expected_type_counts": {t: float(Q[:, i].sum()) for i, t in enumerate(TYPES)},
            })
            agreement_f1[name] = dec.macro_f1(Q.argmax(axis=1), labels)
        agreement_f1["bootstrap mean"] = float(np.mean([dec.macro_f1(Q.argmax(axis=1), labels) for Q in boots]))
    scenarios["model less sure (temperature 2)"] = dec.temper(P, 2.0)
    tiers = action_tiers(same_action)

    # Every policy scored under every scenario: the fair comparison is off the diagonal.
    cross = {s: {name: dec.evaluate_policy(Q, a)["expected_mean_cost"] for name, a in policies.items()} | {
        "best possible under this scenario": dec.evaluate_policy(Q, dec.choose_actions(Q))["expected_mean_cost"]}
        for s, Q in scenarios.items()}

    examples = pick_examples(ids, P, labels, actions, same_action, axes, raw)
    ours = dec.evaluate_policy(P, actions)
    results = {
        "posterior_file": str(posterior_path.relative_to(la.ROOT)) if posterior_path.is_relative_to(la.ROOT) else str(posterior_path),
        "n_players": int(len(P)),
        "expected_type_counts": {t: float(P[:, i].sum()) for i, t in enumerate(TYPES)},
        "label_counts": {t: int(np.sum(labels == i)) for i, t in enumerate(TYPES)},
        "label_rule_check": {
            "rule_used": "argmax",
            "best_reweighting": dict(zip(TYPES, map(float, weights))),
            "labels_changed_by_reweighting": flips(labels, weighted_labels),
            "model_implied_macro_f1_argmax": dec.expected_macro_f1(P, labels),
            "model_implied_macro_f1_reweighted": f1_weighted,
            "note": "Model-implied F1 assumes the posteriors are exactly right: an optimistic upper bound.",
        },
        "label_agreement_macro_f1": agreement_f1,
        "label_profile_original_measures": by_label(labels, raw, PROFILE_MEASURES),
        "held_out_measures_by_label": by_label(labels, raw, HELD_OUT_MEASURES),
        "our_policy": ours,
        "policies_under_own_model": {name: dec.evaluate_policy(P, a) for name, a in policies.items()},
        "policies_cross_scored": cross,
        "label_by_action": crosstab(labels, actions),
        "actions_differ_from_label_action": flips(actions, policies["act on label"]),
        "stability": {
            "refits": N_BOOTSTRAP - boot_failed + len(model_rows) if refit else 0,
            "bootstrap_failed": boot_failed,
            "action_tiers": {t: int(np.sum(tiers == t)) for t in ("settled", "leaning", "contested")},
            "action_tier_by_action": {a: {t: int(np.sum((tiers == t) & (actions == j))) for t in ("settled", "leaning", "contested")}
                                      for j, a in enumerate(ACTIONS)},
            "label_same_in_all_refits": int(np.sum(same_label >= 1.0)),
            "labels_with_probability_at_least_0.9": int(np.sum(P.max(axis=1) >= 0.9)),
        },
        "sensitivity": sensitivity(P, labels, actions),
        "cheater_tradeoff": cheater_tradeoff(P, labels, actions),
        "model_alternatives": model_rows,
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

    OUTPUT.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    (OUTPUT / "q5_decisions.json").write_text(json.dumps(results, indent=2, default=str))
    write_actions(OUTPUT / "q5_actions.csv", ids, P, labels, actions, same_action, tiers)
    figure_type_map(labels, axes, raw, examples, FIGURES / "q5_decisions_type_map.png")
    figure_cost_lines(FIGURES / "q5_decisions_cost_lines.png")
    print_summary(results)


def print_summary(r: dict) -> None:
    f = lambda x: f"{x:.3f}"
    print(f"Posteriors: {r['posterior_file']}  ({r['n_players']:,} players)")
    print("Labels: " + ", ".join(f"{t} {n:,}" for t, n in r["label_counts"].items()))
    lc = r["label_rule_check"]
    print(f"Label reweighting check: changes {lc['labels_changed_by_reweighting']} labels, model-implied F1 "
          f"{f(lc['model_implied_macro_f1_argmax'])} -> {f(lc['model_implied_macro_f1_reweighted'])}")
    print("Label agreement macro F1 vs refits: " + ", ".join(f"{k} {f(v)}" for k, v in r["label_agreement_macro_f1"].items()))
    o = r["our_policy"]
    print(f"Our actions: " + ", ".join(f"{a} {o['n_' + a]}" for a in ACTIONS) + f"; expected cost {f(o['expected_mean_cost'])}")
    print("Where the expected cost comes from (points per player, true type x action):")
    for t, row in o["cost_contribution"].items():
        print(f"  {t:<8} " + "  ".join(f"{a[:4]} {v:.3f}" for a, v in row.items()))
    print("Expected players (true type x action):")
    for t, row in o["expected_counts"].items():
        print(f"  {t:<8} " + "  ".join(f"{a[:4]} {v:7.1f}" for a, v in row.items()))
    print("Policies cross-scored (expected cost per player):")
    names = list(next(iter(r["policies_cross_scored"].values())))
    print(f"  {'scenario':<34}" + "".join(f"{n[:18]:>20}" for n in names))
    for s, row in r["policies_cross_scored"].items():
        print(f"  {s:<34}" + "".join(f"{row[n]:>20.3f}" for n in names))
    st = r["stability"]
    print(f"Stability over {st['refits']} refits (bootstrap failed {st['bootstrap_failed']}): {st['action_tiers']}, "
          f"labels identical in all refits {st['label_same_in_all_refits']}")
    print(f"  by action: {st['action_tier_by_action']}")
    print("Sensitivity (actions flipped, regret):")
    for s in r["sensitivity"]:
        print(f"  {s['scenario']:<44} flips {s['action_flips']:>5}  warn {s['n_warn_after']:>4} term {s['n_terminate_after']:>4}  "
              f"regret {s['regret']:.4f}  {dict(list(s['action_flip_pairs'].items())[:3])}")
    for m in r["model_alternatives"]:
        print(f"  model {m['model']:<20} label flips {m['label_flips']:>4} {dict(list(m['label_flip_pairs'].items())[:3])}")
    ct = r["cheater_tradeoff"]
    print("Cheater trade-off (expected players; cost per player under spec / zero-tolerance table):")
    print(f"  {'policy':<36}{'missed':>8}{'caught':>8}{'pro W':>7}{'pro T':>7}{'nor W':>7}{'nor T':>7}{'warn':>6}{'term':>6}{'spec':>7}{'zero':>7}")
    for row in ct["rows"]:
        print(f"  {row['policy']:<36}{row['expected_cheaters_missed']:>8.1f}{row['expected_cheaters_sanctioned']:>8.1f}"
              f"{row['expected_pros_warned']:>7.1f}{row['expected_pros_terminated']:>7.1f}{row['expected_normies_warned']:>7.1f}"
              f"{row['expected_normies_terminated']:>7.1f}{row['n_warn']:>6}{row['n_terminate']:>6}"
              f"{row['expected_mean_cost_spec_table']:>7.3f}{row['expected_mean_cost_zero_tolerance_table']:>7.3f}")
    print("  missed cheaters by P(cheater): " + "; ".join(
        f"[{b['p_cheater_from']:g},{b['p_cheater_to']:g}) {b['players']} players hold {b['expected_cheaters']:.1f}" for b in ct["missed_cheaters_by_probability"]))
    print(f"  zero tolerance, labelled cheaters by action: {ct['zero_tolerance_labelled_cheaters_by_action']}")
    print(f"  zero tolerance switch points: {ct['zero_tolerance_switch_points']}")
    print("Profile (medians, original measures):")
    prof = r["label_profile_original_measures"]
    for m in PROFILE_MEASURES:
        print(f"  {m:<30}" + "".join(f"{prof[g][m]:>10.3f}" for g in prof) + "   " + " ".join(prof))
    print("Held-out measures (medians):")
    ho = r["held_out_measures_by_label"]
    for m in HELD_OUT_MEASURES:
        print(f"  {m:<30}" + "".join(f"{ho[g][m]:>10.3f}" for g in ho))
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
        print(f"  {e['n']:>2}. {e['case']:<30} {e['player_id']} -> {e['label']:<8} {e['action']:<9} agree {e['action_agreement']:.2f} [{probs}]")


if __name__ == "__main__":
    main()
