"""Question 5 decisions: every number, table and figure for the decisions page.

Reads a posterior file (player_id, p_normie, p_pro, p_cheater, p_griefer), then:

1. labels each player (macro-F1 rule) and chooses an action (expected-cost rule);
2. compares the chosen actions with simpler policies, including "act on the label" and
   "act on complaints";
3. checks how many decisions flip if type proportions, model confidence or the mixture
   model itself change;
4. assigns a confidence tier to every player;
5. picks example players (clear, ambiguous and the two tricky cases the spec hints at);
6. runs the checks that justify ignoring reports, latency and bakery visits;
7. writes results/actions files and figures.

Run: python questions_5/decisions_analysis.py [--posteriors PATH] [--skip-refits]

Every expected cost or mistake count is the model's own estimate: we have no true types.
"""

from __future__ import annotations

import argparse
import csv
import json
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
TYPE_COLORS = {"normie": "#b0b0b0", "pro": "#1f77b4", "cheater": "#d62728", "griefer": "#ff7f0e"}
ACTION_COLORS = {"encourage": "#2ca02c", "retain": "#1f77b4", "warn": "#ff7f0e", "terminate": "#d62728"}

CLEAR_MIN = 0.90  # posterior needed (and model agreement, when available) to call a case clear
PROBABLE_MIN = 0.60


# ------------------------------------------------------------------------- helpers


def raw_view(data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Original league measures and simple rates, as a reader of the report would see them."""
    enc = data["peer_encounters"]
    exits = data["peer_early_exits"]
    with np.errstate(invalid="ignore", divide="ignore"):
        disconnect_share = np.where(exits > 0, data["peer_disconnects"] / exits, np.nan)
    return {
        "slalom_score": data["slalom_score"],
        "clean_laps": data["clean_laps"],
        "braking_error_cm": data["braking_error_cm"],
        "median_sprint_s": data["median_sprint_s"],
        "best_sprint_s": data["best_sprint_s"],
        "sprint_iqr_s": data["sprint_iqr_s"],
        "win_rate": data["wins"] / data["races_finished"],
        "practice_minutes": data["practice_minutes"],
        "hours_played": data["hours_played"],
        "contact_per_encounter": data["contact_events"] / enc,
        "blocked_per_lobby": data["blocked_deliveries"] / data["shared_lobbies"],
        "voluntary_exit_per_encounter": (exits - data["peer_disconnects"]) / enc,
        "early_exit_per_encounter": exits / enc,
        "disconnect_share_of_exits": disconnect_share,
        "reports_per_encounter": data["reports_received"] / enc,
        "commendations_per_encounter": data["commendations"] / enc,
        "latency_ms": data["latency_ms"],
        "bakery_per_hour": data["bakery_visits"] / data["hours_played"],
    }


def crosstab(labels: np.ndarray, actions: np.ndarray) -> dict[str, dict[str, int]]:
    return {t: {a: int(np.sum((labels == i) & (actions == j))) for j, a in enumerate(ACTIONS)} for i, t in enumerate(TYPES)}


def flips(base: np.ndarray, other: np.ndarray) -> int:
    return int(np.sum(base != other))


def pair_counts(base: np.ndarray, other: np.ndarray, names: tuple[str, ...]) -> dict[str, int]:
    """How changes break down, e.g. {'pro -> normie': 270}: which boundary moved."""
    out: dict[str, int] = {}
    for a, b in zip(base[base != other], other[base != other]):
        key = f"{names[a]} -> {names[b]}"
        out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def report_policy(raw: dict[str, np.ndarray]) -> np.ndarray:
    """A plausible naive studio policy: act on complaints alone.

    Warn the top 5% by reports per encounter, terminate the top 1%, encourage everyone
    else. We evaluate it to show what trusting allegations would cost.
    """
    r = raw["reports_per_encounter"]
    warn_cut, term_cut = np.quantile(r, [0.95, 0.99])
    actions = np.full(len(r), ACTIONS.index("encourage"))
    actions[r >= warn_cut] = ACTIONS.index("warn")
    actions[r >= term_cut] = ACTIONS.index("terminate")
    return actions


# ------------------------------------------------------------------------ analyses


def sensitivity(P: np.ndarray, labels: np.ndarray, actions: np.ndarray, weights: np.ndarray) -> list[dict]:
    """How many labels and actions change under different assumptions."""
    scenarios = []
    for t in ("pro", "cheater", "griefer"):
        for f in (0.5, 2.0):
            scenarios.append((f"{t} prior x{f:g}", dec.reweight_priors(P, {t: f})))
    for T in (1.5, 2.0, 3.0):
        scenarios.append((f"temperature {T:g} (model less sure)", dec.temper(P, T)))
    rows = []
    for name, Q in scenarios:
        new_actions = dec.choose_actions(Q)
        new_labels = np.argmax(Q * weights, axis=1)  # same label rule, new probabilities
        rows.append(
            {
                "scenario": name,
                "action_flips": flips(actions, new_actions),
                "label_flips": flips(labels, new_labels),
                # Cost of keeping today's actions if this scenario is the truth, vs re-optimising.
                "expected_cost_keep_actions": dec.evaluate_policy(Q, actions)["expected_mean_cost"],
                "expected_cost_reoptimised": dec.evaluate_policy(Q, new_actions)["expected_mean_cost"],
            }
        )
    return rows


def model_alternatives(ids: np.ndarray, data: dict, axes: dict, chosen_k: int) -> dict[str, np.ndarray]:
    """Type posteriors from neighbouring mixture models (other k, other random seed)."""
    Z = la.axes_matrix(axes)
    alts = {}
    for k in (chosen_k - 1, chosen_k + 1):
        alts[f"k={k}"] = pp.fit_types(Z, data, axes, k)[0]
    alts[f"k={chosen_k}, seed {pp.SEED + 1}"] = pp.fit_types(Z, data, axes, chosen_k, seed=pp.SEED + 1)[0]
    return alts


def model_average(P: np.ndarray, alts: dict[str, np.ndarray], chosen_k: int) -> np.ndarray:
    """Equal-weight average of the chosen model and its two neighbours in k.

    Not our main posterior (BIC prefers the chosen k clearly), but it shows what happens
    if we spread our belief across plausible models instead of trusting one.
    """
    return (P + alts[f"k={chosen_k - 1}"] + alts[f"k={chosen_k + 1}"]) / 3


def confidence_tiers(P: np.ndarray, labels: np.ndarray, agree_all: np.ndarray | None) -> np.ndarray:
    p_label = P[np.arange(len(P)), labels]
    clear = p_label >= CLEAR_MIN
    if agree_all is not None:
        clear &= agree_all
    return np.where(clear, "clear", np.where(p_label >= PROBABLE_MIN, "probable", "ambiguous"))


def pick_examples(P, labels, actions, axes, raw) -> list[dict]:
    """One clear and one ambiguous player per type, plus the two tricky cases."""
    rng_order = np.arange(len(P))
    p_label = P[rng_order, labels]
    feats = la.axes_matrix(axes)
    picks: list[tuple[str, int]] = []
    for i, t in enumerate(TYPES):
        members = labels == i
        sure = members & (p_label >= 0.99)
        if sure.any():
            # Most typical sure member: closest to the type's median position on the axes.
            centre = np.median(feats[sure], axis=0)
            idx = np.flatnonzero(sure)[np.argmin(np.linalg.norm(feats[sure] - centre, axis=1))]
            picks.append((f"clear {t}", int(idx)))
        unsure = np.flatnonzero(members & (p_label < 0.65))
        if unsure.size:
            idx = unsure[np.argmin(np.abs(p_label[unsure] - 0.5))]
            picks.append((f"ambiguous {t}", int(idx)))

    pro, normie = TYPES.index("pro"), TYPES.index("normie")
    # "A particularly gifted player may look suspicious": a confident pro who wins a lot
    # and draws many complaints.
    gifted = np.flatnonzero((labels == pro) & (P[:, pro] >= 0.9) & (raw["win_rate"] >= np.quantile(raw["win_rate"], 0.95)))
    if gifted.size:
        picks.append(("gifted pro with complaints", int(gifted[np.argmax(raw["reports_per_encounter"][gifted])])))
    # A normie on a bad connection: many early exits around them, mostly disconnects.
    laggy = np.flatnonzero((labels == normie) & (raw["latency_ms"] >= np.quantile(raw["latency_ms"], 0.9)))
    if laggy.size:
        picks.append(("laggy normie, many exits", int(laggy[np.argmax(raw["early_exit_per_encounter"][laggy])])))

    examples = []
    for case, idx in picks:
        row = {"case": case, "row": idx, "label": TYPES[labels[idx]], "action": ACTIONS[actions[idx]]}
        row.update({f"p_{t}": float(P[idx, i]) for i, t in enumerate(TYPES)})
        row.update({k: float(v[idx]) for k, v in raw.items()})
        examples.append(row)
    return examples


def trap_checks(labels: np.ndarray, raw: dict[str, np.ndarray]) -> dict:
    """Evidence for what we chose not to use."""
    by_type = lambda v: {t: float(np.nanmedian(v[labels == i])) for i, t in enumerate(TYPES)}
    lat = raw["latency_ms"]
    edges = np.quantile(lat, np.linspace(0, 1, 11))
    decile = np.clip(np.searchsorted(edges, lat, side="right") - 1, 0, 9)
    exits_total = raw["early_exit_per_encounter"]
    griefer = TYPES.index("griefer")
    latency_rows = []
    for d in range(10):
        m = decile == d
        latency_rows.append(
            {
                "decile": d + 1,
                "median_latency_ms": float(np.median(lat[m])),
                "disconnect_share_of_exits": float(np.nanmean(raw["disconnect_share_of_exits"][m])),
                "early_exit_per_encounter": float(np.median(exits_total[m])),
                "reports_per_encounter": float(np.mean(raw["reports_per_encounter"][m])),
                "share_labelled_griefer": float(np.mean(labels[m] == griefer)),
            }
        )
    return {
        "reports_per_encounter_median_by_label": by_type(raw["reports_per_encounter"]),
        "reports_per_encounter_mean_by_label": {t: float(raw["reports_per_encounter"][labels == i].mean()) for i, t in enumerate(TYPES)},
        "bakery_per_hour_median_by_label": by_type(raw["bakery_per_hour"]),
        "latency_deciles": latency_rows,
    }


# ------------------------------------------------------------------------- figures


def figure_type_map(labels, axes, raw, examples, path: Path) -> None:
    """Where each type sits: skill vs speed (cheaters, pros) and the two griefing styles."""
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    order = ["normie", "pro", "cheater", "griefer"]  # draw rare types on top
    griefer = labels == TYPES.index("griefer")
    for t in order:
        m = labels == TYPES.index(t)
        ax[0].scatter(axes["technique"][m], -raw["median_sprint_s"][m], s=3, alpha=0.5, c=TYPE_COLORS[t], label=f"{t} ({m.sum():,})")
    # Right panel: only griefing matters here, so everyone else is one grey cloud.
    for m, colour, name in [(~griefer, TYPE_COLORS["normie"], "everyone else"), (griefer, TYPE_COLORS["griefer"], "griefer")]:
        ax[1].scatter(raw["contact_per_encounter"][m], raw["blocked_per_lobby"][m], s=3, alpha=0.5, c=colour, label=name)
    ax[0].set(xlabel="Technique (slalom, navigation, braking, clean laps; z-score)", ylabel="Median sprint time (s, faster up)",
              title="Cheaters are fast for their technique")
    ticks = ax[0].get_yticks()
    ax[0].set_yticks(ticks, [f"{-t:.0f}" for t in ticks])
    # Square-root axes keep the crowded bottom-left readable without hiding zeros (log would).
    sqrt_scale = ("function", {"functions": (np.sqrt, np.square)})
    ax[1].set_xscale(sqrt_scale[0], **sqrt_scale[1]); ax[1].set_yscale(sqrt_scale[0], **sqrt_scale[1])
    ax[1].set(xlabel="Contact events per encounter (square-root scale)", ylabel="Blocked deliveries per lobby (square-root scale)",
              title="Griefers ram or block")
    ax[1].set_xticks([0, 0.1, 0.5, 1, 2, 4, 6]); ax[1].set_yticks([0, 0.2, 1, 2, 5, 10, 20])
    ax[1].legend(markerscale=4, fontsize=8, loc="upper right")
    for n, e in enumerate(examples, start=1):
        i = e["row"]
        ax[0].annotate(str(n), (axes["technique"][i], -raw["median_sprint_s"][i]), fontsize=8, weight="bold",
                       xytext=(3, 3), textcoords="offset points")
    ax[0].legend(markerscale=4, fontsize=8, loc="lower right")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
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


def write_actions(path: Path, ids, P, labels, actions, tiers) -> None:
    exp = dec.expected_costs(P)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["player_id", "label", "action", "confidence"] + [f"p_{t}" for t in TYPES] + ["expected_cost"])
        for i, pid in enumerate(ids):
            w.writerow([pid, TYPES[labels[i]], ACTIONS[actions[i]], tiers[i]] + [f"{x:.4f}" for x in P[i]] + [f"{exp[i, actions[i]]:.4f}"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--posteriors", type=Path, default=pp.POSTERIOR_FILE)
    parser.add_argument("--skip-refits", action="store_true", help="skip refitting alternative mixtures (faster)")
    args = parser.parse_args()

    ids, P = dec.load_posteriors(args.posteriors)
    league_ids, data = la.load_league()
    if not np.array_equal(ids, league_ids):
        raise ValueError("Posterior rows must be in league-file order; sort by the league file's player_id order.")
    axes = la.build_axes(data)
    raw = raw_view(data)

    labels, weights, f1 = dec.choose_labels(P)
    argmax_labels = P.argmax(axis=1)
    actions = dec.choose_actions(P)

    policies = {
        "Bayes (chosen)": actions,
        "act on label": dec.label_zero_cost_actions(labels),
        "act on complaints": report_policy(raw),
        "encourage everyone": np.zeros(len(P), dtype=int),
    }
    policy_rows = {name: dec.evaluate_policy(P, a) for name, a in policies.items()}

    agree_all, model_rows = None, []
    if not args.skip_refits and args.posteriors == pp.POSTERIOR_FILE:
        chosen_k = json.loads((OUTPUT / "q5_structure_provisional.json").read_text())["chosen_k"]
        alts = model_alternatives(ids, data, axes, chosen_k)
        agree_all = np.ones(len(P), dtype=bool)
        for name, Q in alts.items():
            q_labels = np.argmax(Q * weights, axis=1)
            agree_all &= q_labels == labels
        for name, Q in {**alts, f"average of k={chosen_k - 1},{chosen_k},{chosen_k + 1}": model_average(P, alts, chosen_k)}.items():
            q_labels = np.argmax(Q * weights, axis=1)
            q_actions = dec.choose_actions(Q)
            model_rows.append({
                "model": name,
                "label_flips": flips(labels, q_labels),
                "action_flips": flips(actions, q_actions),
                "label_flip_pairs": pair_counts(labels, q_labels, TYPES),
                "action_flip_pairs": pair_counts(actions, q_actions, ACTIONS),
                "expected_type_counts": {t: float(Q[:, i].sum()) for i, t in enumerate(TYPES)},
            })
    tiers = confidence_tiers(P, labels, agree_all)

    examples = pick_examples(P, labels, actions, axes, raw)
    results = {
        "posterior_file": str(args.posteriors.relative_to(la.ROOT)) if args.posteriors.is_relative_to(la.ROOT) else str(args.posteriors),
        "n_players": int(len(P)),
        "expected_type_counts": {t: float(P[:, i].sum()) for i, t in enumerate(TYPES)},
        "label_weights": dict(zip(TYPES, map(float, weights))),
        "label_counts": {t: int(np.sum(labels == i)) for i, t in enumerate(TYPES)},
        "argmax_label_counts": {t: int(np.sum(argmax_labels == i)) for i, t in enumerate(TYPES)},
        "labels_changed_by_weighting": flips(labels, argmax_labels),
        "expected_macro_f1": {"weighted": f1, "argmax": dec.expected_macro_f1(P, argmax_labels)},
        "policies": policy_rows,
        "label_by_action": crosstab(labels, actions),
        "actions_differ_from_label_action": flips(actions, policies["act on label"]),
        "confidence_tiers": {t: int(np.sum(tiers == t)) for t in ("clear", "probable", "ambiguous")},
        "sensitivity": sensitivity(P, labels, actions, weights),
        "model_alternatives": model_rows,
        "switch_points": {f"{a} vs {b}": [(float(s.low), float(s.high), s.action) for s in dec.pairwise_policy(a, b)]
                          for a, b in [("normie", "pro"), ("pro", "cheater"), ("normie", "cheater"), ("normie", "griefer"), ("pro", "griefer"), ("cheater", "griefer")]},
        "examples": examples,
        "checks": trap_checks(labels, raw),
    }

    OUTPUT.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    (OUTPUT / "q5_decisions.json").write_text(json.dumps(results, indent=2, default=str))
    write_actions(OUTPUT / "q5_actions.csv", ids, P, labels, actions, tiers)
    figure_type_map(labels, axes, raw, examples, FIGURES / "q5_decisions_type_map.png")
    figure_cost_lines(FIGURES / "q5_decisions_cost_lines.png")
    print_summary(results)


def print_summary(r: dict) -> None:
    print(f"Posteriors: {r['posterior_file']}  ({r['n_players']:,} players)")
    print("Labels:  " + ", ".join(f"{t} {n:,}" for t, n in r["label_counts"].items())
          + f"   (weights {r['label_weights']}, changed {r['labels_changed_by_weighting']} vs argmax)")
    print(f"Expected macro F1: weighted {r['expected_macro_f1']['weighted']:.3f}, argmax {r['expected_macro_f1']['argmax']:.3f}")
    print("Policies (model-expected):")
    for name, p in r["policies"].items():
        print(f"  {name:<20} cost {p['expected_mean_cost']:.3f} | pros terminated {p['expected_pros_terminated']:.1f}, "
              f"pros warned {p['expected_pros_warned']:.1f}, griefers let off {p['expected_griefers_encouraged_or_retained']:.1f} | "
              + " ".join(f"{a[:4]} {p['n_' + a]}" for a in ACTIONS))
    print("Label x action:")
    for t, row in r["label_by_action"].items():
        print(f"  {t:<8} " + "  ".join(f"{a[:4]} {n:>5}" for a, n in row.items()))
    print(f"Actions differing from 'act on label': {r['actions_differ_from_label_action']}")
    print(f"Confidence tiers: {r['confidence_tiers']}")
    print("Sensitivity:")
    for s in r["sensitivity"]:
        print(f"  {s['scenario']:<36} actions flip {s['action_flips']:>5}, labels flip {s['label_flips']:>5}, "
              f"cost keep {s['expected_cost_keep_actions']:.3f} vs reopt {s['expected_cost_reoptimised']:.3f}")
    for m in r["model_alternatives"]:
        print(f"  model {m['model']:<24} label flips {m['label_flips']:>5}, action flips {m['action_flips']:>5}  {m['action_flip_pairs']}")
    c = r["checks"]
    print("Reports/encounter (mean) by label: " + ", ".join(f"{t} {v:.4f}" for t, v in c["reports_per_encounter_mean_by_label"].items()))
    print("Bakery/hour (median) by label: " + ", ".join(f"{t} {v:.3f}" for t, v in c["bakery_per_hour_median_by_label"].items()))
    print("Latency deciles (disconnect share, exits/enc, reports/enc, % griefer):")
    for d in c["latency_deciles"]:
        print(f"  {d['decile']:>2} {d['median_latency_ms']:>6.1f} ms  {d['disconnect_share_of_exits']:.3f}  "
              f"{d['early_exit_per_encounter']:.3f}  {d['reports_per_encounter']:.4f}  {d['share_labelled_griefer']:.3%}")
    print("Examples:")
    for n, e in enumerate(r["examples"], start=1):
        probs = " ".join(f"{t[:4]} {e['p_' + t]:.2f}" for t in TYPES)
        print(f"  {n}. {e['case']:<28} -> {e['label']:<8} {e['action']:<9} [{probs}]")


if __name__ == "__main__":
    main()
