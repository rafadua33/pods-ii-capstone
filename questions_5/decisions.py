"""Question 5 decisions: turn type probabilities into a label and an action per player.

Workstream D. Input is one row per player with the posterior probability of each type
(produced by the Q5 structure work). Two separate rules, because the spec (p.6) scores
them differently:

* Labels are judged by macro F1, where a rare type counts as much as a common one.
  We label each player with their most likely type (argmax). Macro F1 can sometimes be
  raised by naming rare types at lower probabilities; `choose_labels` checks this by
  searching per-type weights, and on our posteriors it changes few labels and almost
  nothing in expected F1, so argmax stands.
* Actions are judged by mean cost. For each player we take the action with the lowest
  expected cost, sum over types of P(type) * cost(type, action). This is the Bayes
  decision rule; it can differ from the zero-cost action for the player's label.

Only NumPy is used, matching the repository's current requirements.

Run `python questions_5/decisions.py` to print the derived switch points and a demo on
mock posteriors. The mock is for building and testing only; it is never reported.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path

import numpy as np

SEED = 112  # same seed as questions_1_2, so the whole repo uses one seed

TYPES = ("normie", "pro", "cheater", "griefer")
ACTIONS = ("encourage", "retain", "warn", "terminate")

# Spec p.6 cost table: rows are true types, columns are actions (same order as above).
COSTS = np.array(
    [
        [0, 1, 5, 30],  # normie
        [4, 0, 18, 100],  # pro
        [6, 10, 0, 20],  # cheater
        [24, 30, 10, 0],  # griefer
    ],
    dtype=float,
)

# Agreed input format from the structure work (to be confirmed with workstream C).
POSTERIOR_COLUMNS = ("player_id",) + tuple(f"p_{t}" for t in TYPES)


# --------------------------------------------------------------------------- input


def load_posteriors(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read the posterior file and check it before any decision is made.

    Returns (player_ids, P) where P has shape (n_players, 4) in TYPES order.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. It is produced by the Q5 structure work; until it exists, "
            "use mock_posteriors() for development."
        )
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        missing = set(POSTERIOR_COLUMNS) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path} is missing columns {sorted(missing)}; expected {POSTERIOR_COLUMNS}.")
        rows = list(reader)
    ids = np.array([r["player_id"] for r in rows])
    P = np.array([[float(r[f"p_{t}"]) for t in TYPES] for r in rows])
    check_posteriors(ids, P)
    return ids, P


def check_posteriors(ids: np.ndarray, P: np.ndarray) -> None:
    """Fail loudly on anything that would silently corrupt the decisions."""
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Duplicate player_id in posteriors; expected one row per player.")
    if P.ndim != 2 or P.shape[1] != len(TYPES):
        raise ValueError(f"Posteriors must have {len(TYPES)} columns, got shape {P.shape}.")
    if not np.all(np.isfinite(P)) or np.any(P < 0):
        raise ValueError("Posteriors contain negative or non-finite values.")
    row_sums = P.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-6):
        worst = int(np.argmax(np.abs(row_sums - 1)))
        raise ValueError(f"Each row must sum to 1; player {ids[worst]} sums to {row_sums[worst]:.6f}.")


def mock_posteriors(n: int = 12_000, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Plausible fake posteriors so the decision code can be built before the real ones exist.

    Prevalences follow the structure plan (cheaters and griefers roughly 2-3% each);
    the pro share is a guess. Each player has a true type and a Dirichlet posterior that
    is usually confident in it, with a minority of ambiguous players. Never report these.
    """
    rng = np.random.default_rng(seed)
    prevalence = np.array([0.80, 0.15, 0.03, 0.02])
    true = rng.choice(len(TYPES), size=n, p=prevalence)
    concentration = np.full((n, len(TYPES)), 0.3)
    confident = rng.random(n) < 0.8
    concentration[np.arange(n), true] += np.where(confident, 12.0, 1.5)
    P = rng.gamma(concentration)
    P /= P.sum(axis=1, keepdims=True)
    ids = np.array([f"mock_{i:05d}" for i in range(n)])
    return ids, P


# -------------------------------------------------------------------------- actions


def expected_costs(P: np.ndarray, costs: np.ndarray = COSTS) -> np.ndarray:
    """Expected cost of every action for every player: (n, 4 types) @ (4 types, 4 actions)."""
    return P @ costs


def choose_actions(P: np.ndarray, costs: np.ndarray = COSTS) -> np.ndarray:
    """Bayes action: the index of the cheapest expected action for each player."""
    return np.argmin(expected_costs(P, costs), axis=1)


@dataclass(frozen=True)
class Segment:
    low: Fraction
    high: Fraction
    action: str


def pairwise_policy(type_a: str, type_b: str, costs: np.ndarray = COSTS) -> list[Segment]:
    """Exact best action when a player is either type_a or type_b, as q = P(type_b) goes 0 -> 1.

    Expected cost of each action is a straight line in q, so the best action changes only
    where two lines cross. We compute every crossing exactly (as a fraction), then read off
    the cheapest action between consecutive crossings. Ties go to the earlier action.
    """
    a, b = TYPES.index(type_a), TYPES.index(type_b)
    cost_a = [Fraction(int(c)) for c in costs[a]]
    cost_b = [Fraction(int(c)) for c in costs[b]]

    def cost(action: int, q: Fraction) -> Fraction:
        return (1 - q) * cost_a[action] + q * cost_b[action]

    cuts = {Fraction(0), Fraction(1)}
    for i, j in combinations(range(len(ACTIONS)), 2):
        slope = (cost_b[i] - cost_a[i]) - (cost_b[j] - cost_a[j])
        if slope != 0:
            q = (cost_a[j] - cost_a[i]) / slope
            if 0 < q < 1:
                cuts.add(q)
    edges = sorted(cuts)

    segments: list[Segment] = []
    for low, high in zip(edges[:-1], edges[1:]):
        mid = (low + high) / 2
        best = min(range(len(ACTIONS)), key=lambda k: cost(k, mid))
        if segments and segments[-1].action == ACTIONS[best]:
            segments[-1] = Segment(segments[-1].low, high, ACTIONS[best])
        else:
            segments.append(Segment(low, high, ACTIONS[best]))
    return segments


def format_policy(type_a: str, type_b: str, segments: list[Segment]) -> str:
    parts = [f"{s.action} for {float(s.low):.3f}-{float(s.high):.3f}" for s in segments]
    return f"{type_a} vs {type_b} (q = P({type_b})): " + "; ".join(parts)


# --------------------------------------------------------------------------- labels


def expected_macro_f1(P: np.ndarray, labels: np.ndarray) -> float:
    """Expected macro F1 if the posteriors are calibrated, using expected counts.

    For type t: expected true positives = sum of P(t) over players labelled t; expected
    number of true t = sum of P(t) over all players. This ratio-of-expectations
    approximation is accurate at n = 12,000 and needs no simulation.
    """
    f1s = []
    for t in range(P.shape[1]):
        tp = P[labels == t, t].sum()
        predicted = np.sum(labels == t)
        actual = P[:, t].sum()
        f1s.append(0.0 if predicted + actual == 0 else 2 * tp / (predicted + actual))
    return float(np.mean(f1s))


def per_type_f1(true: np.ndarray, pred: np.ndarray, n_types: int = len(TYPES)) -> list[float]:
    """F1 of each type against the other three (the terms that macro F1 averages)."""
    f1s = []
    for t in range(n_types):
        tp = np.sum((pred == t) & (true == t))
        denom = np.sum(pred == t) + np.sum(true == t)
        f1s.append(0.0 if denom == 0 else float(2 * tp / denom))
    return f1s


def macro_f1(true: np.ndarray, pred: np.ndarray, n_types: int = len(TYPES)) -> float:
    """Macro F1 as the spec defines it: F1 of each type against the other three, averaged equally.

    We have no true types, so we use it to compare two labelings (e.g. our labels vs a
    neighbouring model's): a measure of agreement, not of accuracy.
    """
    return float(np.mean(per_type_f1(true, pred, n_types)))


def expected_per_type(P: np.ndarray, labels: np.ndarray) -> dict[str, dict[str, float]]:
    """Model-implied precision, recall and F1 per type, if the posteriors were calibrated.

    Optimistic by construction (the model grades itself), but it shows *where* the model
    itself expects its labels to be weakest.
    """
    out = {}
    for t, name in enumerate(TYPES):
        tp = P[labels == t, t].sum()
        predicted, actual = np.sum(labels == t), P[:, t].sum()
        out[name] = {
            "precision": float(tp / predicted) if predicted else 0.0,
            "recall": float(tp / actual) if actual else 0.0,
            "f1": float(2 * tp / (predicted + actual)) if predicted + actual else 0.0,
        }
    return out


def choose_labels(P: np.ndarray, grid: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, float]:
    """Labels = argmax of w_t * P(t), with weights chosen to maximise expected macro F1.

    The normie weight is fixed at 1 (only ratios matter). Larger weights for rare types
    mean naming them at lower probabilities, which is what macro F1 rewards. Returns
    (labels, weights, expected macro F1).
    """
    if grid is None:
        # Below 1 is allowed too: if a type is over-named, shrinking it can help.
        grid = np.array([0.8, 0.9, 1, 1.1, 1.25, 1.5, 1.75, 2, 2.5, 3, 4, 6])
    best = (None, None, -1.0)
    for w_pro, w_cheat, w_grief in product(grid, repeat=3):
        weights = np.array([1.0, w_pro, w_cheat, w_grief])
        labels = np.argmax(P * weights, axis=1)
        score = expected_macro_f1(P, labels)
        if score > best[2] + 1e-12:  # ties keep the earlier, gentler weights
            best = (labels, weights, score)
    return best


# ---------------------------------------------------------------- what-if analysis


def reweight_priors(P: np.ndarray, factors: dict[str, float]) -> np.ndarray:
    """Posteriors if a type were `factor` times as common as the model assumes.

    Bayes' rule: P(t | x) is proportional to prior(t) * likelihood(x | t). Scaling a
    prior by f multiplies that type's numerator by f; we then renormalise each row.
    """
    scale = np.array([factors.get(t, 1.0) for t in TYPES])
    Q = P * scale
    return Q / Q.sum(axis=1, keepdims=True)


def temper(P: np.ndarray, temperature: float) -> np.ndarray:
    """Flatten (temperature > 1) or sharpen (< 1) posteriors.

    Mixture models are often overconfident: a player near a boundary can get 0.99.
    Raising probabilities to 1/T and renormalising asks "what if the model is less sure
    than it says?" without changing which type is most likely.
    """
    Q = np.power(np.clip(P, 1e-300, None), 1.0 / temperature)
    return Q / Q.sum(axis=1, keepdims=True)


def label_zero_cost_actions(labels: np.ndarray, costs: np.ndarray = COSTS) -> np.ndarray:
    """The naive policy: act as if each player's label were certainly true."""
    return costs[labels].argmin(axis=1)


def outcome_matrix(P: np.ndarray, actions: np.ndarray) -> np.ndarray:
    """Expected number of players of each true type receiving each action (4 x 4).

    Entry [t, a] = sum of P(t) over players given action a. Multiplying by the cost table
    and dividing by n shows where every point of expected cost comes from.
    """
    onehot = np.eye(len(ACTIONS))[actions]
    return P.T @ onehot


def evaluate_policy(P: np.ndarray, actions: np.ndarray, costs: np.ndarray = COSTS) -> dict:
    """Expected mean cost, its breakdown by (true type, action), and the feared mistakes.

    Expectations use the posteriors as if they were the truth, so these are a model's
    own estimates, not measured outcomes (we have no true types). Scoring a policy under
    a *different* model's posteriors is the fairer comparison.
    """
    counts = outcome_matrix(P, actions)
    contribution = counts * costs / len(P)
    pro, cheater, griefer = (TYPES.index(t) for t in ("pro", "cheater", "griefer"))
    enc, ret, warn, term = range(len(ACTIONS))
    return {
        "expected_mean_cost": float(contribution.sum()),
        "expected_pros_terminated": float(counts[pro, term]),
        "expected_pros_warned": float(counts[pro, warn]),
        "expected_cheaters_unwarned": float(counts[cheater, enc] + counts[cheater, ret]),
        "expected_griefers_encouraged_or_retained": float(counts[griefer, enc] + counts[griefer, ret]),
        "expected_counts": {t: {a: float(counts[i, j]) for j, a in enumerate(ACTIONS)} for i, t in enumerate(TYPES)},
        "cost_contribution": {t: {a: float(contribution[i, j]) for j, a in enumerate(ACTIONS)} for i, t in enumerate(TYPES)},
        **{f"n_{a}": int(np.sum(actions == j)) for j, a in enumerate(ACTIONS)},
    }


# ---------------------------------------------------------------------------- demo


def main() -> None:
    print("Exact switch points from the cost table (two-type mixtures):")
    for type_a, type_b in [("pro", "cheater"), ("normie", "cheater"), ("normie", "griefer"), ("pro", "griefer")]:
        print("  " + format_policy(type_a, type_b, pairwise_policy(type_a, type_b)))

    # Terminate should never be the best response to a cheater-vs-anyone-but-griefer doubt:
    # for a sure cheater warn costs 0 and terminate 20.
    for other in ("normie", "pro"):
        actions = {s.action for s in pairwise_policy(other, "cheater")}
        assert "terminate" not in actions, f"terminate appeared for {other} vs cheater"
    print("  Checked: terminate is never chosen when the doubt is cheater vs normie/pro.")

    ids, P = mock_posteriors()
    check_posteriors(ids, P)
    actions = choose_actions(P)
    labels_argmax = np.argmax(P, axis=1)
    labels, weights, f1 = choose_labels(P)

    print("\nMOCK posteriors (development only, never report these numbers):")
    print(f"  expected mean cost of chosen actions: {expected_costs(P)[np.arange(len(P)), actions].mean():.3f}")
    print("  action counts: " + ", ".join(f"{a} {np.sum(actions == i)}" for i, a in enumerate(ACTIONS)))
    print(f"  expected macro F1: argmax {expected_macro_f1(P, labels_argmax):.3f} -> weighted {f1:.3f}")
    print("  label weights: " + ", ".join(f"{t} {w:g}" for t, w in zip(TYPES, weights)))
    differ = np.mean(COSTS[labels].argmin(axis=1) != actions)
    print(f"  players whose action differs from the zero-cost action for their label: {differ:.1%}")


if __name__ == "__main__":
    main()
