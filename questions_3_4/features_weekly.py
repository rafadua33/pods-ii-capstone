"""Day-146 sources, unchanged per-player summaries, and seed-42 player splits."""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]
SEED, N_FOLDS = 42, 5

def load_data(root=ROOT):
    # Explicitly load only the three permitted sources. League is never opened.
    players = pd.read_csv(Path(root) / "data/PTB_VI_Players.csv").set_index("player_id").sort_index()
    weekly = pd.read_csv(Path(root) / "data/PTB_VI_Weekly.csv").sort_values(["player_id", "week"])
    outcomes = pd.read_csv(Path(root) / "data/PTB_VI_Outcomes.csv").set_index("player_id").sort_index()
    assert players.index.is_unique and outcomes.index.is_unique
    assert players.index.equals(outcomes.index)
    assert set(weekly.player_id) == set(players.index)
    assert not weekly.duplicated(["player_id", "week"]).any()
    assert weekly.groupby("player_id").week.apply(lambda values: tuple(values) == tuple(range(1, 9))).all()
    assert set(outcomes.eligible.unique()) == {0, 1}
    assert outcomes.loc[outcomes.eligible.eq(0), "monetization"].isna().all()
    assert players.grand_depart.isna().equals(outcomes.churn.isna())
    assert outcomes.loc[outcomes.eligible.eq(1), "monetization"].isna().equals(
        outcomes.loc[outcomes.eligible.eq(1), "churn"].isna())
    assert weekly.drop(columns="player_id").ge(0).all().all()
    assert weekly.active_days.le(7).all()
    assert weekly.challenges_failed.le(weekly.challenges_attempted).all()
    assert weekly.groupby("player_id").tail(2).groupby("player_id").active_days.sum().gt(0).all()
    return players, weekly, outcomes

def build_features(players, weekly, outcomes):
    """Deterministic per-player summaries; no cross-player fitting or outcomes."""
    features = players.drop(columns="grand_depart").add_prefix("p_")
    flow = [c for c in weekly if c not in {"player_id", "week", "spokes_balance", "bikes_owned", "lifetime_usd"}]
    for name, subset, method in (
        ("total8", weekly, "sum"),
        ("recent2", weekly.loc[weekly.week.ge(7)], "sum"),
        ("week8", weekly.loc[weekly.week.eq(8)], "sum"),
    ):
        block = getattr(subset.groupby("player_id")[flow], method)()
        features = features.join(block.rename(columns=lambda c: f"w_{c}_{name}"), validate="one_to_one")
    final = weekly.loc[weekly.week.eq(8)].set_index("player_id")
    features = features.join(final[["spokes_balance", "bikes_owned", "lifetime_usd"]].add_prefix("w_final_"), validate="one_to_one")
    # OLS slope = sum((week - 4.5) * value) / sum((week - 4.5)^2), denominator 42.
    for col in ["active_days", "minutes_played", "sessions", "shop_visits", "limited_views"]:
        features[f"w_{col}_slope"] = (weekly[col] * (weekly.week - 4.5)).groupby(weekly.player_id).sum() / 42
        early = weekly.loc[weekly.week.le(2)].groupby("player_id")[col].sum()
        recent = features[f"w_{col}_recent2"]
        features[f"w_{col}_log_recent_vs_early"] = np.log1p(recent) - np.log1p(early)
    first = weekly.loc[weekly.week.eq(1)].set_index("player_id")
    features["w_minutes_played_delta8_1"] = final.minutes_played - first.minutes_played
    features["eligible"] = outcomes.eligible
    assert features.index.equals(outcomes.index)
    assert not features.isna().any().any()
    assert np.isfinite(features.to_numpy()).all()
    assert not {"player_id", "grand_depart", "churn", "monetization"}.intersection(features.columns)
    return features

def question_features(features, question):
    if question == "q4":
        return features.drop(columns=[c for c in features if c == "eligible" or "usd_spent" in c or "lifetime_usd" in c])
    return features.copy()

def make_split(outcomes, question):
    target = "churn" if question == "q3" else "monetization"
    mask = outcomes[target].notna()
    if question == "q4":
        mask &= outcomes.eligible.eq(1)
    labeled = outcomes.loc[mask, target].astype(int)
    train_ids, val_ids = train_test_split(labeled.index, test_size=0.2, stratify=labeled, random_state=SEED)
    split = pd.DataFrame({"player_id": labeled.index, "holdout": labeled.index.isin(val_ids).astype(int), "inner_fold": -1}).set_index("player_id")
    # Sort IDs before assigning folds, so input file order does not determine CV.
    train_ids = split.index[split.holdout.eq(0)]
    folds = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for fold, (_, val_positions) in enumerate(folds.split(train_ids, labeled.loc[train_ids])):
        split.loc[train_ids[val_positions], "inner_fold"] = fold
    return split

def split_arrays(outcomes, features, question):
    split = make_split(outcomes, question)
    target = "churn" if question == "q3" else "monetization"
    x = question_features(features, question)
    train_ids = split.index[split.holdout.eq(0)]
    val_ids = split.index[split.holdout.eq(1)]
    fold = split.loc[train_ids, "inner_fold"].to_numpy()
    cv = [(np.flatnonzero(fold != k), np.flatnonzero(fold == k)) for k in range(N_FOLDS)]
    hidden = outcomes.churn.isna()
    if question == "q4":
        hidden &= outcomes.eligible.eq(1)
    return x.loc[train_ids], outcomes.loc[train_ids, target].astype(int), x.loc[val_ids], outcomes.loc[val_ids, target].astype(int), x.loc[hidden], cv

def audit(players, weekly, outcomes, features):
    first = weekly.loc[weekly.week.eq(1)].set_index("player_id")
    final = weekly.loc[weekly.week.eq(8)].set_index("player_id")
    eligible_ids = outcomes.index[outcomes.eligible.eq(1)]
    event_spend = first.lifetime_usd - first.usd_spent - players.usd_spent
    # Audit data availability and label masks; target relationships are explored on development only.
    out = {
        "players": len(players), "weekly_rows": len(weekly), "weeks_per_player": 8,
        "original_player_measures": len(players.columns) - 1,
        "eligible": int(outcomes.eligible.sum()), "churn_labeled": int(outcomes.churn.notna().sum()),
        "monetization_labeled": int(outcomes.monetization.notna().sum()),
        "private_test": int(outcomes.churn.isna().sum()),
        "eligible_private_test": int((outcomes.churn.isna() & outcomes.eligible.eq(1)).sum()),
        "missing_permitted_predictor_cells": int(players.drop(columns="grand_depart").isna().sum().sum() + weekly.isna().sum().sum()),
        "event_payers_without_launch_spend": int((players.usd_spent.eq(0) & event_spend.gt(.01)).sum()),
        "event_only_payers_through_day146": int((players.usd_spent.eq(0) & event_spend.gt(.01) & weekly.groupby("player_id").usd_spent.sum().eq(0)).sum()),
        "event_payers": int(event_spend.gt(.01).sum()),
        "eligible_launch_spend_max": float(players.loc[eligible_ids, "usd_spent"].max()),
        "eligible_final_lifetime_spend_max": float(final.loc[eligible_ids, "lifetime_usd"].max()),
        "feature_count_q3": features.shape[1], "feature_count_q4": question_features(features, "q4").shape[1],
    }
    assert out["eligible_launch_spend_max"] == out["eligible_final_lifetime_spend_max"] == 0
    assert outcomes.eligible.eq(final.lifetime_usd.eq(0).astype(int)).all()
    return out


def source_hashes(root=ROOT):
    return {name: hashlib.sha256((Path(root) / 'data' / f'PTB_VI_{name}.csv').read_bytes()).hexdigest()
            for name in ['Players', 'Weekly', 'Outcomes']}


def canonical_source_hashes(root=ROOT):
    """Match Git's LF CSV representation without ignoring actual content changes."""
    return {name: hashlib.sha256((Path(root) / 'data' / f'PTB_VI_{name}.csv')
                                .read_bytes().replace(b'\r\n', b'\n')).hexdigest()
            for name in ['Players', 'Weekly', 'Outcomes']}


def load_analysis(root=ROOT):
    players, weekly, outcomes = load_data(root)
    return {'players': players, 'weekly': weekly, 'outcomes': outcomes,
            'features': build_features(players, weekly, outcomes), 'root': Path(root),
            'source_hashes': source_hashes(root),
            'canonical_source_hashes': canonical_source_hashes(root)}
