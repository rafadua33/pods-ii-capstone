"""Original validation/contact summaries, uncertainty, and final labeled-data refits.

The validation sample has already been examined. No new independent test set is
created by reorganizing files. Private outcomes remain unavailable.
"""
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve, precision_recall_curve
from classification_workflow import (ROOT, RESULTS, SEED, N_FOLDS, MODEL_ORDER, DISPLAY_NAMES,
    PRIMARY, CONTACT_SHARE, BOOTSTRAPS, configurations, scores)
from features_weekly import split_arrays

def contact_stats(y, score, fraction):
    y = np.asarray(y)
    score = np.asarray(score)
    n = int(math.ceil(fraction * len(y)))
    # Input rows are sorted by ID; stable sorting breaks score ties by ID.
    selected = np.argsort(-score, kind="stable")[:n]
    tp = int(y[selected].sum())
    positives = int(y.sum())
    return {"fraction": fraction, "contacted": n, "tp": tp, "fp": n - tp, "fn": positives - tp, "tn": len(y) - n - (positives - tp), "precision": tp / n, "recall": tp / positives, "score_boundary": float(score[selected[-1]])}

def show_question(task):
    val, selected = task['validation'], task['selected']
    y = val.label
    print(f"Selected: {DISPLAY_NAMES[selected]}; AP baseline: {y.mean():.4f}; AUC baseline: 0.500")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), layout='constrained')
    for name in MODEL_ORDER:
        fpr, tpr, _ = roc_curve(y, val[name])
        precision, recall, _ = precision_recall_curve(y, val[name])
        axes[0].plot(fpr, tpr, label=DISPLAY_NAMES[name])
        axes[1].step(recall, precision, where='post')
    axes[0].plot([0, 1], [0, 1], '--', color='gray')
    axes[1].axhline(y.mean(), ls='--', color='gray')
    axes[0].set(title='Validation ROC', xlabel='False-positive rate', ylabel='Recall')
    axes[1].set(title='Validation precision-recall', xlabel='Recall', ylabel='Precision')
    axes[0].legend(fontsize=8)
    plt.show()
    contacts = pd.DataFrame([contact_stats(y, val[selected], fraction)
                            for fraction in [.05, .10, .20, .25, .40]])
    contacts['recommended'] = np.isclose(contacts.fraction, CONTACT_SHARE[task['question']])
    display(contacts[['fraction', 'contacted', 'tp', 'fp', 'fn',
                      'precision', 'recall', 'recommended']].round(3))
    return contacts

def bootstrap(predictions, summary):
    rng = np.random.default_rng(SEED)
    y = predictions.label.to_numpy()
    winner = summary["selected_model"]
    draws = {name: {"roc_auc": [], "average_precision": []} for name in MODEL_ORDER}
    contact = {"precision": [], "recall": []}
    for _ in range(BOOTSTRAPS):
        ix = rng.integers(0, len(y), len(y))
        yb = y[ix]
        if len(np.unique(yb)) != 2:
            continue
        for name in MODEL_ORDER:
            sb = predictions[name].to_numpy()[ix]
            draws[name]["roc_auc"].append(roc_auc_score(yb, sb))
            draws[name]["average_precision"].append(average_precision_score(yb, sb))
        stats = contact_stats(yb, predictions[winner].to_numpy()[ix], summary["recommended_contact_fraction"])
        for metric in contact:
            contact[metric].append(stats[metric])
    ci = {name: {metric: np.quantile(values, [.025, .975]).tolist() for metric, values in values_by_metric.items()} for name, values_by_metric in draws.items()}
    differences = {name: {metric: np.quantile(np.array(draws[winner][metric]) - np.array(draws[name][metric]), [.025, .975]).tolist() for metric in ["roc_auc", "average_precision"]} for name in MODEL_ORDER if name != winner}
    return {"replicates": BOOTSTRAPS, "seed": SEED, "interval_type": "95% percentile, paired resampled validation players; conditional on fitted models", "model_intervals": ci, "selected_minus_other_intervals": differences, "recommended_contact_intervals": {k: np.quantile(v, [.025, .975]).tolist() for k, v in contact.items()}}
