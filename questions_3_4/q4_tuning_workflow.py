"""Preserved 40-setting Q4 follow-up; selection is by development AP only."""
from pathlib import Path
import numpy as np
import pandas as pd
from joblib import parallel_backend
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV
from threadpoolctl import threadpool_limits
from classification_workflow import (RESULTS, SEED, N_FOLDS, BOOTSTRAPS,
                                      CONTACT_SHARE, configurations, scores)
from evaluation_workflow import contact_stats
from features_weekly import split_arrays
from result_io import read_json, write_json, verify_saved_inputs


def expanded_parameters():
    return {
        'model__learning_rate': [.01, .03, .05, .07, .10],
        'model__max_iter': [50, 100, 200, 400, 800],
        'model__max_leaf_nodes': [3, 7, 15, 31],
        'model__min_samples_leaf': [20, 50, 100, 200],
        'model__l2_regularization': [0, .1, 1, 10, 100],
    }


def load_q4_tuning(results=RESULTS):
    results = Path(results)
    return {
        'summary': read_json(results / 'q4_tuning_summary.json'),
        'comparison': pd.read_csv(results / 'q4_tuning_comparison.csv').set_index('model'),
        'cv_results': pd.read_csv(results / 'q4_tuning_cv.csv'),
        'validation': pd.read_csv(results / 'q4_tuning_validation_scores.csv').set_index('player_id'),
        'contacts': pd.read_csv(results / 'q4_tuning_contacts.csv').set_index('model'),
        'ranking': pd.read_csv(results / 'q4_tuned_ranking.csv'),
    }


def run_q4_tuning(data, baseline, results=RESULTS, rerun=False):
    """Use saved completed results unless explicitly asked to repeat the 200 fits."""
    verify_saved_inputs(data, results)
    if not rerun:
        return load_q4_tuning(results)
    results = Path(results)
    x, y, xv, yv, xtest, cv = split_arrays(data['outcomes'], data['features'], 'q4')
    model = configurations(x.columns)['boosting'][0]
    search = RandomizedSearchCV(model, expanded_parameters(), n_iter=40,
        scoring='average_precision', cv=cv, random_state=SEED, n_jobs=4,
        return_train_score=True, error_score='raise', verbose=1)
    with parallel_backend('threading'), threadpool_limits(limits=1):
        search.fit(x, y)
    # Freeze the candidate before making any new validation predictions.
    old = baseline['comparison'].set_index('model').loc['boosting']
    original_scores = baseline['validation'].loc[xv.index, 'boosting'].to_numpy()
    with threadpool_limits(limits=1):
        expanded_scores = scores(search.best_estimator_, xv)
        expanded_train = scores(search.best_estimator_, x)
    comparison = pd.DataFrame([
        {'model': 'Original boosting (12 settings)', 'CV AP': old.cv_primary,
         'Validation AP': old.validation_ap, 'Validation AUC': old.validation_auc,
         'Training AP': old.train_ap},
        {'model': 'Expanded boosting (40 settings)', 'CV AP': search.best_score_,
         'Validation AP': average_precision_score(yv, expanded_scores),
         'Validation AUC': roc_auc_score(yv, expanded_scores),
         'Training AP': average_precision_score(y, expanded_train)},
    ]).set_index('model')
    validation = pd.DataFrame({'label': yv, 'original': original_scores,
                               'expanded': expanded_scores}, index=xv.index)
    contacts = pd.DataFrame([
        {'model': name, **contact_stats(yv, prediction, CONTACT_SHARE['q4'])}
        for name, prediction in [('Original', original_scores), ('Expanded', expanded_scores)]
    ]).set_index('model')
    rng = np.random.default_rng(SEED)
    differences = []
    for _ in range(BOOTSTRAPS):
        ix = rng.integers(0, len(yv), len(yv))
        labels = yv.to_numpy()[ix]
        if np.unique(labels).size == 2:
            differences.append(average_precision_score(labels, expanded_scores[ix])
                               - average_precision_score(labels, original_scores[ix]))
    interval = np.quantile(differences, [.025, .975])
    all_x = pd.concat([x, xv]).sort_index()
    all_y = pd.concat([y, yv]).loc[all_x.index]
    final = clone(search.best_estimator_)
    with threadpool_limits(limits=1):
        final.fit(all_x, all_y)
        private_scores = scores(final, xtest)
    ranking = pd.DataFrame({'player_id': xtest.index, 'score': private_scores})
    ranking = ranking.sort_values(['score', 'player_id'], ascending=[False, True])
    ranking['rank'] = np.arange(1, len(ranking) + 1)
    ranking['contact'] = ranking['rank'].le(int(np.ceil(CONTACT_SHARE['q4'] * len(ranking))))
    summary = {
        'original': comparison.iloc[0].to_dict(), 'expanded': comparison.iloc[1].to_dict(),
        'best_parameters': search.best_params_, 'candidate_count': 40, 'fold_count': N_FOLDS,
        'seed': SEED, 'features': x.shape[1], 'development_players': len(x),
        'validation_players': len(xv), 'private_players': len(xtest),
        'validation_ap_change': float(comparison.iloc[1]['Validation AP'] - comparison.iloc[0]['Validation AP']),
        'paired_validation_ap_change_interval': interval,
        'expanded_preferred_by_cv': bool(search.best_score_ > old.cv_primary),
        'contact_comparison': contacts.to_dict(orient='index'),
        'validation_status': 'Follow-up on previously examined validation players; not a new independent test',
        'parameter_ranges': expanded_parameters(),
    }
    cv_results = pd.DataFrame(search.cv_results_)
    assert len(cv_results) == 40
    assert all(cv_results[f'split{k}_test_score'].notna().all() for k in range(N_FOLDS))
    assert ranking.player_id.is_unique and len(ranking) == 1889
    assert np.isfinite(ranking.score).all()
    comparison.to_csv(results / 'q4_tuning_comparison.csv')
    cv_results.to_csv(results / 'q4_tuning_cv.csv', index=False)
    validation.to_csv(results / 'q4_tuning_validation_scores.csv')
    contacts.to_csv(results / 'q4_tuning_contacts.csv')
    ranking.to_csv(results / 'q4_tuned_ranking.csv', index=False)
    ranking[['player_id', 'score']].to_csv(results / 'q4_tuned_scores.csv', index=False)
    write_json(results / 'q4_tuning_summary.json', summary)
    # Fitted pipeline binaries stay local, matching the partner folder's convention.
    from classification_evaluation import save_fitted_pipeline
    save_fitted_pipeline(final, 'q4_expanded_boosting', list(x.columns), len(all_x),
                         search.best_params_, results)
    return load_q4_tuning(results)


def plot_q4_tuning(tuning):
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve, precision_recall_curve
    val = tuning['validation']
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), layout='constrained')
    for label, column in [('Original', 'original'), ('Expanded', 'expanded')]:
        fpr, tpr, _ = roc_curve(val.label, val[column])
        precision, recall, _ = precision_recall_curve(val.label, val[column])
        axes[0].plot(fpr, tpr, label=label)
        axes[1].step(recall, precision, where='post', label=label)
    axes[0].plot([0, 1], [0, 1], '--', color='gray')
    axes[1].axhline(val.label.mean(), ls='--', color='gray')
    axes[0].set(title='Q4 follow-up ROC', xlabel='False-positive rate', ylabel='Recall')
    axes[1].set(title='Q4 follow-up precision-recall', xlabel='Recall', ylabel='Precision')
    for ax in axes:
        ax.legend()
    return fig
