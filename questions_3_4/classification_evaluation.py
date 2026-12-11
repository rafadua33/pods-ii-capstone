"""Q3/Q4 preserved validation results and fixed-setting all-labeled refits.

These validation players were already examined; moving files does not create a
new independent test. Private outcomes remain unavailable.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from classification_workflow import (RESULTS, SEED, MODEL_ORDER, PRIMARY,
                                      CONTACT_SHARE, configurations, scores)
from features_weekly import split_arrays
from result_io import read_json, write_json, verify_saved_inputs


def save_fitted_pipeline(model, name, feature_names, labeled_players, parameters, results=RESULTS):
    import hashlib
    import joblib
    import sklearn
    directory = Path(results) / 'models'
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f'{name}.joblib'
    joblib.dump(model, path)
    manifest = {
        'pipeline_file': path.name, 'pipeline_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'feature_names': feature_names, 'labeled_players': labeled_players,
        'parameters': parameters, 'seed': SEED, 'sklearn_version': sklearn.__version__,
        'refit_scope': 'All applicable labeled players after evaluation; private outcomes unavailable',
    }
    write_json(directory / f'{name}.json', manifest)
    return manifest


def check_validation_records(data, task):
    q = task['question']
    _, _, xv, yv, _, _ = split_arrays(data['outcomes'], data['features'], q)
    val = task['validation']
    pd.testing.assert_index_equal(val.index, xv.index)
    np.testing.assert_array_equal(val.label, yv)
    for row in task['comparison'].to_dict(orient='records'):
        np.testing.assert_allclose(row['validation_auc'], roc_auc_score(yv, val[row['model']]), atol=1e-12)
        np.testing.assert_allclose(row['validation_ap'], average_precision_score(yv, val[row['model']]), atol=1e-12)
    selected = max(MODEL_ORDER, key=lambda name: task['cv_results'][name][f'mean_test_{PRIMARY[q]}'].max())
    if selected != task['selected']:
        raise ValueError('Saved selection does not match development CV.')


def refit_all_models(data, tasks, results=RESULTS, verify_existing=True):
    """Repeat fixed settings; check preserved private scores before writing models."""
    from threadpoolctl import threadpool_limits
    results = Path(results)
    reports = []
    for q, task in tasks.items():
        x, y, xv, yv, xtest, _ = split_arrays(data['outcomes'], data['features'], q)
        all_x = pd.concat([x, xv]).sort_index()
        all_y = pd.concat([y, yv]).loc[all_x.index]
        existing_path = results / f'{q}_all_model_scores.csv'
        existing = pd.read_csv(existing_path).set_index('player_id') if existing_path.exists() else None
        private = pd.DataFrame(index=xtest.index)
        for name, (model, _) in configurations(all_x.columns).items():
            model.set_params(**task['parameters'][name])
            with threadpool_limits(limits=1):
                model.fit(all_x, all_y)
                private[name] = scores(model, xtest)
            difference = None
            if verify_existing and existing is not None:
                difference = float(np.max(np.abs(private[name] - existing.loc[xtest.index, name])))
                np.testing.assert_allclose(private[name], existing.loc[xtest.index, name], atol=1e-10, rtol=0)
            save_fitted_pipeline(model, f'{q}_{name}', list(x.columns), len(all_x),
                                 task['parameters'][name], results)
            reports.append({'question': q, 'model': name, 'labeled_players': len(all_x),
                            'private_players': len(xtest), 'max_difference_from_preserved_scores': difference})
            print(f'{q} {name}: final refit verified ({len(xtest)} private scores)', flush=True)
        if existing is None:
            private.to_csv(existing_path)
            ranking = private[[task['selected']]].rename(columns={task['selected']: 'score'}).reset_index()
            ranking.sort_values(['score', 'player_id'], ascending=[False, True]).to_csv(results / f'{q}_scores.csv', index=False)
        summary = read_json(results / f'{q}.json')
        for name in MODEL_ORDER:
            summary['models'][name]['final_labeled_players'] = len(all_x)
        write_json(results / f'{q}.json', summary)
    write_json(results / 'refit_verification.json', reports)
    return pd.DataFrame(reports)


def run_evaluation(data, tasks, results=RESULTS, rerun_bootstrap=False, refit=False):
    """Read completed evaluation by default; expensive steps require explicit flags."""
    from evaluation_workflow import bootstrap
    results = Path(results)
    verify_saved_inputs(data, results)
    if refit:
        refit_all_models(data, tasks, results)
    output = {}
    for q, task in tasks.items():
        check_validation_records(data, task)
        summary = read_json(results / f'{q}.json')
        if rerun_bootstrap:
            summary['bootstrap'] = bootstrap(task['validation'].reset_index(),
                {'selected_model': task['selected'], 'recommended_contact_fraction': CONTACT_SHARE[q]})
            write_json(results / f'{q}.json', summary)
            write_json(results / f'{q}_uncertainty.json', summary['bootstrap'])
        ranking = pd.read_csv(results / f'{q}_contact_ranking.csv').rename(
            columns={'contact_recommended': 'contact'})
        expected = data['outcomes'].index[data['outcomes'].churn.isna() &
                   (data['outcomes'].eligible.eq(1) if q == 'q4' else True)]
        assert set(ranking.player_id) == set(expected) and ranking.player_id.is_unique
        assert np.isfinite(ranking.score).all() and ranking.score.is_monotonic_decreasing
        output[q] = {'summary': summary, 'ranking': ranking,
            'all_model_scores': pd.read_csv(results / f'{q}_all_model_scores.csv').set_index('player_id'),
            'contacts': pd.read_csv(results / f'{q}_contact_tradeoffs.csv'),
            'examples': pd.read_csv(results / f'{q}_player_examples.csv'),
            'uncertainty': summary['bootstrap']}
    return output
