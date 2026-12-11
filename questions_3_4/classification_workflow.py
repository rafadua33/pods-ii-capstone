"""Original equal-budget classification searches and portable saved results."""
import json
import os
from pathlib import Path
for variable in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[variable] = '1'
import numpy as np
import pandas as pd
from joblib import parallel_backend
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, ParameterSampler, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits
from features_weekly import ROOT, SEED, N_FOLDS, split_arrays

RESULTS = ROOT / 'questions_3_4/results'
N_CONFIGS = 12
MODEL_ORDER = ['logistic', 'svm', 'random_forest', 'boosting']
DISPLAY_NAMES = dict(zip(MODEL_ORDER, ['Logistic regression', 'SVM', 'Random forest', 'Boosting']))
PRIMARY = {'q3': 'roc_auc', 'q4': 'average_precision'}
CONTACT_SHARE = {'q3': .25, 'q4': .10}
BOOTSTRAPS = 1000

def log_columns(columns):
    bounded = {"p_tutorial_score", "p_days_since_signup", "p_active_days", "p_activity_types", "p_districts_visited", "eligible"}
    return [c for c in columns if c not in bounded and "_slope" not in c and "_delta" not in c and "_log_recent_vs_early" not in c and not c.startswith("w_active_days_") and not c.startswith("w_activity_types_")]

def pipeline(estimator, columns, scaled):
    steps = []
    if scaled:
        cols = log_columns(columns)
        steps.append(("meaning_based_logs", ColumnTransformer([("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one"), cols)], remainder="passthrough", verbose_feature_names_out=False)))
    steps.extend([("impute", SimpleImputer(strategy="median", keep_empty_features=True)), ("constant", VarianceThreshold())])
    if scaled:
        steps.append(("standardize", StandardScaler()))
    steps.append(("model", estimator))
    return Pipeline(steps)

def logistic():
    return LogisticRegression(alpha=1.0, l1_ratio=0, solver="lbfgs", max_iter=3000, tol=1e-4, random_state=SEED)

def scores(model, x):
    values = model.decision_function(x) if isinstance(model.named_steps["model"], SVC) else model.predict_proba(x)[:, 1]
    assert np.isfinite(values).all()
    return np.asarray(values)

def metrics(y, pred):
    return {"roc_auc": float(roc_auc_score(y, pred)), "average_precision": float(average_precision_score(y, pred))}

def configurations(columns):
    # GridSearchCV evaluates explicit lists; every family has exactly 12 candidates.
    lr = [{"model__alpha": [a], "model__l1_ratio": [r], "model__solver": ["lbfgs" if r == 0 else "newton-cd-gram"]} for a in np.logspace(-2, 3, 6) for r in [0.0, 1.0]]
    svm = [{"model__kernel": ["linear"], "model__C": [c]} for c in [.01, .1, 1, 10]]
    svm += [{"model__kernel": ["rbf"], "model__C": [c], "model__gamma": [g]} for c in [.1, 1, 10, 100] for g in ["scale", .01]]
    rf_space = {"model__max_features": ["sqrt", .5, 1.0], "model__min_samples_leaf": [2, 5, 15, 30], "model__max_depth": [8, 16, None]}
    gb_space = {"model__learning_rate": [.03, .07, .12], "model__max_leaf_nodes": [7, 15, 31], "model__max_iter": [100, 220, 350], "model__l2_regularization": [.1, 1., 10.], "model__min_samples_leaf": [20, 50]}
    sampled = lambda space: [{k: [v] for k, v in row.items()} for row in ParameterSampler(space, n_iter=N_CONFIGS, random_state=SEED)]
    return {
        "logistic": (pipeline(logistic(), columns, True), lr),
        "svm": (pipeline(SVC(probability=False, cache_size=300, random_state=SEED), columns, True), svm),
        "random_forest": (pipeline(RandomForestClassifier(n_estimators=300, n_jobs=1, random_state=SEED), columns, False), sampled(rf_space)),
        # No internal early-stopping subset: iteration count is tuned on the common folds.
        "boosting": (pipeline(HistGradientBoostingClassifier(early_stopping=False, random_state=SEED), columns, False), sampled(gb_space)),
    }

def fit_question(q, outcomes, features):
    x, y, xv, yv, _, cv = split_arrays(outcomes, features, q)
    fitted, parameters, cv_results = {}, {}, {}
    for name, (estimator, grid) in configurations(x.columns).items():
        print(f'{q} {name}: {len(grid)} settings × {len(cv)} folds', flush=True)
        search = GridSearchCV(estimator, grid, cv=cv,
            scoring={'roc_auc': 'roc_auc', 'average_precision': 'average_precision'},
            refit=PRIMARY[q], n_jobs=4, return_train_score=True, error_score='raise')
        with parallel_backend('threading'), threadpool_limits(limits=1):
            search.fit(x, y)
        fitted[name], parameters[name] = search.best_estimator_, search.best_params_
        cv_results[name] = pd.DataFrame(search.cv_results_)
    cv_best = {name: result[f'mean_test_{PRIMARY[q]}'].max()
               for name, result in cv_results.items()}
    selected = max(MODEL_ORDER, key=cv_best.get)  # Frozen before validation.
    validation = pd.DataFrame({'label': yv})
    comparison = []
    with threadpool_limits(limits=1):
        for name in MODEL_ORDER:
            validation[name] = scores(fitted[name], xv)
            train = metrics(y, scores(fitted[name], x))
            val = metrics(yv, validation[name])
            comparison.append({'model': name, 'cv_primary': cv_best[name],
                'validation_auc': val['roc_auc'], 'validation_ap': val['average_precision'],
                'train_auc': train['roc_auc'], 'train_ap': train['average_precision'],
                'selected_by_cv': name == selected})
    return {'question': q, 'selected': selected, 'parameters': parameters,
            'comparison': pd.DataFrame(comparison), 'validation': validation,
            'cv_results': cv_results}

def explore_training(data):
    outcomes, features = data['outcomes'], data['features']
    single, groups, bins = [], [], []
    for q in ['q3', 'q4']:
        x, y, _, _, _, cv = split_arrays(outcomes, features, q)
        signals = ({'Recent active days (negative)': -x.w_active_days_recent2,
                    'Recent minutes (negative)': -x.w_minutes_played_recent2,
                    'Launch hours (negative)': -x.p_hours_played} if q == 'q3' else
                   {'Limited-item views (8 weeks)': x.w_limited_views_total8,
                    'Shop visits (8 weeks)': x.w_shop_visits_total8,
                    'Crew minutes (8 weeks)': x.w_crew_minutes_total8,
                    'Recent minutes': x.w_minutes_played_recent2,
                    'Premium peers (8 weeks)': x.w_premium_peers_total8})
        for name, score in signals.items():
            single.append({'question': q, 'score': name, 'prevalence': y.mean(), **metrics(y, score)})
        columns_by_group = {'launch_only': [c for c in x if c.startswith('p_')],
                            'weekly_only': [c for c in x if c.startswith('w_')],
                            'combined': list(x.columns)}
        for name, columns in columns_by_group.items():
            with parallel_backend('threading'), threadpool_limits(limits=1):
                scores_cv = cross_validate(pipeline(logistic(), columns, True), x[columns], y,
                    cv=cv, scoring={'roc_auc': 'roc_auc', 'average_precision': 'average_precision'},
                    n_jobs=4, error_score='raise')
            groups.append({'question': q, 'features': name,
                           'CV AUC': scores_cv['test_roc_auc'].mean(),
                           'CV AP': scores_cv['test_average_precision'].mean()})
        column = 'w_active_days_recent2' if q == 'q3' else 'w_limited_views_total8'
        frame = pd.DataFrame({'value': x[column], 'outcome': y,
                              'bin': pd.qcut(x[column], 5, duplicates='drop')})
        grouped = frame.groupby('bin', observed=True).agg(median=('value', 'median'),
                   rate=('outcome', 'mean'), players=('outcome', 'size')).reset_index()
        grouped['question'] = q
        bins.append(grouped)
    return pd.DataFrame(single), pd.DataFrame(groups), pd.concat(bins, ignore_index=True)


def save_classification(task, data, results=RESULTS):
    """Save the same candidate/fold, validation, and parameter records as before."""
    from result_io import read_json, write_json
    results = Path(results)
    results.mkdir(parents=True, exist_ok=True)
    q = task['question']
    x, y, xv, yv, xtest, _ = split_arrays(data['outcomes'], data['features'], q)
    path = results / f'{q}.json'
    summary = read_json(path) if path.exists() else {}
    old_scores = results / f'{q}_validation_scores.csv'
    if old_scores.exists():
        old = pd.read_csv(old_scores).set_index('player_id')
        if not np.allclose(old.loc[task['validation'].index], task['validation'], atol=1e-10, rtol=0):
            for key in ['bootstrap', 'recommended_validation_contact', 'private_contact_projection']:
                summary.pop(key, None)
    models = {}
    for name, frame in task['cv_results'].items():
        frame.to_csv(results / f'{q}_{name}_cv.csv', index=False)
        best = frame[f'mean_test_{PRIMARY[q]}'].idxmax()
        models[name] = {'best_params': task['parameters'][name],
                        'best_cv_primary': float(frame.loc[best, f'mean_test_{PRIMARY[q]}']),
                        'best_index': int(best)}
        # Search spaces are explicit finite candidate lists, preserving budget/order.
        candidates = configurations(x.columns)[name][1]
        write_json(results / f'{q}_{name}_search_space.json', candidates)
    summary.update({
        'question': q, 'primary_metric': PRIMARY[q], 'selected_model': task['selected'],
        'selection_basis': 'Highest mean development five-fold CV primary metric; no validation selection',
        'seed': SEED, 'train_players': len(x), 'validation_players': len(xv),
        'test_players': len(xtest), 'training_prevalence': float(y.mean()),
        'validation_prevalence': float(yv.mean()),
        'labeled_prevalence': float(pd.concat([y, yv]).mean()), 'feature_count': x.shape[1],
        'feature_names': list(x.columns), 'n_candidates_per_family': N_CONFIGS,
        'n_folds': N_FOLDS, 'recommended_contact_fraction': CONTACT_SHARE[q],
        'models': models, 'validation_metrics': task['comparison'].to_dict(orient='records'),
    })
    task['comparison'].to_csv(results / f'{q}_model_comparison.csv', index=False)
    task['validation'].to_csv(old_scores)
    write_json(path, summary)


def run_classification(data, results=RESULTS, rerun=False):
    """Load verified completed searches by default; rerun=True repeats all 480 fits."""
    from result_io import load_task, verify_saved_inputs
    verify_saved_inputs(data, results)
    if rerun:
        for q in ['q3', 'q4']:
            task = fit_question(q, data['outcomes'], data['features'])
            save_classification(task, data, results)
    return {q: load_task(q, results) for q in ['q3', 'q4']}


def run_eda(data, results=RESULTS, rerun=False):
    """Load the existing training-only checks; optionally repeat the six fixed-L2 CVs."""
    from result_io import read_json, verify_saved_inputs
    verify_saved_inputs(data, results)
    results = Path(results)
    if rerun:
        single, groups, bins = explore_training(data)
        # Keep the established saved-results field names.
        single.rename(columns={'score': 'feature_score'}).to_csv(results / 'development_single_features.csv', index=False)
        groups.rename(columns={'CV AUC': 'cv_auc', 'CV AP': 'cv_ap'}).to_csv(results / 'development_feature_groups.csv', index=False)
        bins.to_csv(results / 'eda_bins.csv', index=False)
    single = pd.read_csv(results / 'development_single_features.csv').rename(columns={'feature_score': 'score'})
    groups = pd.read_csv(results / 'development_feature_groups.csv').rename(columns={'cv_auc': 'CV AUC', 'cv_ap': 'CV AP'})
    if (results / 'eda_bins.csv').exists():
        bins = pd.read_csv(results / 'eda_bins.csv')
    else:
        bins = pd.read_csv(results / 'development_bins.csv')
        bins = bins.loc[((bins.question == 'q3') & (bins.feature == 'w_active_days_recent2')) |
                        ((bins.question == 'q4') & (bins.feature == 'w_limited_views_total8'))].copy()
    return {'single_features': single, 'feature_groups': groups, 'training_bins': bins,
            'audit': read_json(results / 'data_audit.json'),
            'outcome_structure': read_json(results / 'development_outcome_structure.json')}
