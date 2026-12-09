"""Q1 development-only screening. Feature choices require human review."""
import csv
import json
from html import escape
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

SEED = 112
EXISTING_LOG_FEATURES = (
    'hours_played', 'practice_drills', 'usd_spent', 'competitive_hours',
    'challenges_failed', 'challenges_attempted', 'challenges_succeeded',
)
SECTION5_FEATURES = (*EXISTING_LOG_FEATURES, 'tutorial_score')
BOUNDED_FEATURES = {
    'days_since_signup': 'observation-window bound [0, 75]',
    'active_days': 'observation-window bound [0, 75]',
    'longest_streak': 'observation-window bound [0, 75]',
    'tutorial_score': 'bounded score [0, 100]',
    'activity_types': 'bounded count [0, 12]',
    'districts_visited': 'bounded count [0, 24]',
    'challenges_succeeded': 'proportion [0, 1]',
}


def load_development(root):
    """Reconstruct EDA assignments; do not expose reserved target values."""
    with (Path(root) / 'data/PTB_VI_Players.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    features = [c for c in rows[0] if c not in ('player_id', 'grand_depart')]
    assert len(features) == 40
    ids = np.array([r['player_id'] for r in rows])
    assert len(set(ids)) == len(ids)
    X = np.array([[float(r[c]) if r[c].strip() else np.nan for c in features] for r in rows])
    attempted = X[:, features.index('challenges_attempted')]
    failed = X[:, features.index('challenges_failed')]
    assert np.all((attempted >= 0) & (failed >= 0) & (failed <= attempted))
    rate = 1 - np.divide(failed, attempted, out=np.full(len(rows), np.nan), where=attempted > 0)
    assert np.isnan(rate[attempted == 0]).all()
    assert np.all((rate[attempted > 0] >= 0) & (rate[attempted > 0] <= 1))
    X = np.column_stack([X, rate])
    features.append('challenges_succeeded')
    labeled = np.array([i for i, r in enumerate(rows) if r['grand_depart'].strip()])
    shuffled = np.random.default_rng(SEED).permutation(labeled)
    a, b = int(.8 * len(shuffled)), int(.9 * len(shuffled))
    dev, test = shuffled[:b], shuffled[b:]
    hidden = np.array([i for i, r in enumerate(rows) if not r['grand_depart'].strip()])
    assert (len(dev), len(test), len(hidden)) == (8640, 960, 2400)
    assert not set(dev) & set(test) and not set(labeled) & set(hidden)
    # Read numeric outcomes only for development players.
    y_dev = np.array([float(rows[i]['grand_depart']) for i in dev])
    folds = list(KFold(n_splits=5, shuffle=True, random_state=SEED).split(dev))
    fold_ids = np.full(len(dev), -1)
    for k, (train, valid) in enumerate(folds):
        assert not set(train) & set(valid)
        assert (fold_ids[valid] == -1).all()
        fold_ids[valid] = k
    assert (fold_ids >= 0).all()
    return dict(X=X[dev], y=y_dev, ids=ids[dev], features=features, folds=folds,
                fold_ids=fold_ids, test_ids=ids[test], hidden_ids=ids[hidden],
                original_train_ids=ids[shuffled[:a]], original_validation_ids=ids[shuffled[a:b]])


def rmse(y, prediction):
    return float(np.sqrt(np.mean((y - prediction)**2)))


def evaluate_oof(estimator, X, y, folds):
    predictions = np.full(len(y), np.nan)
    fold_metrics = []
    for k, (train, valid) in enumerate(folds):
        fitted = clone(estimator).fit(X[train], y[train])
        predictions[valid] = fitted.predict(X[valid])
        fold_metrics.append(dict(fold=k, n_train=len(train), n_valid=len(valid),
                                 rmse=rmse(y[valid], predictions[valid])))
    assert np.isfinite(predictions).all()
    errors = [r['rmse'] for r in fold_metrics]
    return dict(pooled_rmse=rmse(y, predictions), mean_fold_rmse=float(np.mean(errors)),
                sd_fold_rmse=float(np.std(errors, ddof=1)), folds=fold_metrics), predictions


def single_predictor_pipeline(logged=False):
    # log1p is stateless; learned medians/scales remain inside every fit.
    transform = FunctionTransformer(np.log1p if logged else None)
    return make_pipeline(transform, SimpleImputer(strategy='median', keep_empty_features=True),
                         StandardScaler(), LinearRegression())


def screen_features(data):
    records, fold_records = [], []
    for j, name in enumerate(data['features']):
        values = data['X'][:, j]
        finite = values[np.isfinite(values)]
        q = np.quantile(finite, [0, .25, .5, .75, 1])
        sd = finite.std()
        skew = float(np.mean(((finite-finite.mean())/sd)**3)) if sd else 0.
        eligible = bool(q[0] >= 0 and len(np.unique(finite)) > 2)
        record = dict(feature=name, missing=int(np.isnan(values).sum()),
                      zero_proportion=float(np.mean(finite == 0)), skewness=skew,
                      minimum=float(q[0]), q25=float(q[1]), median=float(q[2]),
                      q75=float(q[3]), maximum=float(q[4]),
                      bounded=BOUNDED_FEATURES.get(name, ''), log_eligible=eligible,
                      currently_logged=name in EXISTING_LOG_FEATURES)
        results = {}
        for variant in (['raw', 'log1p'] if eligible else ['raw']):
            result, _ = evaluate_oof(single_predictor_pipeline(variant == 'log1p'),
                                    values[:, None], data['y'], data['folds'])
            results[variant] = result
            record[variant+'_rmse'] = result['pooled_rmse']
            fold_records.extend(dict(feature=name, variant=variant, **r) for r in result['folds'])
        if eligible:
            delta = record['raw_rmse'] - record['log1p_rmse']
            wins = sum(l['rmse'] < r['rmse'] for l, r in zip(results['log1p']['folds'], results['raw']['folds']))
            record.update(rmse_gain_log=delta, log_fold_wins=wins)
            # A transparent review heuristic, not a significance test or automatic selection.
            if delta >= .1 and wins >= 4:
                recommendation = 'Review log1p' if not record['currently_logged'] else 'Support existing log1p'
            elif delta <= -.1 and wins <= 1:
                recommendation = 'Review reverting to raw' if record['currently_logged'] else 'Support raw'
            else:
                recommendation = 'No consistent preference'
            if record['bounded']:
                recommendation += '; bounded feature: review separately'
        else:
            record.update(log1p_rmse=None, rmse_gain_log=None, log_fold_wins=None)
            recommendation = 'Not eligible for log1p screen'
        record['recommendation'] = recommendation
        record['review_change'] = recommendation.startswith('Review')
        records.append(record)
    return sorted(records, key=lambda r: -(r['rmse_gain_log'] or 0)), fold_records


def write_csv(path, rows):
    with Path(path).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def html_table(rows):
    keys = list(rows[0])
    def value(v):
        return f'{v:.4f}' if isinstance(v, float) else ('' if v is None else str(v))
    return ('<table><thead><tr>' + ''.join(f'<th>{escape(k)}</th>' for k in keys)
            + '</tr></thead><tbody>' + ''.join('<tr>' + ''.join(
                f'<td>{escape(value(r[k]))}</td>' for k in keys) + '</tr>' for r in rows)
            + '</tbody></table>')


def save_screen(data, records, fold_records, baseline, baseline_predictions, out):
    out = Path(out); out.mkdir(exist_ok=True)
    write_csv(out/'transformation_screen.csv', records)
    write_csv(out/'transformation_screen_folds.csv', fold_records)
    write_csv(out/'development_folds.csv', [dict(player_id=i, fold=int(k)) for i,k in zip(data['ids'],data['fold_ids'])])
    write_csv(out/'baseline_oof.csv', [dict(player_id=i, fold=int(k), actual=float(y), prediction=float(p))
              for i,k,y,p in zip(data['ids'],data['fold_ids'],data['y'],baseline_predictions)])
    report = dict(seed=SEED, development_players=len(data['y']), reserved_test_players=len(data['test_ids']),
                  hidden_players=len(data['hidden_ids']), baseline=baseline,
                  status='Screen results only; approval decisions are recorded separately in transformation_decisions.json',
                  existing_log_features=EXISTING_LOG_FEATURES)
    (out/'screen_summary.json').write_text(json.dumps(report, indent=2)+'\n')
    # Standalone HTML supports sorting even where notebook JavaScript is disabled.
    page = '''<!doctype html><meta charset="utf-8"><title>Q1 transformation review</title>
<style>body{font:14px system-ui;margin:24px}table{border-collapse:collapse}th,td{padding:8px;border:1px solid #ddd;text-align:left}th{cursor:pointer;background:#eef;position:sticky;top:0}tbody tr:nth-child(even){background:#f7f7f7}</style>
<h1>Q1 transformation review</h1><p>Development players only. Click any column heading to sort. Positive RMSE gain favors log1p. Recommendations require human review and do not alter predictors.</p>'''
    page += html_table(records)
    page += '''<script>document.querySelectorAll('th').forEach((h,i)=>h.onclick=()=>{const b=document.querySelector('tbody');const direction=h.dataset.direction==='asc'?-1:1;h.dataset.direction=direction===1?'asc':'desc';[...b.rows].sort((a,b)=>{const x=a.cells[i].textContent,y=b.cells[i].textContent;return direction*(x.trim()!==''&&y.trim()!==''&&Number.isFinite(Number(x))&&Number.isFinite(Number(y))?Number(x)-Number(y):x.localeCompare(y));}).forEach(r=>b.appendChild(r));});</script>'''
    (out/'transformation_screen.html').write_text(page)


def transform_columns(X, log_indices):
    """Stateless column-wise log1p, preserving every input column and the source."""
    result = np.asarray(X, dtype=float).copy()
    if len(log_indices):
        result[:, log_indices] = np.log1p(result[:, log_indices])
    return result


def full_ols_pipeline(features, log_features):
    unknown = set(log_features) - set(features)
    if unknown:
        raise ValueError(f'Unknown log features: {sorted(unknown)}')
    indices = [features.index(name) for name in log_features]
    return make_pipeline(
        FunctionTransformer(transform_columns, kw_args={'log_indices': indices}),
        SimpleImputer(strategy='median', keep_empty_features=True),
        StandardScaler(), LinearRegression())


def compare_full_ols(data, approved_logs, out, output_prefix="ols", model_label="Full OLS"):
    """Development-only OLS comparison; no feature selection or test access."""
    out = Path(out)
    comparisons, fold_metrics, coefficient_rows, prediction_rows = [], [], [], []
    condition_rows, residual_bins, correlation_rows, stability = [], [], [], []
    predictions = {}
    for variant, logs in [('original_7_logs', [f for f in EXISTING_LOG_FEATURES if f in data['features']]),
                          ('approved_37_logs', approved_logs)]:
        estimator = full_ols_pipeline(data['features'], logs)
        oof = np.full(len(data['y']), np.nan)
        coefs = []
        for k, (train, valid) in enumerate(data['folds']):
            model = clone(estimator).fit(data['X'][train], data['y'][train])
            oof[valid] = model.predict(data['X'][valid])
            fold_metrics.append(dict(variant=variant, fold=k,
                                     n_train=len(train), n_valid=len(valid),
                                     rmse=rmse(data['y'][valid], oof[valid])))
            prep = model[:-1].transform(data['X'][train])
            assert np.isfinite(prep).all()
            design = np.column_stack([np.ones(len(prep)), prep])
            singular = np.linalg.svd(design, compute_uv=False)
            condition_rows.append(dict(variant=variant, fold=k,
                design_rank=int(np.linalg.matrix_rank(design)), design_columns=design.shape[1],
                condition_number=float(singular[0]/singular[-1])))
            beta = model.named_steps['linearregression'].coef_
            coefs.append(beta)
            coefficient_rows.extend(dict(variant=variant, fold=k, feature=f,
                standardized_coefficient=float(b), intercept=float(model.named_steps['linearregression'].intercept_))
                for f,b in zip(data['features'], beta))
            if k == 0:
                corr = np.corrcoef(prep, rowvar=False)
                pairs = sorted([(abs(corr[i,j]), i, j) for i in range(len(data['features']))
                                for j in range(i+1, len(data['features']))], reverse=True)
                correlation_rows.extend(dict(variant=variant, feature_a=data['features'][i],
                    feature_b=data['features'][j], correlation=float(corr[i,j])) for _,i,j in pairs[:15])
        assert np.isfinite(oof).all()
        errors = [r['rmse'] for r in fold_metrics if r['variant'] == variant]
        pooled = rmse(data['y'],oof)
        comparisons.append(dict(model=model_label, variant=variant, n_features=len(data['features']),
            n_log_features=len(logs), pooled_rmse=pooled, mean_fold_rmse=float(np.mean(errors)),
            sd_fold_rmse=float(np.std(errors,ddof=1)),
            oof_r2=float(1-np.sum((data['y']-oof)**2)/np.sum((data['y']-data['y'].mean())**2))))
        prediction_rows.extend(dict(variant=variant, player_id=i, fold=int(k),actual=float(y),
            prediction=float(p), residual=float(y-p)) for i,k,y,p in zip(data['ids'],data['fold_ids'],data['y'],oof))
        coefficients = np.array(coefs)
        for j, name in enumerate(data['features']):
            b = coefficients[:,j]
            stability.append(dict(variant=variant,feature=name,coefficient_mean=float(b.mean()),
                coefficient_sd=float(b.std(ddof=1)),minimum=float(b.min()),maximum=float(b.max()),
                sign_changes=bool(b.min() < 0 < b.max())))
        # Equal-size bins use predictions, not observed target values.
        order = np.argsort(oof, kind='stable')
        for k, idx in enumerate(np.array_split(order, 10)):
            residual_bins.append(dict(variant=variant,prediction_decile=k+1,n=len(idx),
                mean_prediction=float(oof[idx].mean()),mean_residual=float((data['y'][idx]-oof[idx]).mean()),
                rmse=rmse(data['y'][idx],oof[idx])))
        predictions[variant] = oof
    for name, rows in [('ols_comparison',comparisons),('ols_folds',fold_metrics),
                       ('ols_coefficients',coefficient_rows),('ols_coefficient_stability',stability),
                       ('ols_condition',condition_rows),('ols_correlated_pairs',correlation_rows),
                       ('ols_oof',prediction_rows),('ols_residual_bins',residual_bins)]:
        write_csv(out/(name.replace('ols', output_prefix, 1)+'.csv'), rows)
    (out/(output_prefix+'_summary.json')).write_text(json.dumps(dict(
        status='Full or explicitly approved subset trial; no final feature selection or composites',
        seed=SEED,target_transform='none',features=data['features'],
        original_log_features=EXISTING_LOG_FEATURES, approved_log_features=list(approved_logs),
        comparisons=comparisons, development_players=len(data['y']), test_evaluated=False,
        caveat='Preprocessing was selected using development data; CV is a development estimate, not an independent final score.'
    ),indent=2)+'\n')
    return dict(comparisons=comparisons,fold_metrics=fold_metrics,predictions=predictions,
                condition=condition_rows,stability=stability,correlations=correlation_rows,
                residual_bins=residual_bins)


def compare_approved_reductions(data, approved_logs, full_result, out):
    """Test only explicitly approved A/B subsets, preserving original arrays/folds."""
    reductions = {'A': ['odometer_miles'], 'B': ['odometer_miles', 'riding_hours']}
    results, comparisons, paired = {}, [], []
    for label, dropped in reductions.items():
        selected = [j for j,f in enumerate(data['features']) if f not in dropped]
        subset = dict(data, X=data['X'][:,selected], features=[data['features'][j] for j in selected])
        kept_logs = [f for f in approved_logs if f not in dropped]
        # Both reference log lists must be filtered to retained columns.
        result = compare_full_ols(subset, kept_logs, out, output_prefix='ols_'+label,
                                  model_label='OLS reduction '+label)
        results[label] = result
    for label, result in [('Full', full_result), *results.items()]:
        for row in result['comparisons']:
            reference = next(r for r in full_result['comparisons'] if r['variant']==row['variant'])
            conditions = [r['condition_number'] for r in result['condition'] if r['variant']==row['variant']]
            distance = next(r for r in result['stability'] if r['variant']==row['variant'] and r['feature']=='distance_km')
            comparisons.append(dict(feature_set=label, **row,
                rmse_change_vs_full=row['pooled_rmse']-reference['pooled_rmse'],
                mean_condition_number=float(np.mean(conditions)),
                distance_coefficient_sd=distance['coefficient_sd'],
                distance_sign_changes=distance['sign_changes']))
        for row in result['fold_metrics']:
            reference = next(r for r in full_result['fold_metrics'] if r['variant']==row['variant'] and r['fold']==row['fold'])
            paired.append(dict(feature_set=label, **row, rmse_change_vs_full=row['rmse']-reference['rmse']))
    write_csv(Path(out)/'ols_reduction_comparison.csv', comparisons)
    write_csv(Path(out)/'ols_reduction_fold_changes.csv', paired)
    (Path(out)/'feature_reduction_trials.json').write_text(json.dumps(dict(
        approved_trials=reductions, status='Experimental comparisons only; no final feature set selected',
        test_evaluated=False, composites_constructed=False),indent=2)+'\n')
    return dict(results=results, comparisons=comparisons, fold_changes=paired)
