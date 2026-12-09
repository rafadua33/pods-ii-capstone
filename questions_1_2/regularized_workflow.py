"""Tune B-feature LASSO/Ridge using development folds, then refit on development."""
import hashlib
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, Ridge

from regression_workflow import (
    EXISTING_LOG_FEATURES, SEED, full_ols_pipeline, rmse, write_csv,
)


def fit_converged(estimator, X, y):
    """Retry LASSO at a larger iteration limit; never accept nonconvergence."""
    for limit in (20000, 200000):
        model = estimator[-1] if hasattr(estimator, 'steps') else estimator
        if isinstance(model, Lasso):
            model.set_params(max_iter=limit)
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter('always', ConvergenceWarning)
            estimator.fit(X, y)
        failed = any(issubclass(w.category, ConvergenceWarning) for w in captured)
        for w in captured:
            if not issubclass(w.category, ConvergenceWarning):
                warnings.warn(str(w.message), w.category)
        if not failed:
            return estimator
    raise RuntimeError('LASSO failed to converge after 200,000 iterations; results not accepted.')


def tune_regularized(estimator, X, y, folds, preprocessing, alphas=None, max_expansions=4):
    """Cache training-fold preprocessing, evaluate penalties, expand boundary winners."""
    alphas = np.logspace(-4, 4, 40) if alphas is None else np.asarray(alphas, dtype=float)
    if len(alphas) < 3 or np.any(alphas <= 0):
        raise ValueError('At least three positive penalties are required.')
    cache = []
    for train, valid in folds:
        prep = clone(preprocessing).fit(X[train], y[train])
        a, b = prep.transform(X[train]), prep.transform(X[valid])
        assert np.isfinite(a).all() and np.isfinite(b).all()
        cache.append((train, valid, a, b))
    evaluated = {}
    for expansion in range(max_expansions+1):
        # Large-to-small penalties enable a safe warm start within each training fold.
        pending = sorted(set(float(a) for a in alphas)-set(evaluated), reverse=True)
        work = {a: dict(prediction=np.full(len(y),np.nan), coefficients=[], fold_metrics=[]) for a in pending}
        for k, (train, valid, a_train, a_valid) in enumerate(cache):
            model = clone(estimator)
            if isinstance(model, Lasso):
                model.set_params(warm_start=True)
            for alpha in pending:
                model.set_params(alpha=alpha)
                fit_converged(model,a_train,y[train])
                prediction = model.predict(a_valid)
                work[alpha]['prediction'][valid] = prediction
                work[alpha]['coefficients'].append(model.coef_.copy())
                work[alpha]['fold_metrics'].append(dict(fold=k,n_train=len(train),n_valid=len(valid),
                    rmse=rmse(y[valid],prediction),nonzero_coefficients=int(np.count_nonzero(model.coef_)),
                    n_iter=int(model.n_iter_) if isinstance(model,Lasso) else None))
        for alpha, result in work.items():
            assert np.isfinite(result['prediction']).all()
            result['coefficients'] = np.array(result['coefficients'])
            result['pooled_rmse'] = rmse(y,result['prediction'])
            result['mean_fold_rmse'] = float(np.mean([r['rmse'] for r in result['fold_metrics']]))
            result['sd_fold_rmse'] = float(np.std([r['rmse'] for r in result['fold_metrics']],ddof=1))
            evaluated[alpha] = result
        # Prefer the stronger penalty for an exact RMSE tie.
        best = min(evaluated,key=lambda a:(evaluated[a]['pooled_rmse'],-a))
        low, high = min(evaluated),max(evaluated)
        if low < best < high:
            return best,evaluated,expansion
        if expansion == max_expansions:
            raise RuntimeError('Penalty optimum remains at a boundary after range expansion; review before accepting.')
        if best == low:
            alphas = np.logspace(np.log10(low)-2,np.log10(low),11)[:-1]
        else:
            alphas = np.logspace(np.log10(high),np.log10(high)+2,11)[1:]
    raise AssertionError('Unreachable')


def run_regularized(data, approved_logs, out):
    out=Path(out); models_dir=out/'models';models_dir.mkdir(exist_ok=True)
    selected=[j for j,f in enumerate(data['features']) if f not in ('odometer_miles','riding_hours')]
    features=[data['features'][j] for j in selected]
    X=data['X'][:,selected]; y=data['y']
    assert len(features)==39
    summaries, curves, fold_curves, stability, final_coefficients, oof_rows = [],[],[],[],[],[]
    runs={}
    selected_fold_coefficients=[]
    for variant, logs in [('original_7_logs',EXISTING_LOG_FEATURES),('approved_37_logs',approved_logs)]:
        logs=[f for f in logs if f in features]
        preprocessing=full_ols_pipeline(features,logs)[:-1]
        for name, estimator in [('LASSO',Lasso(tol=1e-6,selection='cyclic',random_state=SEED)),
                                ('Ridge',Ridge(solver='svd'))]:
            key=name+'_'+variant
            print('Tuning',key,flush=True)
            alpha, grid, expansions=tune_regularized(estimator,X,y,data['folds'],preprocessing)
            best=grid[alpha]
            pipeline=full_ols_pipeline(features,logs)
            pipeline.steps[-1]=('regressor',clone(estimator).set_params(alpha=alpha))
            fit_converged(pipeline,X,y)
            assert int(pipeline.named_steps['standardscaler'].n_samples_seen_)==len(y)
            coefficient=pipeline[-1].coef_
            scales=pipeline.named_steps['standardscaler'].scale_
            means=pipeline.named_steps['standardscaler'].mean_
            transformed_intercept=float(pipeline[-1].intercept_-np.sum(coefficient*means/scales))
            path=models_dir/(key+'.joblib')
            joblib.dump(pipeline,path)
            check=joblib.load(path)
            np.testing.assert_allclose(check.predict(X[:20]),pipeline.predict(X[:20]))
            summary=dict(model=name,variant=variant,feature_set='B',n_features=len(features),
                n_log_features=len(logs),alpha=float(alpha),pooled_rmse=best['pooled_rmse'],
                mean_fold_rmse=best['mean_fold_rmse'],sd_fold_rmse=best['sd_fold_rmse'],
                oof_r2=float(1-np.sum((y-best['prediction'])**2)/np.sum((y-y.mean())**2)),
                final_nonzero_coefficients=int(np.count_nonzero(coefficient)),
                development_refit_players=len(y),grid_expansions=expansions,penalties_tested=len(grid),
                final_standardized_intercept=float(pipeline[-1].intercept_),
                final_transformed_input_intercept=transformed_intercept)
            summaries.append(summary)
            for a,result in sorted(grid.items()):
                curves.append(dict(model=name,variant=variant,alpha=a,pooled_rmse=result['pooled_rmse'],
                    mean_fold_rmse=result['mean_fold_rmse'],sd_fold_rmse=result['sd_fold_rmse'],selected=a==alpha))
                fold_curves.extend(dict(model=name,variant=variant,alpha=a,**r) for r in result['fold_metrics'])
            for j,f in enumerate(features):
                b=best['coefficients'][:,j]
                selected_fold_coefficients.extend(dict(model=name,variant=variant,alpha=float(alpha),
                    fold=k,feature=f,standardized_coefficient=float(value),nonzero=bool(value!=0))
                    for k,value in enumerate(b))
                stability.append(dict(model=name,variant=variant,feature=f,
                    selected_folds=int(np.count_nonzero(b)),total_folds=len(b),
                    coefficient_mean=float(b.mean()),coefficient_sd=float(b.std(ddof=1)),
                    sign_changes=bool(b.min()<0<b.max()),development_refit_coefficient=float(coefficient[j])))
                final_coefficients.append(dict(model=name,variant=variant,feature=f,logged=f in logs,
                    standardized_coefficient=float(coefficient[j]),
                    transformed_input_coefficient=float(coefficient[j]/scales[j]),
                    nonzero=bool(coefficient[j]!=0)))
            oof_rows.extend(dict(model=name,variant=variant,player_id=i,fold=int(k),
                actual=float(v),prediction=float(p),residual=float(v-p)) for i,k,v,p in
                zip(data['ids'],data['fold_ids'],y,best['prediction']))
            manifest=dict(**summary,features=features,log1p_features=logs,target_transform='none',
                input_order='features',pipeline_file=path.name,seed=SEED,
                development_id_sha256=hashlib.sha256('\n'.join(data['ids']).encode()).hexdigest(),
                sklearn_version=sklearn.__version__,numpy_version=np.__version__,
                test_evaluated=False,refitted_on_all_labeled=False,
                note='Load with regression_workflow importable. Input raw 39-column predictors in listed order; pipeline transforms, imputes and scales.')
            (models_dir/(key+'.json')).write_text(json.dumps(manifest,indent=2)+'\n')
            runs[key]=dict(summary=summary,predictions=best['prediction'],pipeline=pipeline)
            print(f"{key}: alpha={alpha:.6g}; CV RMSE={best['pooled_rmse']:.4f}; refit nonzero={np.count_nonzero(coefficient)}",flush=True)
    for name,rows in [('regularized_comparison',summaries),('regularized_tuning',curves),
                      ('regularized_tuning_folds',fold_curves),('regularized_stability',stability),
                      ('regularized_refit_coefficients',final_coefficients),
                      ('regularized_fold_coefficients',selected_fold_coefficients),('regularized_oof',oof_rows)]:
        write_csv(out/(name+'.csv'),rows)
    (out/'regularized_summary.json').write_text(json.dumps(dict(
        status='Four candidates tuned and refitted on development; no final model locked or test evaluated',
        feature_set='B',features=features,comparisons=summaries,test_evaluated=False,
        selection_rule='Minimum pooled OOF RMSE; stronger alpha for exact ties',
        caveat='Same development folds used for tuning and comparison. Selected scores are optimistic development estimates, not nested-CV or final test estimates.'
    ),indent=2)+'\n')
    return dict(comparisons=summaries,curves=curves,stability=stability,coefficients=final_coefficients,runs=runs)
