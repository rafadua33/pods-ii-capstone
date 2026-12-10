"""Paired raw/logged XGBoost search on B development predictors only."""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import sklearn
import xgboost
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.model_selection import ParameterSampler
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer
from xgboost import XGBRegressor

from regression_workflow import SEED, transform_columns, rmse, write_csv

PARAMETER_SPACE = dict(n_estimators=[200,500,800], max_depth=[2,3,5],
    learning_rate=[.03,.05,.1], min_child_weight=[1,5,10],
    subsample=[.8,1.], colsample_bytree=[.8,1.], reg_lambda=[1,10])


def sample_configurations(n_iter=30):
    return list(ParameterSampler(PARAMETER_SPACE,n_iter=n_iter,random_state=SEED))


def xgb_preprocessing(features, logs):
    indices=[features.index(f) for f in logs]
    return make_pipeline(FunctionTransformer(transform_columns,kw_args={'log_indices':indices}),
                         SimpleImputer(strategy='median',keep_empty_features=True))


def xgb_estimator(params):
    return XGBRegressor(**params,objective='reg:squarederror',eval_metric='rmse',
        tree_method='hist',device='cpu',random_state=SEED,n_jobs=2,verbosity=0)


def search_xgboost(X,y,folds,preprocessing,configs,progress=None):
    cache=[]
    for train,valid in folds:
        prep=clone(preprocessing).fit(X[train],y[train])
        a,b=prep.transform(X[train]),prep.transform(X[valid])
        assert np.isfinite(a).all() and np.isfinite(b).all()
        cache.append((train,valid,a,b))
    results=[]
    for candidate,params in enumerate(configs):
        prediction=np.full(len(y),np.nan);fold_rows=[]
        for k,(train,valid,a,b) in enumerate(cache):
            model=xgb_estimator(params).fit(a,y[train])
            prediction[valid]=model.predict(b)
            fold_rows.append(dict(candidate=candidate,fold=k,n_train=len(train),n_valid=len(valid),
                train_rmse=rmse(y[train],model.predict(a)),validation_rmse=rmse(y[valid],prediction[valid])))
        assert np.isfinite(prediction).all()
        errors=[r['validation_rmse'] for r in fold_rows]
        result=dict(candidate=candidate,params=params,prediction=prediction,folds=fold_rows,
            pooled_rmse=rmse(y,prediction),mean_fold_rmse=float(np.mean(errors)),
            sd_fold_rmse=float(np.std(errors,ddof=1)),
            mean_training_rmse=float(np.mean([r['train_rmse'] for r in fold_rows])))
        results.append(result)
        if progress is not None:progress(result)
    # Exact ties prefer fewer/depth-limited trees, then the reproducible candidate order.
    best=min(results,key=lambda r:(r['pooled_rmse'],r['params']['max_depth'],
                                   r['params']['n_estimators'],r['candidate']))
    return best,results


def run_xgboost(data,approved_logs,out,n_iter=30):
    out=Path(out);models_dir=out/'models';models_dir.mkdir(exist_ok=True)
    features=[f for f in data['features'] if f not in ('odometer_miles','riding_hours')]
    assert len(features)==39
    X=data['X'][:,[data['features'].index(f) for f in features]];y=data['y']
    configs=sample_configurations(n_iter)
    (out/'xgboost_search_configurations.json').write_text(json.dumps(dict(
        seed=SEED,total_possible_configurations=648,sampled_configurations=configs,
        parameter_space=PARAMETER_SPACE,search_type='randomized without replacement',
        fixed_parameters=xgb_estimator({}).get_params()),indent=2)+'\n')
    tuning,folds,summaries,oof,importance,results=[],[],[],[],[],{}
    for variant,logs in [('raw',[]),('expanded_logs',[f for f in approved_logs if f in features])]:
        prep=xgb_preprocessing(features,logs)
        def progress(r):
            tuning.append(dict(variant=variant,candidate=r['candidate'],**r['params'],
                pooled_rmse=r['pooled_rmse'],mean_fold_rmse=r['mean_fold_rmse'],
                sd_fold_rmse=r['sd_fold_rmse'],mean_training_rmse=r['mean_training_rmse']))
            folds.extend(dict(variant=variant,**f) for f in r['folds'])
            write_csv(out/'xgboost_tuning.csv',tuning)
            write_csv(out/'xgboost_tuning_folds.csv',folds)
            print(f"{variant} {r['candidate']+1}/{len(configs)}: CV RMSE {r['pooled_rmse']:.3f}",flush=True)
        best,grid=search_xgboost(X,y,data['folds'],prep,configs,progress)
        pipeline=make_pipeline(clone(prep),xgb_estimator(best['params']))
        pipeline.fit(X,y)
        assert pipeline[0][-1].statistics_.shape==(39,)
        key='XGBoost_'+variant
        joblib.dump(pipeline,models_dir/(key+'.joblib'))
        pipeline[-1].save_model(models_dir/(key+'.ubj'))
        restored=joblib.load(models_dir/(key+'.joblib'))
        np.testing.assert_array_equal(restored.predict(X[:20]),pipeline.predict(X[:20]))
        summary=dict(model='XGBoost',variant=variant,feature_set='B',n_features=39,
            n_log_features=len(logs),best_candidate=best['candidate'],params=best['params'],
            pooled_rmse=best['pooled_rmse'],mean_fold_rmse=best['mean_fold_rmse'],
            sd_fold_rmse=best['sd_fold_rmse'],mean_training_rmse=best['mean_training_rmse'],
            oof_r2=float(1-np.sum((y-best['prediction'])**2)/np.sum((y-y.mean())**2)),
            development_refit_players=len(y),configurations_tested=len(configs))
        summaries.append(summary)
        manifest=dict(**summary,features=features,log1p_features=logs,seed=SEED,
            pipeline_file=key+'.joblib',booster_file=key+'.ubj',target_transform='none',
            imputation_statistics=pipeline[0][-1].statistics_.tolist(),
            development_id_sha256=hashlib.sha256('\n'.join(data['ids']).encode()).hexdigest(),
            sklearn_version=sklearn.__version__,numpy_version=np.__version__,xgboost_version=xgboost.__version__,
            test_evaluated=False,refitted_on_all_labeled=False,
            note='Input raw B predictors in features order; pipeline applies any logs and fold/development-fitted imputation. No scaling or early stopping.')
        (models_dir/(key+'.json')).write_text(json.dumps(manifest,indent=2)+'\n')
        oof.extend(dict(variant=variant,player_id=i,fold=int(k),actual=float(v),
            prediction=float(p),residual=float(v-p)) for i,k,v,p in
            zip(data['ids'],data['fold_ids'],y,best['prediction']))
        importance.extend(dict(variant=variant,feature=f,normalized_gain=float(g))
                          for f,g in zip(features,pipeline[-1].feature_importances_))
        results[variant]=dict(summary=summary,predictions=best['prediction'],pipeline=pipeline,grid=grid)
    paired=[]
    for a,b in zip(results['raw']['grid'],results['expanded_logs']['grid']):
        assert a['params']==b['params'] and a['candidate']==b['candidate']
        paired.append(dict(candidate=a['candidate'],raw_rmse=a['pooled_rmse'],
            expanded_log_rmse=b['pooled_rmse'],log_minus_raw_rmse=b['pooled_rmse']-a['pooled_rmse'],
            max_absolute_prediction_difference=float(np.max(np.abs(a['prediction']-b['prediction'])))))
    for name,rows in [('xgboost_comparison',[{**s,'params':json.dumps(s['params'],sort_keys=True)} for s in summaries]),
                      ('xgboost_oof',oof),('xgboost_gain_importance',importance),('xgboost_raw_log_pairs',paired)]:
        write_csv(out/(name+'.csv'),rows)
    (out/'xgboost_summary.json').write_text(json.dumps(dict(
        comparisons=summaries,test_evaluated=False,final_model_locked=False,
        search_type='30 paired random configurations from 648 combinations; not exhaustive or globally optimal',
        caveat='Tuning and comparison reuse development folds. These are optimistic development estimates. Gain importance is exploratory and affected by correlated predictors.'
    ),indent=2)+'\n')
    return dict(comparisons=summaries,tuning=tuning,folds=folds,paired=paired,runs=results)
