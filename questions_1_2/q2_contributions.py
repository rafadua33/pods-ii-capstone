"""Development-only correlations and fixed-lambda drop/refit experiments."""
import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.linear_model import Lasso
from regression_workflow import load_development,full_ols_pipeline,rmse,write_csv
from regularized_workflow import fit_converged

TOP_FIVE=('tutorial_score','hours_played','active_days','competitive_hours','practice_drills')
ENGAGEMENT=TOP_FIVE[1:]


def drop_refit(data,features,logs,alpha,omissions):
    """All fits use training-fold preprocessing and fixed alpha; no tuning."""
    results={};fold_rows=[];coefficient_rows=[];prediction_rows=[]
    for label,dropped in omissions.items():
        if not set(dropped)<=set(features):raise ValueError('Unknown omitted predictor')
        kept=[f for f in features if f not in dropped]
        X=data['X'][:,[data['features'].index(f) for f in kept]]
        pipeline=full_ols_pipeline(kept,[f for f in logs if f in kept])
        pipeline.steps[-1]=('regressor',Lasso(alpha=alpha,tol=1e-6,max_iter=20000,selection='cyclic'))
        oof=np.full(len(data['y']),np.nan);metrics=[]
        for k,(train,valid) in enumerate(data['folds']):
            fitted=fit_converged(clone(pipeline),X[train],data['y'][train])
            oof[valid]=fitted.predict(X[valid])
            metrics.append(dict(variant=label,fold=k,n_train=len(train),n_valid=len(valid),
                                rmse=rmse(data['y'][valid],oof[valid])))
            coefficient_rows.extend(dict(variant=label,fold=k,feature=f,
                standardized_coefficient=float(b)) for f,b in zip(kept,fitted[-1].coef_))
        assert np.isfinite(oof).all()
        results[label]=dict(omitted=list(dropped),retained=kept,predictions=oof,
            pooled_rmse=rmse(data['y'],oof),mean_fold_rmse=float(np.mean([r['rmse'] for r in metrics])),
            sd_fold_rmse=float(np.std([r['rmse'] for r in metrics],ddof=1)),folds=metrics)
        fold_rows.extend(metrics)
        prediction_rows.extend(dict(variant=label,player_id=i,fold=int(k),actual=float(y),prediction=float(p))
            for i,k,y,p in zip(data['ids'],data['fold_ids'],data['y'],oof))
    return results,fold_rows,coefficient_rows,prediction_rows


def run_contributions(root):
    root=Path(root);out=root/'questions_1_2/results';q2=out/'q2'
    lock_path=out/'final_model_lock.json';lock=json.loads(lock_path.read_text())
    frozen=out/lock['frozen_pipeline_file'];hash_before=hashlib.sha256(frozen.read_bytes()).hexdigest()
    assert hash_before==lock['frozen_pipeline_sha256']
    model=joblib.load(frozen);data=load_development(root)
    assert hashlib.sha256('\n'.join(data['ids']).encode()).hexdigest()==lock['development_id_sha256']
    features=lock['features'];logs=lock['log1p_features']
    # Describe correlations on the exact transformed/imputed development inputs.
    X=data['X'][:,[data['features'].index(f) for f in features]]
    transformed=model[:-1].transform(X)
    top=transformed[:,[features.index(f) for f in TOP_FIVE]]
    pearson=np.corrcoef(top,rowvar=False);spearman=spearmanr(top).statistic
    pairs=[dict(feature_a=TOP_FIVE[i],feature_b=TOP_FIVE[j],pearson=float(pearson[i,j]),spearman=float(spearman[i,j]))
           for i in range(5) for j in range(i+1,5)]
    omissions={'reference':[]}
    omissions.update({'omit_'+f:[f] for f in TOP_FIVE})
    omissions['omit_four_engagement']=list(ENGAGEMENT)
    trials,folds,coefficients,predictions=drop_refit(data,features,logs,lock['alpha'],omissions)
    reference=trials['reference'];comparison=[]
    reference_folds={r['fold']:r['rmse'] for r in reference['folds']}
    for label,result in trials.items():
        differences=[r['rmse']-reference_folds[r['fold']] for r in result['folds']]
        comparison.append(dict(variant=label,omitted=', '.join(result['omitted']) or 'None',
            n_retained=len(result['retained']),pooled_rmse=result['pooled_rmse'],
            rmse_increase=result['pooled_rmse']-reference['pooled_rmse'],
            mean_paired_fold_increase=float(np.mean(differences)),
            sd_paired_fold_increase=float(np.std(differences,ddof=1)),
            folds_worse_than_reference=sum(v>0 for v in differences),
            mean_fold_rmse=result['mean_fold_rmse'],sd_fold_rmse=result['sd_fold_rmse']))
    for r in folds:r['rmse_increase_vs_reference']=r['rmse']-reference_folds[r['fold']]
    # Confirm the fresh reference agrees with the selected-lambda saved OOF fit to numerical tolerance.
    import csv
    with (out/'regularized_oof.csv').open(newline='') as f:
        saved={r['player_id']:float(r['prediction']) for r in csv.DictReader(f)
               if r['model']=='LASSO' and r['variant']=='approved_37_logs'}
    np.testing.assert_allclose(reference['predictions'],[saved[i] for i in data['ids']],rtol=1e-5,atol=1e-3)
    q2.mkdir(exist_ok=True)
    for name,rows in [('top_five_correlations',pairs),('drop_refit_comparison',comparison),
                      ('drop_refit_folds',folds),('drop_refit_coefficients',coefficients),
                      ('drop_refit_oof',predictions)]:write_csv(q2/(name+'.csv'),rows)
    assert hashlib.sha256(frozen.read_bytes()).hexdigest()==hash_before
    provenance=dict(alpha=lock['alpha'],development_players=8640,test_outcomes_used=False,
        locked_model_changed=False,frozen_pipeline_sha256=hash_before,
        omission_sets=omissions,refits=35,lambda_retuned=False,
        definition='Increase in pooled development out-of-fold RMSE after dropping specified inputs and refitting all remaining coefficients at fixed alpha.',
        limitations='Conditional on remaining predictors, transformations and fixed lambda. Other engagement proxies remain, even in the four-feature group ablation. Differences are not additive or causal; selected development folds are not independent final evaluation.')
    (q2/'contribution_summary.json').write_text(json.dumps(provenance,indent=2)+'\n')
    return dict(pairs=pairs,pearson=pearson,spearman=spearman,comparison=comparison,
                folds=folds,trials=trials,coefficients=coefficients,provenance=provenance)


def run_all_omissions(root):
    """195 one-input omissions plus five reference fits, for Q2 only."""
    root=Path(root);out=root/'questions_1_2/results';q2=out/'q2';q2.mkdir(exist_ok=True)
    lock_path=out/'final_model_lock.json';lock=json.loads(lock_path.read_text())
    frozen=out/lock['frozen_pipeline_file'];hash_before=hashlib.sha256(frozen.read_bytes()).hexdigest()
    assert hash_before==lock['frozen_pipeline_sha256']
    data=load_development(root)
    assert hashlib.sha256('\n'.join(data['ids']).encode()).hexdigest()==lock['development_id_sha256']
    omissions={'reference':[],**{'omit_'+f:[f] for f in lock['features']}}
    trials,folds,coefficients,predictions=drop_refit(data,lock['features'],lock['log1p_features'],lock['alpha'],omissions)
    reference=trials['reference']
    baseline={r['fold']:r['rmse'] for r in reference['folds']}
    import csv
    with (q2/'locked_lasso_coefficients.csv').open(newline='') as f:
        coefficient_summary={r['feature']:r for r in csv.DictReader(f)}
    ranking=[]
    for feature in lock['features']:
        label='omit_'+feature;r=trials[label]
        changes=[v['rmse']-baseline[v['fold']] for v in r['folds']]
        c=coefficient_summary[feature]
        ranking.append(dict(feature=feature,omitted_model_rmse=r['pooled_rmse'],
            reference_rmse=reference['pooled_rmse'],rmse_increase=r['pooled_rmse']-reference['pooled_rmse'],
            mean_paired_fold_increase=float(np.mean(changes)),sd_paired_fold_increase=float(np.std(changes,ddof=1)),
            minimum_fold_increase=float(min(changes)),maximum_fold_increase=float(max(changes)),
            folds_worse_than_reference=sum(v>0 for v in changes),
            frozen_standardized_coefficient=float(c['standardized_coefficient']),selected_folds=int(c['selected_folds']),
            **{f'fold_{i}_rmse_increase':float(v) for i,v in enumerate(changes)}))
    ranking.sort(key=lambda r:(-r['rmse_increase'],r['feature']))
    for i,r in enumerate(ranking):
        r['rank']=i+1
        r['absolute_change_below_0_01_points']=abs(r['rmse_increase'])<.01
    for r in folds:r['rmse_increase_vs_reference']=r['rmse']-baseline[r['fold']]
    for name,rows in [('all_omission_ranking',ranking),('all_omission_folds',folds),
                      ('all_omission_coefficients',coefficients),('all_omission_oof',predictions)]:
        write_csv(q2/(name+'.csv'),rows)
    assert len(ranking)==39 and len(folds)==200
    assert all(len(trials['omit_'+f]['retained'])==38 for f in lock['features'])
    np.testing.assert_allclose(reference['pooled_rmse'],81.4636284805018,atol=1e-3,rtol=0)
    assert hashlib.sha256(frozen.read_bytes()).hexdigest()==hash_before
    provenance=dict(alpha=lock['alpha'],reference_rmse=reference['pooled_rmse'],omitted_predictors=39,
        omission_refits=195,reference_refits=5,development_players=8640,test_outcomes_used=False,
        frozen_pipeline_sha256=hash_before,locked_model_changed=False,lambda_retuned=False,
        definition='Pooled held-out development RMSE increase after one model input is removed and the remaining 38 are refitted at fixed lambda.',
        limitation='Conditional incremental predictive value, not causal importance or a share of variance. Engineered and correlated proxies remain. Fold spread is descriptive; overlapping training folds are not independent. Small changes may be numerical or sampling variation.')
    (q2/'all_omission_summary.json').write_text(json.dumps(provenance,indent=2)+'\n')
    return dict(ranking=ranking,folds=folds,trials=trials,provenance=provenance)
