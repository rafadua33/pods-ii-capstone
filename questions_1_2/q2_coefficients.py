"""Describe the frozen Q1 LASSO; no fitting or outcome access."""
import csv
import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
from regression_workflow import write_csv


def summarize_locked_coefficients(root):
    out=Path(root)/'questions_1_2/results'
    lock_path=out/'final_model_lock.json'
    lock=json.loads(lock_path.read_text())
    frozen=out/lock['frozen_pipeline_file']
    assert hashlib.sha256(frozen.read_bytes()).hexdigest()==lock['frozen_pipeline_sha256']
    model=joblib.load(frozen)
    features=lock['features']; beta=model[-1].coef_
    assert len(features)==len(beta)==39
    assert model[-1].alpha==lock['alpha']
    assert model.named_steps['standardscaler'].n_samples_seen_==8640
    folds_path=out/'regularized_fold_coefficients.csv'
    with folds_path.open(newline='') as f:
        records=[r for r in csv.DictReader(f) if r['model']=='LASSO' and r['variant']=='approved_37_logs']
    assert len(records)==5*39
    assert all(float(r['alpha'])==lock['alpha'] for r in records)
    assert set(r['feature'] for r in records)==set(features)
    rows=[]
    for feature,coefficient in zip(features,beta):
        fold_rows=sorted([r for r in records if r['feature']==feature],key=lambda r:int(r['fold']))
        assert [int(r['fold']) for r in fold_rows]==list(range(5))
        values=np.array([float(r['standardized_coefficient']) for r in fold_rows])
        assert all((r['nonzero']=='True')==(v!=0) for r,v in zip(fold_rows,values))
        positive=int(np.sum(values>0));negative=int(np.sum(values<0));zero=int(np.sum(values==0))
        selected=positive+negative
        direction='positive' if coefficient>0 else ('negative' if coefficient<0 else 'zero (not selected)')
        agreement=(positive if coefficient>0 else negative) if coefficient!=0 else None
        rows.append(dict(feature=feature,logged=feature in lock['log1p_features'],
            standardized_coefficient=float(coefficient),absolute_coefficient=float(abs(coefficient)),
            direction=direction,selected_in_development_refit=bool(coefficient!=0),
            selected_folds=selected,selection_frequency=selected/5,
            positive_folds=positive,negative_folds=negative,zero_folds=zero,
            sign_consistent_when_selected=bool(selected>0 and not (positive and negative)),
            sign_changes=bool(positive and negative),
            folds_matching_refit_sign=agreement,
            fold_coefficient_mean=float(values.mean()),fold_coefficient_sd=float(values.std(ddof=1)),
            **{f'fold_{i}_coefficient':float(v) for i,v in enumerate(values)}))
    rows.sort(key=lambda r:(-r['absolute_coefficient'],r['feature']))
    for i,r in enumerate(rows):r['rank_among_selected']=i+1 if r['selected_in_development_refit'] else None
    assert sum(r['selected_in_development_refit'] for r in rows)==22
    assert all(r['positive_folds']+r['negative_folds']+r['zero_folds']==5 for r in rows)
    q2=out/'q2';q2.mkdir(exist_ok=True)
    write_csv(q2/'locked_lasso_coefficients.csv',rows)
    summary=dict(model='Frozen expanded-log B LASSO evaluated in Q1',alpha=lock['alpha'],
        fitted_on_players=8640,input_features=39,nonzero_refit_coefficients=22,
        development_folds=5,model_refitted=False,test_outcomes_used=False,
        frozen_pipeline_sha256=lock['frozen_pipeline_sha256'],
        lock_sha256=hashlib.sha256(lock_path.read_bytes()).hexdigest(),
        fold_coefficients_sha256=hashlib.sha256(folds_path.read_bytes()).hexdigest(),
        ranked_by='Absolute standardized coefficient of the frozen all-development refit',
        caution='Initial conditional-coefficient shortlist, not independent predictive importance or causal effects. Five overlapping CV fits at selected lambda, not nested selection stability.')
    (q2/'coefficient_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    return rows,summary
