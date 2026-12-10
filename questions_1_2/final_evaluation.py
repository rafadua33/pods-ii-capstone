"""Lock the selected development fit and evaluate the reserved test set once."""
import csv
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from regression_workflow import load_development, rmse, write_csv


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def score_predictions(actual,prediction):
    actual=np.asarray(actual);prediction=np.asarray(prediction)
    if actual.shape!=prediction.shape or not np.isfinite(actual).all() or not np.isfinite(prediction).all():
        raise ValueError('Matching finite outcomes and predictions required.')
    return dict(rmse=rmse(actual,prediction),
                r2=float(1-np.sum((actual-prediction)**2)/np.sum((actual-actual.mean())**2)),
                mae=float(np.mean(np.abs(actual-prediction))))


def input_matrix(rows,features):
    matrix=[]
    for row in rows:
        values=[]
        for feature in features:
            if feature=='challenges_succeeded':
                attempted=float(row['challenges_attempted']);failed=float(row['challenges_failed'])
                values.append(1-failed/attempted if attempted>0 else np.nan)
            else:
                values.append(float(row[feature]) if row[feature].strip() else np.nan)
        matrix.append(values)
    return np.array(matrix,dtype=float)


def evaluate_locked_test(root):
    root=Path(root);out=root/'questions_1_2/results'
    source=root/'data/PTB_VI_Players.csv'
    source_model=out/'models/LASSO_approved_37_logs.joblib'
    source_manifest=out/'models/LASSO_approved_37_logs.json'
    lock_path=out/'final_model_lock.json'
    result_path=out/'final_test_summary.json';predictions_path=out/'final_test_predictions.csv'
    frozen_model=out/'models/final_lasso_development.joblib'
    if lock_path.exists():
        lock=json.loads(lock_path.read_text())
        if digest(frozen_model)!=lock['frozen_pipeline_sha256'] or digest(source)!=lock['source_csv_sha256']:
            raise RuntimeError('Locked model or source CSV changed. Existing evaluation cannot be replaced.')
        if result_path.exists():
            result=json.loads(result_path.read_text())
            if result['lock_sha256']!=digest(lock_path) or result['predictions_sha256']!=digest(predictions_path):
                raise RuntimeError('Saved test artifacts changed; refusing to replace them.')
            with predictions_path.open(newline='') as f:predictions=list(csv.DictReader(f))
            return result,predictions
    else:
        data=load_development(root) # Only development outcomes are exposed by this loader.
        manifest=json.loads(source_manifest.read_text())
        model=joblib.load(source_model)
        assert manifest['feature_set']=='B' and manifest['n_features']==39
        assert manifest['alpha']==0.30702906297578497 and model[-1].alpha==manifest['alpha']
        assert model.named_steps['standardscaler'].n_samples_seen_==8640
        assert manifest['target_transform']=='none'
        development_hash=hashlib.sha256('\n'.join(data['ids']).encode()).hexdigest()
        assert manifest['development_id_sha256']==development_hash
        assert not set(data['ids']) & set(data['test_ids'])
        frozen_model.parent.mkdir(exist_ok=True)
        shutil.copyfile(source_model,frozen_model)
        lock=dict(locked_at_utc=datetime.now(timezone.utc).isoformat(),model='LASSO',feature_set='B',
            alpha=manifest['alpha'],features=manifest['features'],log1p_features=manifest['log1p_features'],
            target_transform='none',interactions=[],development_players=8640,reserved_test_players=960,
            development_mean=float(data['y'].mean()),test_player_ids=data['test_ids'].tolist(),
            development_id_sha256=development_hash,source_csv_sha256=digest(source),
            source_manifest_sha256=digest(source_manifest),frozen_pipeline_sha256=digest(frozen_model),
            frozen_pipeline_file='models/'+frozen_model.name,
            selection_reason='User selected expanded-log B LASSO on development CV; interactions/XGBoost did not improve CV RMSE',
            no_further_tuning_on_test=True)
        # Persist model/feature/lambda decisions before loading numeric test outcomes.
        with lock_path.open('x') as f:json.dump(lock,f,indent=2);f.write('\n')
    model=joblib.load(frozen_model)
    with source.open(newline='') as f:rows=list(csv.DictReader(f))
    lookup={r['player_id']:r for r in rows}
    assert len(lookup)==len(rows)
    test_rows=[lookup[i] for i in lock['test_player_ids']]
    assert len(test_rows)==960
    X=input_matrix(test_rows,lock['features'])
    actual=np.array([float(r['grand_depart']) for r in test_rows])
    prediction=model.predict(X) # Predict only; no fitting or preprocessing updates.
    baseline=np.full(len(actual),lock['development_mean'])
    model_scores=score_predictions(actual,prediction);baseline_scores=score_predictions(actual,baseline)
    predictions=[dict(player_id=r['player_id'],actual=float(a),lasso_prediction=float(p),
        baseline_prediction=float(b),residual=float(a-p)) for r,a,p,b in zip(test_rows,actual,prediction,baseline)]
    write_csv(predictions_path,predictions)
    result=dict(evaluated_at_utc=datetime.now(timezone.utc).isoformat(),test_players=len(actual),
        model='Locked expanded-log B LASSO',alpha=lock['alpha'],lasso=model_scores,mean_baseline=baseline_scores,
        cv_rmse=81.4636284805018,cv_r2=0.7094405041055831,
        rmse_reduction_vs_baseline=baseline_scores['rmse']-model_scores['rmse'],
        relative_rmse_reduction_vs_baseline=1-model_scores['rmse']/baseline_scores['rmse'],
        lock_sha256=digest(lock_path),predictions_sha256=digest(predictions_path),
        frozen_pipeline_sha256=digest(frozen_model),refitted_on_all_labeled=False,
        policy='Final held-out evaluation. Do not tune, select features, or change preprocessing using these outcomes. Reopening the notebook loads saved evaluation results.')
    with result_path.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    return result,predictions
