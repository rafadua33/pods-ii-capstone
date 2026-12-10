"""Fold-centered interaction trials with explicitly unpenalized parent main effects."""
import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.linear_model import Lasso
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from regression_workflow import full_ols_pipeline,write_csv,SEED
from regularized_workflow import tune_regularized,fit_converged

PAIRS={
 'practice':('tutorial_score','practice_drills'),
 'hours':('tutorial_score','hours_played'),
}

class CenteredInteractions(TransformerMixin,BaseEstimator):
    def __init__(self,pairs=()):self.pairs=pairs
    def fit(self,X,y=None):
        self.means_=np.asarray(X).mean(axis=0)
        self.n_features_in_=X.shape[1]
        return self
    def transform(self,X):
        X=np.asarray(X,dtype=float)
        terms=[(X[:,a]-self.means_[a])*(X[:,b]-self.means_[b]) for a,b in self.pairs]
        return np.column_stack([X,*terms]) if terms else X.copy()

class ParentRetainedLasso(Lasso):
    """Minimize SSE/(2n) + alpha*|penalized beta|; parent terms are unpenalized.

    Residualize against parents plus intercept, solve ordinary LASSO for remaining
    terms, then recover parent coefficients by least squares. Parent terms stay
    in the model; no artificial nonzero coefficient is imposed.
    """
    def __init__(self,alpha=1.,unpenalized_indices=(),tol=1e-6,max_iter=20000,
                 warm_start=False,random_state=SEED):
        super().__init__(alpha=alpha,tol=tol,max_iter=max_iter,warm_start=warm_start,
                         random_state=random_state,selection='cyclic')
        self.unpenalized_indices=unpenalized_indices
    def fit(self,X,y):
        X=np.asarray(X);y=np.asarray(y)
        parents=list(self.unpenalized_indices)
        penalized=[j for j in range(X.shape[1]) if j not in parents]
        cache=(self.warm_start and getattr(self,'_cached_X',None) is X
               and np.array_equal(getattr(self,'_cached_y',None),y))
        if not cache:
            U=np.column_stack([np.ones(len(X)),X[:,parents]])
            left,s,_=np.linalg.svd(U,full_matrices=False)
            rank=np.count_nonzero(s>s[0]*max(U.shape)*np.finfo(float).eps)
            Q=left[:,:rank]
            Z=X[:,penalized]
            self._residual_X=Z-Q@(Q.T@Z)
            self._residual_y=y-Q@(Q.T@y)
            self._U=U;self._Z=Z
            self._inner=Lasso(fit_intercept=False,warm_start=True,selection='cyclic')
            self._cached_X=X;self._cached_y=y.copy()
        self._inner.set_params(alpha=self.alpha,tol=self.tol,max_iter=self.max_iter,
                               random_state=self.random_state)
        self._inner.fit(self._residual_X,self._residual_y)
        beta=self._inner.coef_
        parent_beta=np.linalg.lstsq(self._U,y-self._Z@beta,rcond=None)[0]
        self.coef_=np.zeros(X.shape[1]);self.coef_[penalized]=beta;self.coef_[parents]=parent_beta[1:]
        self.intercept_=float(parent_beta[0]);self.n_features_in_=X.shape[1]
        self.n_iter_=self._inner.n_iter_;self.dual_gap_=self._inner.dual_gap_
        return self
    def __getstate__(self):
        # Persist only prediction-relevant coefficients/parameters, not training arrays.
        return {k:v for k,v in super().__getstate__().items() if not k.startswith('_cached')
                and k not in ('_residual_X','_residual_y','_U','_Z','_inner')}


def interaction_preprocessing(features,logs,pairs):
    return make_pipeline(full_ols_pipeline(features,logs)[:-2],
        CenteredInteractions(tuple((features.index(a),features.index(b)) for a,b in pairs)),
        StandardScaler())


def run_interactions(data,approved_logs,out):
    out=Path(out);models=out/'models';models.mkdir(exist_ok=True)
    features=[f for f in data['features'] if f not in ('odometer_miles','riding_hours')]
    X=data['X'][:,[data['features'].index(f) for f in features]];y=data['y']
    logs=[f for f in approved_logs if f in features]
    comparisons,curves,folds,coefs,stability,oof=[],[],[],[],[],[]
    runs={}
    for group,pairs in [('practice',[PAIRS['practice']]),('hours',[PAIRS['hours']]),('both',list(PAIRS.values()))]:
        parents=sorted({f for pair in pairs for f in pair})
        parent_indices=tuple(features.index(f) for f in parents)
        for with_terms in [False,True]:
            label=group+('_interaction' if with_terms else '_parent_control')
            used_pairs=pairs if with_terms else []
            names=features+[a+' × '+b for a,b in used_pairs]
            prep=interaction_preprocessing(features,logs,used_pairs)
            estimator=ParentRetainedLasso(unpenalized_indices=parent_indices)
            print('Tuning',label,flush=True)
            alpha,grid,expansions=tune_regularized(estimator,X,y,data['folds'],prep)
            best=grid[alpha]
            pipeline=make_pipeline(clone(prep),clone(estimator).set_params(alpha=alpha))
            fit_converged(pipeline,X,y)
            assert pipeline[0][-1].n_samples_seen_==len(y)
            joblib.dump(pipeline,models/('Interaction_'+label+'.joblib'))
            restored=joblib.load(models/('Interaction_'+label+'.joblib'))
            np.testing.assert_allclose(restored.predict(X[:20]),pipeline.predict(X[:20]))
            summary=dict(variant=label,group=group,interaction_terms=len(used_pairs),
                alpha=float(alpha),pooled_rmse=best['pooled_rmse'],mean_fold_rmse=best['mean_fold_rmse'],
                sd_fold_rmse=best['sd_fold_rmse'],
                oof_r2=float(1-np.sum((y-best['prediction'])**2)/np.sum((y-y.mean())**2)),
                n_input_features=len(features),n_model_terms=len(names),
                unpenalized_parents=', '.join(parents),grid_expansions=expansions,
                penalties_tested=len(grid),development_refit_players=len(y),
                refit_nonzero_coefficients=int(np.count_nonzero(pipeline[-1].coef_)))
            comparisons.append(summary)
            for a,r in sorted(grid.items()):
                curves.append(dict(variant=label,alpha=a,pooled_rmse=r['pooled_rmse'],selected=a==alpha))
                folds.extend(dict(variant=label,alpha=a,**f) for f in r['fold_metrics'])
            for j,name in enumerate(names):
                b=best['coefficients'][:,j]
                stability.append(dict(variant=label,term=name,is_interaction=j>=len(features),
                    unpenalized=name in parents,selected_folds=int(np.count_nonzero(b)),
                    coefficient_mean=float(b.mean()),coefficient_sd=float(b.std(ddof=1)),
                    sign_changes=bool(b.min()<0<b.max()),refit_coefficient=float(pipeline[-1].coef_[j])))
                coefs.extend(dict(variant=label,fold=k,term=name,coefficient=float(v),unpenalized=name in parents)
                             for k,v in enumerate(b))
            oof.extend(dict(variant=label,player_id=i,fold=int(k),actual=float(v),prediction=float(p))
                       for i,k,v,p in zip(data['ids'],data['fold_ids'],y,best['prediction']))
            manifest=dict(**summary,features=features,model_terms=names,log1p_features=logs,
                interaction_pairs=used_pairs,parent_policy='Unpenalized main effects retained in model; coefficients are estimated, not constrained away from zero',
                target_transform='none',test_evaluated=False,seed=SEED,
                refit_coefficients=pipeline[-1].coef_.tolist(),refit_intercept=float(pipeline[-1].intercept_))
            (models/('Interaction_'+label+'.json')).write_text(json.dumps(manifest,indent=2)+'\n')
            runs[label]=dict(summary=summary,predictions=best['prediction'],pipeline=pipeline)
            print(f"{label}: alpha {alpha:.6g}; CV RMSE {best['pooled_rmse']:.4f}",flush=True)
    paired=[]
    for group in ['practice','hours','both']:
        control=runs[group+'_parent_control']['summary'];interaction=runs[group+'_interaction']['summary']
        paired.append(dict(group=group,parent_control_rmse=control['pooled_rmse'],
            interaction_rmse=interaction['pooled_rmse'],
            improvement_vs_parent_control=control['pooled_rmse']-interaction['pooled_rmse']))
    for name,rows in [('interaction_comparison',comparisons),('interaction_tuning',curves),
                      ('interaction_tuning_folds',folds),('interaction_fold_coefficients',coefs),
                      ('interaction_stability',stability),('interaction_oof',oof),('interaction_paired_controls',paired)]:
        write_csv(out/(name+'.csv'),rows)
    (out/'interaction_summary.json').write_text(json.dumps(dict(comparisons=comparisons,paired=paired,
        test_evaluated=False,final_model_locked=False,
        caveat='Same development folds reused for feature design/tuning; scores are optimistic development estimates. Parents are unpenalized, a different penalty policy from ordinary LASSO.'),indent=2)+'\n')
    return dict(comparisons=comparisons,paired=paired,stability=stability,runs=runs,curves=curves)
