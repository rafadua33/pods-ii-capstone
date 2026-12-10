import tempfile
import unittest
from pathlib import Path
import joblib
import numpy as np
from sklearn.base import clone
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from interaction_workflow import CenteredInteractions,ParentRetainedLasso,interaction_preprocessing
from regression_workflow import evaluate_oof
from regularized_workflow import tune_regularized,fit_converged

class InteractionTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(112)
        self.X=rng.normal(size=(120,6))
        self.y=2*self.X[:,0]+self.X[:,1]+.8*self.X[:,0]*self.X[:,1]+rng.normal(size=120)

    def test_unpenalized_parent_and_penalized_kkt_conditions(self):
        X=np.column_stack([self.X,self.X[:,0]*self.X[:,1]])
        model=ParentRetainedLasso(alpha=.15,unpenalized_indices=(0,1),tol=1e-9)
        fit_converged(model,X,self.y)
        residual=self.y-model.predict(X)
        self.assertLess(abs(residual.mean()),1e-10)
        np.testing.assert_allclose(X[:,:2].T@residual/len(X),0,atol=1e-10)
        for j in range(2,X.shape[1]):
            gradient=X[:,j]@residual/len(X)
            self.assertLessEqual(abs(gradient),.150001)
            if model.coef_[j]!=0:self.assertAlmostEqual(gradient,.15*np.sign(model.coef_[j]),places=6)
        # Penalizing everything at alpha=100 would zero these; parents remain fitted.
        high=ParentRetainedLasso(alpha=100,unpenalized_indices=(0,1)).fit(X,self.y)
        self.assertTrue(np.all(high.coef_[2:]==0))
        self.assertTrue(np.all(high.coef_[:2]!=0))

    def test_centering_uses_training_means_without_mutation(self):
        original=self.X.copy();model=CenteredInteractions(((0,1),)).fit(self.X[:80])
        transformed=model.transform(self.X[80:])
        expected=(self.X[80:,0]-self.X[:80,0].mean())*(self.X[80:,1]-self.X[:80,1].mean())
        np.testing.assert_allclose(transformed[:,-1],expected)
        np.testing.assert_array_equal(original,self.X)

    def test_tuning_warm_start_matches_fresh_fold_pipelines_and_serialization(self):
        features=[str(i) for i in range(6)]
        prep=interaction_preprocessing(features,[],[('0','1')])
        estimator=ParentRetainedLasso(unpenalized_indices=(0,1))
        folds=list(KFold(5,shuffle=True,random_state=112).split(self.X))
        alpha,grid,_=tune_regularized(estimator,self.X,self.y,folds,prep,alphas=np.logspace(-4,2,12))
        pipeline=make_pipeline(clone(prep),clone(estimator).set_params(alpha=alpha))
        score,pred=evaluate_oof(pipeline,self.X,self.y,folds)
        np.testing.assert_allclose(pred,grid[alpha]['prediction'],rtol=1e-4,atol=1e-4)
        fit_converged(pipeline,self.X,self.y)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'model.joblib';joblib.dump(pipeline,p)
            restored=joblib.load(p)
            np.testing.assert_array_equal(pipeline.predict(self.X),restored.predict(self.X))
            self.assertFalse(hasattr(restored[-1],'_cached_X'))

if __name__=='__main__':unittest.main()
