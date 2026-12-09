"""Meaningful tuning checks on synthetic data; no reserved outcomes accessed."""
import unittest
import numpy as np
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from regression_workflow import evaluate_oof
from regularized_workflow import tune_regularized, fit_converged

class RegularizedTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(112)
        self.X=rng.normal(size=(120,8));self.y=2*self.X[:,0]+rng.normal(scale=2,size=120)
        self.X[::11,2]=np.nan
        self.folds=list(KFold(5,shuffle=True,random_state=112).split(self.X))
        self.prep=make_pipeline(SimpleImputer(strategy='median'),StandardScaler())

    def test_cached_fold_tuning_matches_independent_pipeline_predictions(self):
        alpha,grid,_=tune_regularized(Ridge(solver='svd'),self.X,self.y,self.folds,
            self.prep,alphas=np.logspace(-3,4,12))
        pipeline=make_pipeline(clone(self.prep),Ridge(alpha=alpha,solver='svd'))
        result,pred=evaluate_oof(pipeline,self.X,self.y,self.folds)
        np.testing.assert_allclose(pred,grid[alpha]['prediction'],rtol=1e-10,atol=1e-10)
        self.assertAlmostEqual(result['pooled_rmse'],grid[alpha]['pooled_rmse'])
        self.assertEqual(alpha,min(grid,key=lambda a:(grid[a]['pooled_rmse'],-a)))

    def test_lasso_refit_uses_all_development_rows(self):
        alpha,grid,_=tune_regularized(Lasso(tol=1e-6),self.X,self.y,self.folds,self.prep,
            alphas=np.logspace(-4,2,12))
        pipeline=make_pipeline(clone(self.prep),Lasso(alpha=alpha,tol=1e-6))
        fit_converged(pipeline,self.X,self.y)
        self.assertEqual(pipeline[0][-1].n_samples_seen_,120)
        self.assertEqual(len(pipeline[-1].coef_),8)
        self.assertTrue(np.isfinite(pipeline.predict(self.X)).all())
        self.assertEqual(grid[alpha]['coefficients'].shape,(5,8))
        independent,prediction=evaluate_oof(
            make_pipeline(clone(self.prep),Lasso(alpha=alpha,tol=1e-6,max_iter=200000)),
            self.X,self.y,self.folds)
        np.testing.assert_allclose(prediction,grid[alpha]['prediction'],atol=1e-4,rtol=1e-4)

    def test_unresolved_boundary_winner_is_not_silently_accepted(self):
        with self.assertRaisesRegex(RuntimeError,'boundary'):
            tune_regularized(Ridge(solver='svd'),self.X,np.zeros(120),self.folds,self.prep,
                alphas=np.array([1.,10.,100.]),max_expansions=1)

if __name__=='__main__':unittest.main()
