"""Fast synthetic checks for paired search, fold isolation and development refit."""
import unittest
import numpy as np
from sklearn.base import clone
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from regression_workflow import evaluate_oof
from xgboost_workflow import sample_configurations,xgb_preprocessing,xgb_estimator,search_xgboost

class XGBoostTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(112)
        self.X=rng.lognormal(size=(80,4));self.y=self.X[:,0]**.5+2*self.X[:,1]+rng.normal(size=80)
        self.X[::9,2]=np.nan
        self.features=['a','b','c','d']
        self.folds=list(KFold(5,shuffle=True,random_state=112).split(self.X))
        self.configs=[dict(n_estimators=5,max_depth=2,learning_rate=.1,min_child_weight=1,
            subsample=.8,colsample_bytree=1.,reg_lambda=1),
            dict(n_estimators=8,max_depth=3,learning_rate=.1,min_child_weight=1,
            subsample=1.,colsample_bytree=1.,reg_lambda=10)]

    def test_sampling_reproducible_distinct_and_spans_parameters(self):
        a=sample_configurations();self.assertEqual(a,sample_configurations())
        self.assertEqual(len(a),30)
        self.assertEqual(len({tuple(sorted(p.items())) for p in a}),30)
        for name in a[0]:self.assertGreater(len({p[name] for p in a}),1)

    def test_cached_preprocessing_matches_fold_pipeline_and_keeps_source(self):
        original=self.X.copy()
        for logs in [[],['a','b']]:
            prep=xgb_preprocessing(self.features,logs)
            best,grid=search_xgboost(self.X,self.y,self.folds,prep,self.configs)
            self.assertEqual([r['params'] for r in grid],self.configs)
            result,pred=evaluate_oof(make_pipeline(clone(prep),xgb_estimator(best['params'])),
                                    self.X,self.y,self.folds)
            np.testing.assert_array_equal(pred,best['prediction'])
            self.assertAlmostEqual(result['pooled_rmse'],best['pooled_rmse'])
            final=make_pipeline(clone(prep),xgb_estimator(best['params'])).fit(self.X,self.y)
            transformed=final[0][0].transform(self.X)
            np.testing.assert_allclose(final[0][-1].statistics_,np.nanmedian(transformed,axis=0))
            self.assertTrue(np.isfinite(final.predict(self.X)).all())
        np.testing.assert_array_equal(original,self.X)

if __name__=='__main__':unittest.main()
