import unittest
import numpy as np
from sklearn.model_selection import KFold
from q2_contributions import drop_refit

class ContributionTests(unittest.TestCase):
    def test_duplicate_predictors_have_small_individual_but_large_joint_loss(self):
        rng=np.random.default_rng(112);a=rng.normal(size=200);c=rng.normal(size=200)
        X=np.column_stack([a,a,c]);original=X.copy();y=5*a+.5*c+rng.normal(scale=.2,size=200)
        folds=list(KFold(5,shuffle=True,random_state=112).split(X));ids=np.arange(200).astype(str)
        fold_ids=np.zeros(200,dtype=int)
        for k,(_,valid) in enumerate(folds):fold_ids[valid]=k
        data=dict(X=X,y=y,features=['a','b','c'],folds=folds,ids=ids,fold_ids=fold_ids)
        trials,metrics,coefficients,predictions=drop_refit(data,data['features'],[],.05,
            {'reference':[],'omit_a':['a'],'omit_b':['b'],'omit_both':['a','b']})
        ref=trials['reference']['pooled_rmse']
        self.assertLess(abs(trials['omit_a']['pooled_rmse']-ref),.01)
        self.assertLess(abs(trials['omit_b']['pooled_rmse']-ref),.01)
        self.assertGreater(trials['omit_both']['pooled_rmse']-ref,3)
        self.assertEqual(len(predictions),800)
        self.assertEqual(len(metrics),20)
        self.assertEqual({r['feature'] for r in coefficients if r['variant']=='omit_both'},{'c'})
        np.testing.assert_array_equal(X,original)

    def test_unknown_omission_is_rejected(self):
        with self.assertRaises(ValueError):drop_refit({},['a'],[],.1,{'bad':['other']})

if __name__=='__main__':unittest.main()
