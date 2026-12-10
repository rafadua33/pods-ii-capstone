"""Run: .venv/bin/python -m unittest discover -s questions_1_2 -p 'test_*.py'."""
from pathlib import Path
import unittest
import numpy as np
from sklearn.dummy import DummyRegressor
from regression_workflow import load_development, evaluate_oof, single_predictor_pipeline, rmse

ROOT = Path(__file__).resolve().parents[1]

class WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_development(ROOT)

    def test_preserves_eda_test_and_development_membership(self):
        import csv
        with (ROOT/'data/PTB_VI_Players.csv').open(newline='') as f:
            rows = list(csv.DictReader(f))
        labeled = np.array([i for i,r in enumerate(rows) if r['grand_depart'].strip()])
        shuffled = np.random.default_rng(112).permutation(labeled)
        expected = [rows[i]['player_id'] for i in shuffled[8640:]]
        self.assertEqual(self.data['test_ids'].tolist(), expected)
        self.assertEqual(self.data['ids'].tolist(), [rows[i]['player_id'] for i in shuffled[:8640]])
        self.assertFalse(set(self.data['ids']) & set(expected))
        self.assertFalse(set(self.data['hidden_ids']) & set(self.data['ids']))
        self.assertNotIn('y_test', self.data)
        self.assertNotIn('player_id', self.data['features'])
        self.assertNotIn('grand_depart', self.data['features'])

    def test_folds_cover_once_and_repeat_deterministically(self):
        again = load_development(ROOT)
        seen = np.zeros(8640, dtype=int)
        for (train, valid), (train2, valid2) in zip(self.data['folds'],again['folds']):
            self.assertFalse(set(train) & set(valid))
            np.testing.assert_array_equal(train,train2)
            np.testing.assert_array_equal(valid,valid2)
            seen[valid] += 1
        np.testing.assert_array_equal(seen, np.ones(8640))

    def test_success_rate_and_zero_attempts(self):
        d = self.data
        a = d['X'][:,d['features'].index('challenges_attempted')]
        f = d['X'][:,d['features'].index('challenges_failed')]
        r = d['X'][:,d['features'].index('challenges_succeeded')]
        np.testing.assert_allclose(r[a>0],1-f[a>0]/a[a>0])
        self.assertTrue(np.isnan(r[a==0]).all())

    def test_mean_baseline_is_fold_specific(self):
        X = np.arange(6.)[:,None]; y = np.array([0.,1.,2.,30.,40.,50.])
        folds = [(np.arange(3),np.arange(3,6)),(np.arange(3,6),np.arange(3))]
        result, predictions = evaluate_oof(DummyRegressor(),X,y,folds)
        np.testing.assert_allclose(predictions[:3],40.)
        np.testing.assert_allclose(predictions[3:],1.)
        self.assertAlmostEqual(result['pooled_rmse'],rmse(y,predictions))

    def test_imputer_and_scaler_do_not_learn_validation_values(self):
        X = np.array([[1.],[3.],[np.nan],[1000000.]])
        pipe = single_predictor_pipeline(logged=True).fit(X[:3], np.array([1.,2.,3.]))
        expected = np.median(np.log1p([1.,3.]))
        self.assertAlmostEqual(pipe.named_steps['simpleimputer'].statistics_[0],expected)
        scale_mean = pipe.named_steps['standardscaler'].mean_.copy()
        self.assertTrue(np.isfinite(pipe.predict(X[3:])).all())
        np.testing.assert_array_equal(pipe.named_steps['standardscaler'].mean_,scale_mean)

    def test_full_ols_keeps_all_inputs_and_uses_identical_folds(self):
        import tempfile, json, csv
        from regression_workflow import compare_full_ols
        original = self.data['X'].copy()
        approved = json.loads((ROOT/'questions_1_2/transformation_decisions.json').read_text())
        with tempfile.TemporaryDirectory() as out:
            result = compare_full_ols(self.data, approved['log1p_features'], out)
            self.assertEqual([r['n_features'] for r in result['comparisons']], [41,41])
            self.assertEqual([r['n_log_features'] for r in result['comparisons']], [7,37])
            for variant, prediction in result['predictions'].items():
                self.assertTrue(np.isfinite(prediction).all())
                errors = [r for r in result['fold_metrics'] if r['variant'] == variant]
                for fold, (_, valid) in enumerate(self.data['folds']):
                    self.assertAlmostEqual(errors[fold]['rmse'], rmse(self.data['y'][valid], prediction[valid]))
            with (Path(out)/'ols_coefficients.csv').open() as f:
                coefs = list(csv.DictReader(f))
            self.assertEqual(len(coefs), 41*5*2)
            self.assertFalse(json.loads((Path(out)/'ols_summary.json').read_text())['test_evaluated'])
        np.testing.assert_array_equal(original,self.data['X'])

    def test_approved_reductions_preserve_folds_and_only_drop_named_inputs(self):
        import tempfile, json, csv
        from regression_workflow import compare_full_ols, compare_approved_reductions
        approved = json.loads((ROOT/'questions_1_2/transformation_decisions.json').read_text())
        original = self.data['X'].copy()
        with tempfile.TemporaryDirectory() as out:
            full = compare_full_ols(self.data, approved['log1p_features'], out)
            reduced = compare_approved_reductions(self.data, approved['log1p_features'], full, out)
            for label, count, drops in [('A',40,{'odometer_miles'}),('B',39,{'odometer_miles','riding_hours'})]:
                trial = reduced['results'][label]
                self.assertEqual([r['n_features'] for r in trial['comparisons']],[count,count])
                for variant, pred in trial['predictions'].items():
                    self.assertEqual(len(pred),8640)
                    for fold,(_,valid) in enumerate(self.data['folds']):
                        metric = next(r for r in trial['fold_metrics'] if r['variant']==variant and r['fold']==fold)
                        self.assertAlmostEqual(metric['rmse'],rmse(self.data['y'][valid],pred[valid]))
                features = {r['feature'] for r in trial['stability']}
                self.assertEqual(features,set(self.data['features'])-drops)
                self.assertTrue({'activities_completed','spokes_earned'} <= features)
                summary = json.loads((Path(out)/('ols_'+label+'_summary.json')).read_text())
                self.assertFalse(summary['test_evaluated'])
            self.assertEqual(len(reduced['comparisons']),6)
        np.testing.assert_array_equal(original,self.data['X'])

if __name__ == '__main__':
    unittest.main()
