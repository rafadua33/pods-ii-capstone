"""Leakage, preprocessing, common folds, and preserved classifier checks."""
import unittest
from pathlib import Path
import shutil
import tempfile
from unittest.mock import patch
import numpy as np
import pandas as pd
from features_weekly import load_analysis, build_features, question_features, split_arrays, make_split
from classification_workflow import RESULTS, pipeline, logistic, configurations, run_classification, run_eda


class ClassificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_analysis()

    def test_future_outcomes_cannot_change_predictors(self):
        d = self.data
        players, outcomes = d['players'].copy(), d['outcomes'].copy()
        players['grand_depart'] = np.arange(len(players)) * 999
        outcomes[['churn', 'monetization']] = 1 - outcomes[['churn', 'monetization']]
        pd.testing.assert_frame_equal(d['features'], build_features(players, d['weekly'], outcomes))

    def test_player_folds_and_q4_population_match_preserved_assignments(self):
        for q, counts in [('q3', (7680, 1920, 2400, 103)), ('q4', (6095, 1524, 1889, 97))]:
            x, y, xv, yv, xtest, folds = split_arrays(self.data['outcomes'], self.data['features'], q)
            self.assertEqual((len(x), len(xv), len(xtest), x.shape[1]), counts)
            self.assertFalse(set(x.index) & set(xv.index))
            self.assertFalse((set(x.index) | set(xv.index)) & set(xtest.index))
            self.assertEqual(sorted(np.concatenate([v for _, v in folds])), list(range(len(x))))
            for train, val in folds:
                self.assertFalse(set(train) & set(val))
                self.assertEqual(set(train) | set(val), set(range(len(x))))
            pd.testing.assert_frame_equal(make_split(self.data['outcomes'], q),
                pd.read_csv(RESULTS / f'{q}_split.csv').set_index('player_id'))
            if q == 'q4':
                self.assertFalse(any('usd' in c or c == 'eligible' for c in x))
                self.assertTrue(self.data['outcomes'].loc[x.index.union(xv.index).union(xtest.index), 'eligible'].eq(1).all())

    def test_imputation_and_scaling_do_not_learn_validation_values(self):
        x = pd.DataFrame({'p_hours_played': [0., 1., np.nan], 'p_tutorial_score': [10., 20., 30.]})
        fit = pipeline(logistic(), x.columns, True).fit(x, [0, 1, 0])
        median = fit.named_steps['impute'].statistics_.copy()
        means = fit.named_steps['standardize'].mean_.copy()
        self.assertAlmostEqual(median[0], np.log1p(1) / 2)
        self.assertAlmostEqual(means[0], np.log1p(1) / 2)
        fit.predict_proba(pd.DataFrame({'p_hours_played': [1e12], 'p_tutorial_score': [99.]}))
        np.testing.assert_array_equal(median, fit.named_steps['impute'].statistics_)
        np.testing.assert_array_equal(means, fit.named_steps['standardize'].mean_)

    def test_equal_original_budgets_and_cache_does_not_fit_models(self):
        for _, grid in configurations(self.data['features'].columns).values():
            self.assertEqual(len(grid), 12)
        with patch('classification_workflow.fit_question', side_effect=AssertionError('Unexpected fit')):
            tasks = run_classification(self.data)
        self.assertEqual(tasks['q3']['selected'], 'logistic')
        self.assertEqual(tasks['q4']['selected'], 'boosting')
        for task in tasks.values():
            for frame in task['cv_results'].values():
                self.assertEqual(len(frame), 12)
                self.assertEqual(sum(c.startswith('split') and c.endswith('_test_average_precision') for c in frame), 5)

    def test_development_evidence_is_preserved(self):
        evidence = run_eda(self.data)
        structure = evidence['outcome_structure']
        self.assertEqual(structure['buyers_who_churn'], 0)
        self.assertEqual(structure['eligible_development'], 6095)
        self.assertEqual(evidence['audit']['event_payers'], 286)
        self.assertEqual(evidence['audit']['event_only_payers_through_day146'], 105)
        self.assertEqual(len(evidence['single_features']), 8)

    def test_saved_inputs_accept_git_line_endings_but_reject_changed_data(self):
        from result_io import verify_saved_inputs
        with tempfile.TemporaryDirectory(prefix='ptb-q3-q4-lf-check-') as directory:
            root = Path(directory)
            (root / 'data').mkdir()
            results = root / 'results'
            results.mkdir()
            for name in ['Players', 'Weekly', 'Outcomes']:
                original = (self.data['root'] / 'data' / f'PTB_VI_{name}.csv').read_bytes()
                (root / 'data' / f'PTB_VI_{name}.csv').write_bytes(original.replace(b'\r\n', b'\n'))
            for name in ['run_manifest.json', 'q3_split.csv', 'q4_split.csv']:
                shutil.copy2(RESULTS / name, results / name)
            lf_data = load_analysis(root)
            pd.testing.assert_frame_equal(self.data['features'], lf_data['features'])
            verify_saved_inputs(lf_data, results)
            # A valid numeric change must still invalidate the cached results.
            path = root / 'data/PTB_VI_Players.csv'
            frame = pd.read_csv(path)
            frame.loc[0, 'tutorial_score'] += 1
            frame.to_csv(path, index=False, lineterminator='\n')
            with self.assertRaisesRegex(ValueError, 'Source files differ'):
                verify_saved_inputs(load_analysis(root), results)


if __name__ == '__main__':
    unittest.main()
