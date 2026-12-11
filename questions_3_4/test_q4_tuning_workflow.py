"""Check the preserved extra search against its original executed results."""
import ast
import unittest
from unittest.mock import patch
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import ParameterSampler
from features_weekly import load_analysis
from classification_workflow import RESULTS, run_classification
from q4_tuning_workflow import expanded_parameters, run_q4_tuning
from result_io import read_json


class Q4TuningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_analysis()
        cls.baseline = run_classification(cls.data)['q4']
        with patch('q4_tuning_workflow.RandomizedSearchCV.fit', side_effect=AssertionError('Unexpected fit')):
            cls.tuning = run_q4_tuning(cls.data, cls.baseline)

    def test_same_40_candidates_and_200_successful_fold_scores(self):
        cv = self.tuning['cv_results']
        candidates = list(ParameterSampler(expanded_parameters(), n_iter=40, random_state=42))
        self.assertEqual([ast.literal_eval(p) for p in cv.params], candidates)
        self.assertEqual(len(cv), 40)
        self.assertEqual(sum(cv[f'split{k}_test_score'].notna().sum() for k in range(5)), 200)
        best = cv.loc[cv.mean_test_score.idxmax()]
        self.assertEqual(ast.literal_eval(best.params), self.tuning['summary']['best_parameters'])

    def test_new_artifacts_match_the_existing_experiment(self):
        frozen = read_json(RESULTS.parent / 'analysis_decisions.json')['q4_followup']
        current = self.tuning['summary']
        self.assertEqual(current['best_parameters'], frozen['best_parameters'])
        for stage in ['original', 'expanded']:
            for metric, expected in frozen[stage].items():
                self.assertAlmostEqual(current[stage][metric], expected, places=12)
        np.testing.assert_allclose(current['paired_validation_ap_change_interval'],
            frozen['paired_validation_ap_change_interval'], atol=1e-12)

    def test_validation_metrics_and_contact_regressions_are_visible(self):
        val = self.tuning['validation']
        for row, column in [(0, 'original'), (1, 'expanded')]:
            result = self.tuning['comparison'].iloc[row]
            self.assertAlmostEqual(result['Validation AP'], average_precision_score(val.label, val[column]))
            self.assertAlmostEqual(result['Validation AUC'], roc_auc_score(val.label, val[column]))
        contacts = self.tuning['contacts']
        self.assertEqual(contacts.loc['Original', 'tp'], 105)
        self.assertEqual(contacts.loc['Expanded', 'tp'], 102)
        self.assertLess(self.tuning['summary']['paired_validation_ap_change_interval'][0], 0)
        self.assertGreater(self.tuning['summary']['paired_validation_ap_change_interval'][1], 0)
        self.assertTrue(self.data['outcomes'].loc[val.index, 'eligible'].eq(1).all())

    def test_expanded_private_ranking_covers_only_eligible_players(self):
        ranking = self.tuning['ranking']
        expected = self.data['outcomes'].index[self.data['outcomes'].churn.isna() & self.data['outcomes'].eligible.eq(1)]
        self.assertEqual(set(ranking.player_id), set(expected))
        self.assertTrue(ranking.player_id.is_unique and ranking.score.is_monotonic_decreasing)
        self.assertTrue(np.isfinite(ranking.score).all())
        self.assertEqual(len(ranking), 1889)
        self.assertEqual(ranking.contact.sum(), 189)


if __name__ == '__main__':
    unittest.main()
