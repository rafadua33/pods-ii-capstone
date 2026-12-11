"""Scoring, private coverage, final-refit preservation, and notebook checks."""
import unittest
import numpy as np
import pandas as pd
import nbformat
from sklearn.metrics import average_precision_score, roc_auc_score
from features_weekly import load_analysis
from classification_workflow import RESULTS, MODEL_ORDER, run_classification
from evaluation_workflow import contact_stats
from classification_evaluation import run_evaluation
from result_io import read_json


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_analysis()
        cls.tasks = run_classification(cls.data)
        cls.final = run_evaluation(cls.data, cls.tasks)

    def test_rank_cutoff_accounting_and_chance_baselines(self):
        stats = contact_stats([1, 0, 0, 1], [3, 3, 2, 1], .5)
        self.assertEqual((stats['contacted'], stats['tp'], stats['fp'], stats['fn'], stats['tn']), (2, 1, 1, 1, 1))
        for task in self.tasks.values():
            y = task['validation'].label
            self.assertAlmostEqual(roc_auc_score(y, np.ones(len(y))), .5)
            self.assertAlmostEqual(average_precision_score(y, np.ones(len(y))), y.mean())

    def test_original_rankings_and_every_family_have_complete_scores(self):
        for q, size in [('q3', 2400), ('q4', 1889)]:
            result = self.final[q]
            ranking = result['ranking']
            self.assertEqual(len(ranking), size)
            self.assertEqual(ranking.contact.sum(), 600 if q == 'q3' else 189)
            self.assertTrue(ranking.player_id.is_unique and ranking.score.is_monotonic_decreasing)
            all_scores = result['all_model_scores']
            self.assertEqual(list(all_scores.columns), MODEL_ORDER)
            self.assertTrue(np.isfinite(all_scores.to_numpy()).all())
            np.testing.assert_allclose(ranking.score, all_scores.loc[ranking.player_id, self.tasks[q]['selected']], atol=1e-12)
            for row in result['contacts'].itertuples():
                self.assertEqual(row.tp + row.fp, row.contacted)
                self.assertEqual(row.tp + row.fn, self.tasks[q]['validation'].label.sum())

    def test_original_refits_and_models_are_preserved(self):
        rows = pd.read_json(RESULTS / 'refit_verification.json')
        self.assertEqual(len(rows), 8)
        self.assertEqual(rows.max_difference_from_preserved_scores.max(), 0)
        for q, count in [('q3', 9600), ('q4', 7619)]:
            for name in MODEL_ORDER:
                manifest = read_json(RESULTS / 'models' / f'{q}_{name}.json')
                self.assertEqual(manifest['labeled_players'], count)
                self.assertEqual(manifest['seed'], 42)
                self.assertEqual(len(manifest['feature_names']), 103 if q == 'q3' else 97)
        self.assertTrue(read_json(RESULTS / 'layout_verification.json')['expanded_search_scores_and_parameters_identical'])

    def test_four_focused_notebooks_are_valid_and_have_successful_outputs(self):
        for name in ['01_eda.ipynb','02_classification.ipynb','03_q4_tuning.ipynb','04_final_evaluation.ipynb']:
            nb = nbformat.read(RESULTS.parent / name, as_version=4)
            nbformat.validate(nb)
            for cell in nb.cells:
                if cell.cell_type == 'code':
                    compile(cell.source, cell.id, 'exec')
                    self.assertIsNotNone(cell.execution_count)
                    self.assertFalse(any(o.output_type == 'error' for o in cell.outputs))


if __name__ == '__main__':
    unittest.main()
