import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from final_evaluation import score_predictions,input_matrix,evaluate_locked_test,digest

class FinalEvaluationTests(unittest.TestCase):
    def test_metrics_and_zero_attempt_handling(self):
        metrics=score_predictions(np.array([1.,2.,3.]),np.array([1.,2.,2.]))
        self.assertAlmostEqual(metrics['rmse'],np.sqrt(1/3))
        self.assertAlmostEqual(metrics['r2'],.5)
        matrix=input_matrix([{'challenges_attempted':'0','challenges_failed':'0','tutorial_score':'50'},
                             {'challenges_attempted':'4','challenges_failed':'1','tutorial_score':'60'}],
                             ['tutorial_score','challenges_succeeded'])
        self.assertTrue(np.isnan(matrix[0,1]));self.assertEqual(matrix[1,1],.75)

    def test_cached_evaluation_never_reloads_model_or_target_values_and_detects_changes(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);out=root/'questions_1_2/results';(out/'models').mkdir(parents=True)
            (root/'data').mkdir();source=root/'data/PTB_VI_Players.csv'
            source.write_text('No target values in this cached-result fixture')
            model=out/'models/final_lasso_development.joblib'
            model.write_text('Not a loadable model: cache must not try to deserialize it')
            predictions=out/'final_test_predictions.csv'
            predictions.write_text('player_id,actual,lasso_prediction\np1,1,1\n')
            lock=out/'final_model_lock.json'
            lock.write_text(json.dumps(dict(frozen_pipeline_sha256=digest(model),source_csv_sha256=digest(source))))
            result={'lock_sha256':digest(lock),'predictions_sha256':digest(predictions),'saved':True}
            (out/'final_test_summary.json').write_text(json.dumps(result))
            a,rows=evaluate_locked_test(root);self.assertTrue(a['saved']);self.assertEqual(len(rows),1)
            predictions.write_text('modified')
            with self.assertRaisesRegex(RuntimeError,'artifacts changed'):evaluate_locked_test(root)

if __name__=='__main__':unittest.main()
