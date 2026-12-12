"""Tests for Q5 page 1 (workstream C): the cross-check axes, the data-use rule and
the files page 1 hands over (outliers, cross-check posteriors and summary).

Run from the repo root:
    python -m unittest discover -s questions_5 -p "test_*.py"
The output tests need `python questions_5/structure_workflow.py` to have run first.
"""
import csv
import json
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # the Q5 modules import each other by bare name

import decisions as dec  # noqa: E402
import league_axes as la  # noqa: E402
import league_features as lf  # noqa: E402
import structure_workflow as sw  # noqa: E402

C_FILES = ('league_features.py', 'structure_workflow.py', 'structure_figures.py', 'structure_examples.py')


class CrosscheckAxesTests(unittest.TestCase):
    """league_features.py builds the CROSS-CHECK model's axes (not the shared model's)."""

    @classmethod
    def setUpClass(cls):
        cls.ids, cls.raw = lf.load_league()
        cls.Z, cls.A, _ = lf.build_axes(cls.raw)

    def test_league_shape_and_logic(self):
        self.assertEqual(len(self.ids), 12000)
        self.assertEqual(len(self.raw), 40)
        self.assertTrue(all(lf.check_logic(self.raw).values()))

    def test_axes_are_finite_and_standardised(self):
        self.assertEqual(self.Z.shape, (12000, len(lf.AXES)))
        self.assertTrue(np.isfinite(self.Z).all())
        np.testing.assert_allclose(self.Z.mean(0), 0, atol=1e-9)
        np.testing.assert_allclose(self.Z.std(0), 1, atol=1e-9)

    def test_speed_curve_has_no_bend(self):
        t, r = self.A['technique'], self.A['speed_excess']
        typical = r <= 2 * r.std()
        dec_ = np.digitize(t, np.quantile(t, np.linspace(.1, .9, 9)))
        meds = [np.median(r[(dec_ == d) & typical]) for d in range(10)]
        self.assertLess(max(abs(m) for m in meds), 0.1, meds)

    def test_no_axis_uses_held_out_columns(self):
        for axis, cols in lf.AXIS_COLUMNS.items():
            self.assertFalse(set(cols) & set(lf.FORBIDDEN_AXIS_COLUMNS), f'{axis} uses a held-out column')
        raw = {k: v.copy() for k, v in self.raw.items()}
        rng = np.random.default_rng(0)
        for c in lf.FORBIDDEN_AXIS_COLUMNS:
            raw[c] = rng.permutation(raw[c])
        np.testing.assert_allclose(lf.build_axes(raw)[0], self.Z)

    def test_voluntary_exits_ignore_disconnects(self):
        raw = {k: v.copy() for k, v in self.raw.items()}
        raw['peer_early_exits'] += 5      # five extra lag-caused exits each...
        raw['peer_disconnects'] += 5      # ...counted as disconnects too
        np.testing.assert_allclose(lf.build_axes(raw)[1]['voluntary_exits'], self.A['voluntary_exits'])

    def test_crosscheck_mapping_precedence(self):
        m = np.zeros((5, len(lf.AXES)))
        tech, speed = lf.AXES.index('technique'), lf.AXES.index('speed_excess')
        tox = [lf.AXES.index(a) for a in ('voluntary_exits', 'contact', 'blocking')]
        m[1, tech] = 1.5
        m[2, speed] = 2.0
        m[3, tox] = 2.5
        m[4, tech] = m[4, speed] = 1.5                  # skilled AND fast-for-skill -> cheater
        self.assertEqual(list(sw.crosscheck_map(m)), ['normie', 'pro', 'cheater', 'griefer', 'cheater'])


class DataRuleTests(unittest.TestCase):
    def test_league_only(self):
        for name in C_FILES:
            src = (HERE / name).read_text()
            # Names built at run time so this file passes test_decisions' scan of every Q5 module.
            for other in ('PTB_VI_' + n for n in ('Players', 'Weekly', 'Outcomes')):
                self.assertNotIn(other, src, f'{name} must not read {other} (spec p.5)')

    def test_page_1_never_writes_the_shared_posteriors(self):
        for name in C_FILES:
            src = (HERE / name).read_text()
            self.assertNotIn('write_posteriors', src, f'{name} must not write the shared posterior file')
            self.assertNotIn('pp.main(', src)


class OutputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        out = HERE / 'output'
        if not (out / 'q5_outliers.csv').exists():
            raise unittest.SkipTest('run questions_5/structure_workflow.py first')
        with (out / 'q5_outliers.csv').open() as f:
            cls.outliers = list(csv.DictReader(f))
        cls.numbers = json.loads((out / 'q5_structure.json').read_text())
        cls.summary = json.loads((out / 'q5_crosscheck_summary.json').read_text())
        cls.league_ids, _ = la.load_league()

    def test_outlier_file_matches_spec(self):
        self.assertEqual(list(self.outliers[0]), ['player_id', 'dbscan_cluster', 'is_outlier'])
        self.assertEqual(len(self.outliers), 12000)
        self.assertEqual([r['player_id'] for r in self.outliers], list(self.league_ids))
        for r in self.outliers:
            self.assertEqual(r['is_outlier'] == '1', int(r['dbscan_cluster']) == -1)
        n = sum(r['is_outlier'] == '1' for r in self.outliers)
        self.assertEqual(n, self.numbers['dbscan']['value']['n_noise'])

    def test_dbscan_record_has_required_keys(self):
        d = self.numbers['dbscan']['value']
        for key in ('min_samples', 'eps', 'eps_rule', 'n_clusters', 'n_noise', 'noise_by_shared_label'):
            self.assertIn(key, d)
        self.assertEqual(d['min_samples'], 2 * len(la.AXES))
        self.assertEqual(sum(d['noise_by_shared_label'].values()), d['n_noise'])

    def test_crosscheck_posteriors_load_through_decisions(self):
        ids, P = dec.load_posteriors(sw.CROSSCHECK_POSTERIORS)   # raises on any format problem
        self.assertEqual(list(ids), list(self.league_ids))
        np.testing.assert_allclose(P.sum(1), 1, atol=1e-6)

    def test_crosscheck_summary_has_every_key(self):
        for key in ('label_agreement', 'action_agreement', 'label_crosstab', 'regret_shared_if_crosscheck_true',
                    'regret_crosscheck_if_shared_true', 'groups'):
            self.assertIn(key, self.summary)
        groups = ('pro in both', 'crosscheck pro, shared normie', 'shared pro, crosscheck normie', 'normie in both')
        self.assertEqual(set(self.summary['groups']), set(groups))
        for g in groups:
            for key in ('players', 'win_rate', 'repeat_invites_per_encounter', 'practice_share', 'technique',
                        'shared_actions'):
                self.assertIn(key, self.summary['groups'][g])
        self.assertIn('crosscheck', self.numbers)


if __name__ == '__main__':
    unittest.main()
