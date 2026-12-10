"""Tests for the Q5 decision page: the cost table, the exact switch points, the decision
rule, the shared posterior file, the axes and the data-use rule.

Run from the repo root:  python -m unittest discover -s questions_5 -p "test_*.py"
"""

import re
import sys
import unittest
from fractions import Fraction as F
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # the Q5 modules import each other by bare name

import decisions as dec  # noqa: E402
import league_axes as la  # noqa: E402
import provisional_posteriors as pp  # noqa: E402

# The studio's table (spec p.6). Rows: true type; columns: encourage, retain, warn, terminate.
SPEC_COSTS = [[0, 1, 5, 30], [4, 0, 18, 100], [6, 10, 0, 20], [24, 30, 10, 0]]


class CostTableTests(unittest.TestCase):
    def test_costs_match_the_spec(self):
        self.assertEqual(dec.TYPES, ("normie", "pro", "cheater", "griefer"))
        self.assertEqual(dec.ACTIONS, ("encourage", "retain", "warn", "terminate"))
        np.testing.assert_array_equal(dec.COSTS, np.array(SPEC_COSTS, dtype=float))

    def test_every_type_has_a_zero_cost_action(self):
        # The review-list argument (expected cost = value of learning the type) rests on this.
        self.assertTrue(np.all(dec.COSTS.min(axis=1) == 0))


class SwitchPointTests(unittest.TestCase):
    """Exact fractions, re-derived by hand from the table (each crossing of two cost lines)."""

    EXPECTED = {
        ("normie", "pro"): [(0, F(1, 5), "encourage"), (F(1, 5), 1, "retain")],
        ("pro", "cheater"): [(0, F(1, 2), "retain"), (F(1, 2), F(7, 10), "encourage"), (F(7, 10), 1, "warn")],
        ("normie", "cheater"): [(0, F(5, 11), "encourage"), (F(5, 11), 1, "warn")],
        ("normie", "griefer"): [(0, F(5, 19), "encourage"), (F(5, 19), F(5, 7), "warn"), (F(5, 7), 1, "terminate")],
        ("pro", "griefer"): [(0, F(2, 5), "retain"), (F(2, 5), F(1, 2), "encourage"),
                             (F(1, 2), F(41, 46), "warn"), (F(41, 46), 1, "terminate")],
    }

    def test_pairwise_switch_points_are_exact(self):
        for (a, b), expected in self.EXPECTED.items():
            with self.subTest(pair=f"{a} vs {b}"):
                got = [(s.low, s.high, s.action) for s in dec.pairwise_policy(a, b)]
                self.assertEqual(got, [(F(lo), F(hi), act) for lo, hi, act in expected])


class DecisionRuleTests(unittest.TestCase):
    def test_never_terminate_without_griefing_evidence(self):
        # Warn beats terminate for normies, pros and cheaters alike, so no mix of them
        # can make termination cheapest. Check random mixes plus the pure types.
        rng = np.random.default_rng(112)
        P = np.zeros((20_003, 4))
        P[:20_000, :3] = rng.dirichlet(np.ones(3) * 0.3, size=20_000)
        P[20_000:, :3] = np.eye(3)
        actions = dec.choose_actions(P)
        self.assertNotIn(dec.ACTIONS.index("terminate"), set(actions.tolist()))

    def test_action_minimises_expected_cost(self):
        rng = np.random.default_rng(112)
        P = rng.dirichlet(np.ones(4), size=5_000)
        actions = dec.choose_actions(P)
        E = dec.expected_costs(P)
        np.testing.assert_allclose(E[np.arange(len(P)), actions], E.min(axis=1))


class SharedPosteriorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.league_ids, cls.data = la.load_league()
        cls.ids, cls.P = dec.load_posteriors(pp.POSTERIOR_FILE)

    def test_posteriors_are_probabilities_in_league_row_order(self):
        # load_posteriors already rejects rows that do not sum to 1; check order and coverage.
        np.testing.assert_array_equal(self.ids, self.league_ids)
        np.testing.assert_allclose(self.P.sum(axis=1), 1.0, atol=1e-5)
        self.assertTrue(np.all(self.P >= 0))

    def test_rate_axes_are_logged_smoothed_rates(self):
        axes = la.build_axes(self.data)
        for name, rate in la.smoothed_rates(self.data).items():
            with self.subTest(axis=name):
                np.testing.assert_allclose(axes[name], np.log(rate))
        self.assertTrue(all(np.all(np.isfinite(axes[a])) for a in la.AXES))

    def test_smoothing_strength_is_validated(self):
        for bad in (0, -1, float("nan")):
            with self.subTest(m_enc=bad), self.assertRaises(ValueError):
                la.smoothed_rates(self.data, m_enc=bad)


class DataUseTests(unittest.TestCase):
    def test_no_q5_module_reads_the_held_back_files(self):
        # Q5 may use only the League file; Players, Weekly and Outcomes belong to other questions.
        forbidden = re.compile(r"PTB_VI_(Players|Weekly|Outcomes)")
        for path in sorted(HERE.glob("*.py")):
            if path.name == Path(__file__).name:
                continue
            with self.subTest(module=path.name):
                self.assertIsNone(forbidden.search(path.read_text()))


if __name__ == "__main__":
    unittest.main()
