import unittest
from analysis.decision_contract import valid_mtf, passes_mtf


class DecisionContractTests(unittest.TestCase):
    def test_invalid_consensus(self):
        for value in (None, [], "bad", {}, {"complete": 1, "mtf_consensus_pct": 65}):
            with self.subTest(value=value):
                self.assertFalse(valid_mtf(value))
        for score in (None, True, "65", float("nan"), float("inf"), -1, 101, 10**1000):
            with self.subTest(score=score):
                self.assertFalse(valid_mtf({"complete": True, "mtf_consensus_pct": score}))

    def test_threshold_boundaries(self):
        for score in (0, 35, 51.99, 52, 100):
            with self.subTest(score=score):
                report = {"complete": True, "mtf_consensus_pct": score}
                self.assertTrue(valid_mtf(report))
                self.assertEqual(passes_mtf(report, 52), score >= 52)
        self.assertFalse(passes_mtf({"complete": False, "mtf_consensus_pct": 100}, 52))
