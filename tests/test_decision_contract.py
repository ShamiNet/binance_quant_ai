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


class ClosedFrameTests(unittest.TestCase):
    def setUp(self):
        import pandas as pd
        self.now = pd.Timestamp("2026-12-16T05:32:00Z")
        self.frame = pd.DataFrame({"close": 100.0}, index=pd.date_range(
            end=self.now.floor("15min"), periods=35, freq="15min"))

    def test_open_candle_excluded(self):
        from analysis.decision_contract import fresh_closed_frame
        result = fresh_closed_frame(self.frame, "15m", self.now)
        self.assertEqual(len(result), 34)
        self.assertEqual(result.index[-1], self.frame.index[-2])

    def test_rejects_stale_gap_duplicate_short(self):
        import pandas as pd
        from analysis.decision_contract import fresh_closed_frame
        for frame in (self.frame.iloc[:-2], self.frame.drop(self.frame.index[5]),
                      pd.concat([self.frame, self.frame.iloc[:1]]), self.frame.tail(20)):
            with self.subTest(length=len(frame)):
                with self.assertRaises(ValueError):
                    fresh_closed_frame(frame, "15m", self.now)
