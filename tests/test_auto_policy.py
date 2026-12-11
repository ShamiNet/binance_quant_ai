import unittest
import numpy as np
from ai.auto_policy import INTERVALS, ready_at, judge


class AutoPolicyTests(unittest.TestCase):
    def test_schedule_and_maturity_use_frame_duration_and_label_horizon(self):
        self.assertEqual(INTERVALS['1h'], 3 * 24 * 60 * 60)
        self.assertEqual(ready_at(10, '4h'), 10 + (64 + 16) * 4 * 60 * 60)

    def sample(self):
        y = np.tile([0, 1], 480)
        groups = np.repeat(np.arange(96), 10)
        return y, groups

    def test_better_candidate_requires_absolute_quality_and_paired_improvement(self):
        y, groups = self.sample()
        result = judge(y, np.where(y, .85, .15), np.full(len(y), .5), groups, .6, .6)
        self.assertTrue(result['accepted'])
        self.assertLess(result['brier_delta_upper'], 0)

    def test_weaker_or_equal_candidate_is_rejected(self):
        y, groups = self.sample()
        p = np.where(y, .8, .2)
        self.assertFalse(judge(y, p, p, groups, .6, .6)['accepted'])
        self.assertFalse(judge(y, 1 - p, p, groups, .6, .6)['accepted'])

    def test_small_single_class_invalid_and_low_coverage_fail_closed(self):
        y, groups = self.sample()
        cases = [
            (y[:12], y[:12], y[:12], groups[:12]),
            (np.zeros(len(y)), y, y, groups),
            (y, np.full(len(y), np.nan), y, groups),
            (y, np.full(len(y), 1.1), y, groups),
            (y, np.where(y, .55, .45), np.full(len(y), .5), groups),
        ]
        for labels, candidate, incumbent, timestamps in cases:
            with self.subTest(candidate=str(candidate[:2])):
                self.assertFalse(judge(labels, candidate, incumbent, timestamps, .6, .6)['accepted'])
