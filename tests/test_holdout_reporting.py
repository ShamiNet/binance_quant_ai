import json
import unittest
from ai.model_quality import holdout_quality


class HoldoutReportingTests(unittest.TestCase):
    def test_metrics_use_frozen_threshold_and_flag_tiny_sample(self):
        report=holdout_quality([0,0,1,1],[.1,.4,.6,.9],.7)
        self.assertEqual(report['selected'],1)
        self.assertEqual(report['precision'],1.)
        self.assertEqual(report['recall'],.5)
        self.assertAlmostEqual(report['f1'],2/3)
        self.assertEqual(report['evidence_status'],'limited_sample')
        self.assertEqual(sum(b['samples'] for b in report['calibration_bins']),4)
        self.assertAlmostEqual(report['brier_baseline'],.25)
        self.assertAlmostEqual(report['brier_score'],.085)
        json.dumps(report,allow_nan=False)

    def test_no_selection_is_not_reported_as_perfect_precision(self):
        report=holdout_quality([0,1],[.1,.9],.99)
        self.assertIsNone(report['precision'])
        self.assertEqual(report['recall'],0.)
        self.assertEqual(report['f1'],0.)

    def test_invalid_threshold_or_alignment_fails_closed(self):
        for threshold in [0,1,float('nan'),float('inf')]:
            with self.subTest(threshold=threshold),self.assertRaises(ValueError):
                holdout_quality([0,1],[.1,.9],threshold)
        with self.assertRaises(ValueError):holdout_quality([0,1],[.1,.3,.9])
