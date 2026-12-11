import unittest
import numpy as np
import pandas as pd


class TrainingProvenanceTests(unittest.TestCase):
    def test_missing_candles_are_rejected_before_horizon_labels_are_created(self):
        from ai.temporal_validation import validate_training_history
        from test_foundation import candles
        frame = candles(555)
        frame['volume'] = 55.
        validate_training_history(frame, '1h')
        frame.index = frame.index[:415].append(frame.index[415:] + pd.Timedelta(hours=555))
        with self.assertRaisesRegex(ValueError, 'continuous'):
            validate_training_history(frame, '1h')

    def test_pooled_symbols_keep_same_timestamp_on_the_same_side_of_split(self):
        from ai.temporal_validation import PurgedTimestampSplit, split_holdout
        index = pd.date_range('2026-11-11', periods=125, freq='h').repeat(5)
        frame = pd.DataFrame({'value': np.arange(len(index))}, index=index)
        gap = pd.Timedelta(hours=24)
        train, test = split_holdout(frame, gap)
        self.assertLess(train.index.max() + gap, test.index.min())
        splitter = PurgedTimestampSplit(n_splits=3, embargo=gap)
        for fit, validation in splitter.split(frame):
            self.assertLess(frame.index[fit].max() + gap, frame.index[validation].min())
            self.assertFalse(set(frame.index[fit]) & set(frame.index[validation]))

    def test_provenance_records_actual_boundaries_and_schema_fingerprint(self):
        from ai.provenance import training_provenance
        index = pd.date_range('2026-11-11', periods=125, freq='h')
        frame = pd.DataFrame({'x': np.arange(125)}, index=index)
        result = training_provenance(frame.iloc[:55], frame.iloc[85:], ['x'], 12)
        self.assertEqual(result['train_end'], index[54].isoformat())
        self.assertEqual(result['test_start'], index[85].isoformat())
        self.assertEqual(len(result['feature_schema_sha256']), 64)
        self.assertEqual(result['horizon'], 12)
