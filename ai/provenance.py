"""Auditable boundaries for future artifacts; legacy dates stay unknown."""
import hashlib
import json
from datetime import datetime, timezone
from importlib.metadata import version


def training_provenance(train, test, features, horizon):
    return dict(schema_version=1, trained_at=datetime.now(timezone.utc).isoformat(),
                train_start=train.index.min().isoformat(), train_end=train.index.max().isoformat(),
                test_start=test.index.min().isoformat(), test_end=test.index.max().isoformat(),
                train_rows=len(train), test_rows=len(test), horizon=horizon,
                validation='timestamp_purged_holdout',
                threshold_selection='training_probability_quantile',
                feature_schema_sha256=hashlib.sha256(json.dumps(features).encode()).hexdigest(),
                libraries={name: version(name) for name in ('lightgbm', 'scikit-learn', 'pandas')})
