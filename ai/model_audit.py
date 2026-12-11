import hashlib
from pathlib import Path
import joblib
from ai.model_metadata import validate_artifact


def review_models(base_dir):
    rows = []
    for path in sorted((Path(base_dir) / 'models').glob('spot_lgbm_*.joblib')):
        timeframe = path.stem.removeprefix('spot_lgbm_')
        row = dict(file=path.name, timeframe=timeframe,
                   sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        try:
            artifact = joblib.load(path)
            validate_artifact(artifact, timeframe)
            row.update(compatible=True, feature_count=len(artifact['feature_columns']),
                       horizon=artifact.get('horizon'), threshold=artifact.get('optimal_threshold_pct'),
                       provenance=artifact.get('provenance'),
                       provenance_status='recorded' if artifact.get('provenance') else 'legacy_unverified',
                       serialization=artifact.get('serialization', 'legacy_snapshot'))
        except Exception as exc:
            row.update(compatible=False, error=type(exc).__name__ + ': ' + str(exc))
        rows.append(row)
    return {'models': rows, 'warning': 'Compatibility is not proof of profitability or historical out-of-sample performance.'}
