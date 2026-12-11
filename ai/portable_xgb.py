"""Persist XGBoost trees as stable JSON rather than native memory snapshots."""
from xgboost import Booster, XGBClassifier


class PortableXGBClassifier(XGBClassifier):
    @classmethod
    def from_estimator(cls, estimator):
        converted = cls.__new__(cls)
        converted.__dict__.update(estimator.__dict__)
        return converted

    def __getstate__(self):
        state = self.__dict__.copy()
        booster = state.pop('_Booster', None)
        if booster is not None:
            state['_portable_json_model'] = bytes(booster.save_raw(raw_format='json'))
        return state

    def __setstate__(self, state):
        state = state.copy()
        model = state.pop('_portable_json_model', None)
        self.__dict__.update(state)
        if model is not None:
            booster = Booster()
            booster.load_model(bytearray(model))
            self._Booster = booster


def make_ensemble_portable(artifact):
    for _, model in artifact.get('ensemble_models', {}).values():
        for calibrated in getattr(model, 'calibrated_classifiers_', []):
            estimator = calibrated.estimator
            if isinstance(estimator, XGBClassifier) and not isinstance(estimator, PortableXGBClassifier):
                calibrated.estimator = PortableXGBClassifier.from_estimator(estimator)
    artifact['serialization'] = 'xgboost_json_with_calibration_preserved'
    return artifact
