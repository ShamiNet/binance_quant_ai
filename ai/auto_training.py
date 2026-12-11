"""Server-side training tick: one job, durable state, prospective validation."""
import json
import math
from pathlib import Path
import shutil
import time
import uuid
import joblib
from ai.auto_policy import INTERVALS, BAR_SECONDS, ready_at, horizon
from ai.auto_store import Store, fingerprint, exclusive_lock
from ai.model_metadata import validate_artifact


def validate_file(path, timeframe):
    artifact = joblib.load(path)
    validate_artifact(artifact, timeframe)
    return artifact


def tick(root, fetch, train, clock=time.time):
    root = Path(root)
    store = Store(root)
    with exclusive_lock(root / 'state/auto_training.lock'):
        now = clock()
        state = store.read()
        if not state:
            state = {'version': 1, 'frames': {
                tf: {'next_due': now + index * 15 * 60, 'phase': 'idle', 'pending': None}
                for index, tf in enumerate(INTERVALS)}, 'history': []}
        frames = state['frames']
        # Preserve legacy outcomes before the shared rolling history is pruned.
        for record in state.get('history', []):
            if not isinstance(record, dict) or record.get('phase') not in {'promoted', 'rejected'}:
                continue
            completed = record.get('at')
            if type(completed) not in (int, float) or not math.isfinite(completed):
                continue
            frame = frames.get(record.get('timeframe'))
            if frame is None:
                continue
            previous = frame.get('last_result') or {}
            previous_at = previous.get('at')
            if (type(previous_at) not in (int, float) or not math.isfinite(previous_at)
                    or completed > previous_at):
                frame['last_result'] = dict(record)
        state['heartbeat'] = now
        # A manual model change invalidates the frozen comparison immediately.
        for tf, frame in frames.items():
            pending = frame.get('pending')
            active = root / 'models' / f'spot_lgbm_{tf}.joblib'
            if pending and fingerprint(active) != pending.get('incumbent_hash'):
                if (frame.get('promotion_decision', {}).get('accepted') and
                        fingerprint(active) == pending.get('candidate_hash')):
                    frame.update(phase='promoted', rollback=pending, pending=None,
                                 next_due=now + INTERVALS[tf], current_reason_codes=['passed'])
                    record = {'timeframe': tf, 'at': now, 'phase': 'promoted',
                              **frame['promotion_decision']}
                    frame['last_result'] = record
                    state['history'] = (state.get('history', []) + [record])[-12:]
                else:
                    frame.update(phase='superseded', pending=None,
                                 current_reason_codes=['incumbent_changed'], last_transition_at=now)
                store.save(state)
                return state
        ready = [(tf, frame) for tf, frame in frames.items()
                 if frame.get('pending') and now >= max(ready_at(frame['pending']['created'], tf,
                    frame['pending'].get('horizon')), frame.get('retry_at', 0))]
        due = [(tf, frame) for tf, frame in frames.items()
               if not frame.get('pending') and now >= frame['next_due']]
        if not ready and not due:
            store.save(state)
            return state
        tf, frame = (ready or sorted(due, key=lambda pair: pair[1]['next_due']))[0]
        evaluating = bool(frame.get('pending'))
        frame['last_attempt'] = now
        try:
            if frame.get('pending'):
                from ai.auto_evaluation import evaluate
                pending = frame['pending']
                frame['phase'] = 'evaluating'
                store.save(state)
                result = evaluate(root, tf, pending, fetch(tf, pending))
                frame['promotion_decision'] = result
                store.save(state)
                promoted = store.finish(tf, pending, result)
                frame.update(phase='promoted' if promoted else 'rejected', pending=None, failures=0)
                if promoted:
                    frame['rollback'] = pending
                record = {'timeframe': tf, 'at': clock(), 'phase': frame['phase'], **result}
                state['history'] = (state.get('history', []) + [record])[-12:]
                frame['last_result'] = record
                frame['current_reason_codes'] = result.get('reason_codes', [result.get('reason', 'unknown')])
                frame['next_due'] = max(frame['next_due'], clock() + 15 * 60)
            else:
                active = root / 'models' / f'spot_lgbm_{tf}.joblib'
                directory = root / 'models/auto_candidates' / f'{tf}-{uuid.uuid4().hex}'
                directory.mkdir(parents=True)
                old_hash = fingerprint(active)
                span = horizon(tf)
                if old_hash:
                    shutil.copyfile(active, directory / 'incumbent.joblib')
                    if fingerprint(directory / 'incumbent.joblib') != old_hash:
                        raise ValueError('Incumbent changed while copying')
                    incumbent = validate_file(directory / 'incumbent.joblib', tf)
                    span = incumbent.get('horizon')
                    if type(span) is not int or not 1 <= span <= 96:
                        raise ValueError('Unknown incumbent target horizon')
                frame.update(phase='training', last_attempt=now, failures=0, promotion_decision={},
                             current_reason_codes=[])
                store.save(state)
                train(fetch(tf, None), tf, directory, span)
                candidate = directory / 'candidate.joblib'
                (directory / f'spot_lgbm_{tf}.joblib').rename(candidate)
                artifact = validate_file(candidate, tf)
                if artifact is not None and artifact.get('horizon') != span:
                    raise ValueError('Candidate horizon mismatch')
                if fingerprint(active) != old_hash:
                    raise ValueError('Incumbent changed during training')
                # Start strictly after training finishes; no historical date guesses.
                created = (math.floor(clock() / BAR_SECONDS[tf]) + 1) * BAR_SECONDS[tf]
                pending = {'directory': str(directory.relative_to(root)), 'created': created, 'horizon': span,
                           'candidate_hash': fingerprint(candidate), 'incumbent_hash': old_hash}
                frame.update(phase='awaiting_future_data', pending=pending,
                             validation_ready_at=ready_at(created, tf, span), next_due=clock() + INTERVALS[tf],
                             current_reason_codes=['awaiting_future_data'])
        except Exception as error:
            # Do not expose exchange URLs, headers, credentials or arbitrary exception text.
            failures = frame.get('failures', 0) + 1
            pending = frame.get('pending') if failures < 3 else None
            frame.update(phase='evaluation_retry' if pending else 'failed', pending=pending,
                         failures=failures, error_type=type(error).__name__,
                         current_reason_codes=['evaluation_retry' if pending else
                                               'evaluation_failed' if evaluating else 'training_failed'],
                         retry_at=clock() + 60 * 60,
                         next_due=clock() + min(INTERVALS[tf], 6 * 60 * 60))
        store.save(state)
        store.prune(state)
        return state


def main():
    import argparse
    from config.settings import settings
    parser = argparse.ArgumentParser()
    parser.add_argument('--status', action='store_true')
    parser.add_argument('--rollback', choices=tuple(INTERVALS))
    arguments = parser.parse_args()
    if arguments.rollback:
        with exclusive_lock(settings.base_dir / 'state/auto_training.lock'):
            Store(settings.base_dir).rollback(arguments.rollback)
        print('Previous model restored.')
        return
    if arguments.status:
        print(json.dumps(Store(settings.base_dir).read(), indent=2))
        return
    from ai.auto_data import fetch_datasets
    from ai.trainer import SpotAIModelTrainer

    def train(datasets, tf, directory, span):
        SpotAIModelTrainer(models_dir=directory).train_from_datasets(
            datasets, tf, horizon=span, n_trials=20)

    state = tick(settings.base_dir, fetch_datasets, train)
    print(json.dumps({tf: frame['phase'] for tf, frame in state['frames'].items()}))


if __name__ == '__main__':
    main()
