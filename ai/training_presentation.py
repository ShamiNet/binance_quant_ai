"""Read-only, evidence-based projection of durable scheduler state."""
from ai.auto_policy import INTERVALS, ready_at


def present(state):
    frames = []
    for timeframe in INTERVALS:
        frame = state.get('frames', {}).get(timeframe, {})
        pending = frame.get('pending')
        result = frame.get('last_result') or next((item for item in reversed(state.get('history', []))
                  if item.get('timeframe') == timeframe), {})
        phase = frame.get('phase', 'idle')
        reasons = result.get('reason_codes') or ([result['reason']] if result.get('reason') else [])
        if not result.get('reason_codes') and result.get('reason') == 'quality_gate_rejected':
            reasons = ['legacy_quality_details_unavailable']
        if not result and phase in {'failed', 'superseded', 'rolled_back'}:
            reasons = [phase]
        frames.append({
            'timeframe': timeframe, 'phase': phase,
            'next_eligible_at': frame.get('next_due'),
            'validation_ready_at': ready_at(pending['created'], timeframe, pending.get('horizon'))
                if pending and pending.get('created') is not None else None,
            'last_attempt_at': frame.get('last_attempt'),
            'last_completed_at': result.get('at'),
            'decision': result.get('phase'), 'reason_codes': reasons,
            'current_reason_codes': frame.get('current_reason_codes', []),
            'candidate_metrics': result.get('candidate'),
            'incumbent_metrics': result.get('incumbent'),
        })
    return {'frames': frames, 'heartbeat_at': state.get('heartbeat')}
