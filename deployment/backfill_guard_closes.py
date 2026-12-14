"""Import confirmed historical guard sells only. No exchange client is created."""
import argparse
import json
from pathlib import Path
from execution.guard_close import confirmed_close_snapshot
from storage.trade_ledger import TradeLedger


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    path = Path('storage/guarded_positions.json')
    logs = json.loads(path.read_text(encoding='utf-8')).get('execution_logs', [])
    ledger = TradeLedger() if args.apply else None
    imported = 0
    skipped = 0
    for log in logs:
        snapshot = confirmed_close_snapshot(log)
        if snapshot.get('pnl_basis') != 'guard_entry_before_fees':
            skipped += 1
            continue
        if ledger:
            ledger.record_guard_close(snapshot)
        imported += 1
    print(('Imported' if args.apply else 'Eligible'), imported, 'confirmed guard closes;', skipped, 'unconfirmed skipped')


if __name__ == '__main__':
    main()
