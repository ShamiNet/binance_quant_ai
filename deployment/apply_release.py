"""Install a reviewed payload, preserve state, verify and roll back on failure."""
import json
import subprocess
import sys
from uuid import uuid4
from pathlib import Path
from dotenv import dotenv_values
from backups import Backups, atomic_copy
from configure_server import configure_server
from verify_server import ROOTS, verify_manifest, wait_public, wait_local

bundle = Path(sys.argv[1]).resolve()
manifest = json.loads((bundle / 'manifest.json').read_text(encoding='utf-8'))
if manifest['release'] != 'quant-wf-r1':
    raise RuntimeError('Unexpected release identifier.')
backup = Backups(bundle / 'private-backups' / uuid4().hex)


def run(*args):
    subprocess.run(args, check=True, timeout=45)


try:
    for item in manifest['files']:
        root = ROOTS[item['project']]
        destination = (root / item['relative']).resolve()
        source = (bundle / 'payload' / item['project'] / item['relative']).resolve()
        if not destination.is_relative_to(root) or not source.is_relative_to(bundle / 'payload'):
            raise RuntimeError('Unsafe deployment path.')
        if destination.name == '.env' or destination.suffix in {'.db', '.dpapi'}:
            raise RuntimeError('Runtime state must never be in a source release.')
        backup.remember(destination)
        atomic_copy(source, destination)
    verify_manifest(manifest)
    configure_server(backup)
    run('nginx', '-t')
    run('systemctl', 'daemon-reload')
    run('systemctl', 'restart', 'binance-quant.service')
    token = dotenv_values(ROOTS['backend'] / '.env')['QUANT_API_TOKEN']
    local = wait_local(token)
    run('systemctl', 'reload', 'nginx')
    public = wait_public(token)
    count = verify_manifest(manifest)
    report = dict(release=manifest['release'], verified_files=count, local=local, https=public,
                  backup_directory=str(backup.directory))
    (bundle / 'verification.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report))
except BaseException:
    backup.restore()
    subprocess.run(['systemctl', 'daemon-reload'], timeout=45)
    subprocess.run(['systemctl', 'restart', 'binance-quant.service'], timeout=45)
    subprocess.run(['nginx', '-t'], timeout=45)
    subprocess.run(['systemctl', 'reload', 'nginx'], timeout=45)
    print('Release verification failed; original files and configuration restored.', file=sys.stderr)
    raise
