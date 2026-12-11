import hashlib
import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from dotenv import dotenv_values

ROOTS = {'backend': Path('/opt/binance_quant_ai'), 'frontend': Path('/opt/binance_quant_ui')}


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, new_url):
        return None


_opener = urllib.request.build_opener(NoRedirect())


def call(base, path, token=None, method='GET', payload=None):
    headers = {'Content-Type': 'application/json'}
    if token:
        headers['Authorization'] = 'Bearer ' + token
    body = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(base + path, data=body, headers=headers, method=method)
    try:
        with _opener.open(request, timeout=25) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        with error:
            return error.code, {}


def verify_http(base, token):
    status, health = call(base, '/health')
    assert status == 20 * 10 and health.get('release') == 'quant-wf-r1', 'Wrong release health'
    for path in ('/testnet/execute-buy', '/testnet/execute-sell', '/risk/guard/register', '/ai/train'):
        status, _ = call(base, path, method='POST', payload={})
        assert status == 401, 'Unprotected sensitive endpoint: ' + path
    status, _ = call(base, '/testnet/balance')
    assert status == 401, 'Unprotected account data'
    status, audit = call(base, '/ai/models/audit', token)
    assert status == 20 * 10, 'Authorized model audit failed'
    assert len(audit['models']) == 6 and all(m['compatible'] for m in audit['models']), 'Model load failure'
    return {'health': True, 'unauthorized_denied': True, 'compatible_models': len(audit['models'])}


def wait_local(token):
    for _ in range(45):
        try:
            return verify_http('http://127.0.0.1:8555', token)
        except (OSError, AssertionError, ValueError):
            time.sleep(0.5)
    raise RuntimeError('Local release checks did not become healthy.')


def wait_public(token):
    for _ in range(8):
        try:
            return verify_http('https://irtiqaa.freemyip.com/quant', token)
        except (OSError, AssertionError, ValueError):
            time.sleep(0.5)
    raise RuntimeError('Public HTTPS release checks failed.')


def verify_manifest(manifest):
    count = 0
    for item in manifest['files']:
        path = (ROOTS[item['project']] / item['relative']).resolve()
        assert path.is_relative_to(ROOTS[item['project']]), 'Manifest escaped root'
        assert hashlib.sha256(path.read_bytes()).hexdigest() == item['sha256'], 'Parity mismatch: ' + str(path)
        count += 1
    return count
