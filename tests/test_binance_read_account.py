import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import HTTPException
from account import binance_readonly as read
from storage.binance_read_credentials import BinanceReadStore
from api import binance_account_routes as routes


def permissions():
    return dict(enableReading=True, ipRestrict=True, **{key: False for key in read.REQUIRED_OFF})


class ReadAccountTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = BinanceReadStore(Path(self.tmp.name) / 'state')
        self.result = dict(accountType='SPOT', canTrade=True, canWithdraw=True,
            balances=[{'asset': 'USDT', 'free': '25.00000001', 'locked': '1.2'},
                      {'asset': 'BTC', 'free': '0.01234567', 'locked': '0'}])

    def test_encrypted_storage_and_token_never_exposed(self):
        token = self.store.ensure_admin()
        self.assertTrue(self.store.admin_matches(token))
        self.assertFalse(self.store.admin_matches('wrong'))
        self.store.save({'api_key': 'private-key', 'api_secret': 'private-secret', 'label': 'الحساب', 'verified_at': 'UTC'})
        self.assertNotIn(b'private-secret', self.store.cipher.read_bytes())
        self.assertNotIn(b'private-key', self.store.cipher.read_bytes())
        self.assertEqual(self.store.read()['api_key'], 'private-key')
        self.assertNotIn('private', json.dumps(self.store.public()))
        self.store.master.unlink()
        with self.assertRaises(ValueError):
            self.store.read()
        with self.assertRaises(ValueError):
            self.store.save({'api_key': 'replacement'})

    def test_permission_gate_rejects_mutation_and_unknown_privileges(self):
        self.assertTrue(read.check_permissions(permissions())['read_only'])
        for field in [*read.REQUIRED_OFF, 'enableVanillaOptions', 'enableFixApiTrade', 'enableFutureNewTrading']:
            with self.subTest(field=field), self.assertRaises(read.AccountReadError):
                read.check_permissions(permissions() | {field: True})
        for change in ({'ipRestrict': False}, {'enableReading': False}):
            with self.assertRaises(read.AccountReadError):
                read.check_permissions(permissions() | change)
        incomplete = permissions()
        del incomplete['enableWithdrawals']
        with self.assertRaises(read.AccountReadError):
            read.check_permissions(incomplete)

    async def test_unapproved_path_blocked_before_network(self):
        client = read.BinanceReadClient('key', 'secret')
        with patch.object(read.aiohttp, 'ClientSession', side_effect=AssertionError('Network reached')):
            for path in ['/api/v3/order', '/sapi/v1/capital/withdraw/apply', 'https://other.example/account']:
                with self.assertRaises(read.AccountReadError):
                    await client.get(path, timestamp=1)

    async def test_balance_is_not_requested_after_rejected_permissions(self):
        client = read.BinanceReadClient('key', 'secret')
        client.get = AsyncMock(side_effect=[{'serverTime': 17 * int(1e11)}, permissions() | {'enableSpotAndMarginTrading': True}])
        with self.assertRaises(read.AccountReadError):
            await client.permissions_and_balance()
        self.assertEqual(client.get.await_count, 2)

    async def test_account_capability_is_not_confused_with_api_key_permissions(self):
        client = read.BinanceReadClient('key', 'secret')
        client.get = AsyncMock(side_effect=[{'serverTime': 17 * int(1e11)}, permissions(), self.result])
        result = await client.permissions_and_balance()
        self.assertTrue(result['permissions']['read_only'])
        self.assertEqual(result['balances'][0]['total'], '26.20000001')
        self.assertEqual(result['balances'][1]['free'], '0.01234567')
        self.assertEqual([call.args[0] for call in client.get.call_args_list],
            ['/api/v3/time', '/sapi/v1/account/apiRestrictions', '/api/v3/account'])

    def test_invalid_or_partial_balance_does_not_become_zero(self):
        for value in [{}, {'accountType': 'SPOT'}, {'accountType': 'SPOT', 'balances': [{'asset': 'USDT', 'free': 'NaN', 'locked': '0'}]}]:
            with self.assertRaises(read.AccountReadError):
                read.parse_balances(value)

    async def test_invalid_new_key_never_replaces_saved_key(self):
        self.store.save({'api_key': 'old', 'api_secret': 'old-secret', 'label': 'Old'})
        request = SimpleNamespace(body=AsyncMock(return_value=json.dumps({'api_key': 'k' * 64, 'api_secret': 's' * 64}).encode()))
        client = SimpleNamespace(permissions_and_balance=AsyncMock(side_effect=read.AccountReadError('bad permissions', 409)))
        with patch.object(routes, 'store', self.store), patch.object(routes, 'server_ipv4', new_callable=AsyncMock, return_value={'verified': True}), \
             patch.object(routes, 'BinanceReadClient', return_value=client):
            with self.assertRaises(HTTPException):
                await routes.connect(request)
        self.assertEqual(self.store.read()['api_key'], 'old')

    async def test_missing_or_wrong_admin_token_rejected(self):
        self.store.ensure_admin()
        with patch.object(routes, 'store', self.store):
            for token in (None, '', 'wrong'):
                with self.assertRaises(HTTPException):
                    routes.verify_account_token(SimpleNamespace(state=SimpleNamespace()), token)

    async def test_signed_get_is_fixed_host_and_redirects_disabled(self):
        response = SimpleNamespace(status=2 * 10 * 10, json=AsyncMock(return_value=permissions()))
        context = MagicMock()
        context.__aenter__.return_value = response
        session = MagicMock()
        session.__aenter__.return_value = session
        session.get.return_value = context
        with patch.object(read.aiohttp, 'ClientSession', return_value=session), patch.object(read.aiohttp, 'TCPConnector'):
            await read.BinanceReadClient('private-key', 'private-secret').get('/sapi/v1/account/apiRestrictions', timestamp=12345)
        self.assertEqual(session.get.call_args.args[0], 'https://api.binance.com/sapi/v1/account/apiRestrictions')
        self.assertFalse(session.get.call_args.kwargs['allow_redirects'])
        self.assertNotIn('private-secret', str(session.get.call_args))
