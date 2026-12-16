from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, patch

from pydantic import ValidationError
from api import assistant_routes as routes
from ai import learning_assistant as assistant
from storage.assistant_conversations import ConversationStore


class MarketContextTests(unittest.IsolatedAsyncioTestCase):
    def market(self):
        return dict(symbol='SOL/USDT', timeframe='15m', updated_at=datetime.now(timezone.utc).isoformat(),
            server_online=True, stale=False, price=57.17, entry_price=56.83, stop_loss=55.2,
            take_profit_1=59.3, take_profit_2=60.7, ai_confidence_pct=28.4, ai_threshold_pct=35,
            displayed_prices={'price': '57.17'}, indicators={'rsi': 36.2},
            advisory={'action': 'BUY_ZONE_READY'})

    def test_numeric_context_survives_validation_without_unknown_fields(self):
        market = self.market() | {'api_key': 'must-not-forward'}
        context = routes.InterfaceContext(market=market).model_dump()
        self.assertEqual(context['market']['price'], 57.17)
        self.assertNotIn('api_key', context['market'])
        self.assertIsNone(context['market']['mtf'])
        with self.assertRaises(ValidationError):
            routes.InterfaceContext(market=self.market() | {'price': float('nan')})

    def test_freshness_and_calculations_use_current_snapshot_only(self):
        context = assistant.prepare_interface_context({'market': self.market()})
        self.assertFalse(context['market']['stale'])
        derived = context['computed_from_snapshot']
        self.assertAlmostEqual(derived['ai_confidence_minus_threshold_points'], -6.6)
        self.assertAlmostEqual(derived['risk_from_entry_pct_before_costs'], (56.83 - 55.2) / 56.83 * 1e2)
        old = self.market() | {'updated_at': (datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat()}
        self.assertTrue(assistant.prepare_interface_context({'market': old})['market']['stale'])
        missing = routes.InterfaceContext(market={'symbol': 'SOL/USDT', 'timeframe': '15m'}).model_dump()
        self.assertTrue(assistant.prepare_interface_context(missing)['market']['stale'])

    async def test_reply_archive_and_export_retain_question_snapshot(self):
        with tempfile.TemporaryDirectory() as folder:
            store = ConversationStore(Path(folder) / 'chats.db')
            req = routes.ChatRequest(message='اشرح الأرقام', use_search=False,
                context={'screen': 'الشارت', 'market': self.market()})
            routes._last_request = 0.
            with patch.object(routes, '_conversations', store), \
                 patch.object(routes, 'answer', new_callable=AsyncMock, return_value={'answer': 'السعر 57.17'}) as answer:
                result = await routes.chat(req)
            supplied = answer.call_args.args[3]
            self.assertEqual(supplied['market']['timeframe'], '15m')
            self.assertEqual(result['interface_snapshot']['market']['price'], 57.17)
            exported = json.loads(store.export(result['conversation_id'], 'json')['content'])
            self.assertEqual(exported['messages'][1]['interface_snapshot']['market']['price'], 57.17)
            self.assertIn('لقطة الأرقام', store.export(result['conversation_id'], 'markdown')['content'])

    def test_prompt_prioritizes_numbers_over_hypothetical_examples(self):
        self.assertIn('لا تستخدم أسعارًا أو أمثلة', assistant.APP_GUIDE)
        self.assertIn('القيم null غير متاحة', assistant.APP_GUIDE)
