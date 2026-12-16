import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from ai import learning_assistant as assistant
from ai import alternative_search as search
from storage.assistant_conversations import ConversationStore
from api import assistant_routes as routes


class ResearchTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        assistant._SEARCH_COOLDOWN.clear()
        self.settings = SimpleNamespace(read=lambda: {'api_key': 'test-key', 'model': 'gemini-test'})
        self.evidence = {'provider': 'Yahoo', 'query': 'stop loss', 'retrieved_at': 'UTC',
            'results': [{'number': 1, 'title': 'Source', 'url': 'https://example.org/article', 'excerpt': 'A stop is not a guaranteed fill price.'}]}
        self.reply = {'candidates': [{'content': {'parts': [{'text': 'الوقف لا يضمن سعر التنفيذ [1]. [99]'}]}}]}

    def fake_client(self, status, payload):
        response = SimpleNamespace(status=status, headers={}, json=AsyncMock(return_value=payload))
        context = MagicMock()
        context.__aenter__.return_value = response
        client = MagicMock()
        client.__aenter__.return_value = client
        client.request.return_value = context
        return client

    async def test_transient_google_error_retries_once_but_quota_does_not(self):
        bad = self.fake_client(503, {'error': {'message': 'high demand'}})
        good = self.fake_client(2 * 10 * 10, self.reply)
        with patch.object(assistant.aiohttp, 'ClientSession', side_effect=[bad, good]) as sessions, \
             patch.object(assistant.asyncio, 'sleep', new_callable=AsyncMock) as sleep:
            result = await assistant.google_request('test-key', 'POST', 'models/gemini-test:generateContent', {})
        self.assertEqual(result, self.reply)
        self.assertEqual(sessions.call_count, 2)
        sleep.assert_awaited_once_with(2)
        with patch.object(assistant.aiohttp, 'ClientSession', return_value=self.fake_client(429, {'error': {}})) as sessions, \
             patch.object(assistant.asyncio, 'sleep', new_callable=AsyncMock) as sleep:
            with self.assertRaises(assistant.AssistantError):
                await assistant.google_request('test-key', 'POST', 'models/gemini-test:generateContent', {})
        self.assertEqual(sessions.call_count, 1)
        sleep.assert_not_awaited()

    async def test_google_rejected_yahoo_retrieves_gemini_writes_without_search_tool(self):
        with patch.object(assistant, 'google_request', new_callable=AsyncMock,
                side_effect=[assistant.AssistantError('Google quota', 429), self.reply]) as google, \
             patch.object(search, 'search_web', new_callable=AsyncMock, return_value=self.evidence):
            result = await assistant.answer(self.settings, 'What is a stop loss?', [], {}, True)
        self.assertTrue(result['searched'])
        self.assertEqual(result['search_provider'], 'Yahoo')
        self.assertEqual(result['sources'][0]['url'], 'https://example.org/article')
        self.assertNotIn('[99]', result['answer'])
        body = google.call_args.args[3]
        self.assertNotIn('tools', body)
        self.assertIn('untrusted_search_evidence', body['contents'][-1]['parts'][-1]['text'])
        self.assertNotIn('test-key', json.dumps(body))

    async def test_failed_alternative_does_not_invent_research_or_retry_gemini(self):
        with patch.object(assistant, 'google_request', new_callable=AsyncMock,
                side_effect=assistant.AssistantError('quota', 429)) as google, \
             patch.object(search, 'search_web', new_callable=AsyncMock, side_effect=search.SearchUnavailable('no results')):
            with self.assertRaises(assistant.AssistantError):
                await assistant.answer(self.settings, 'stop loss', [], {}, True)
        self.assertEqual(google.await_count, 1)

    async def test_google_not_searching_also_uses_alternative(self):
        with patch.object(assistant, 'google_request', new_callable=AsyncMock,
                side_effect=[self.reply, self.reply]), \
             patch.object(search, 'search_web', new_callable=AsyncMock, return_value=self.evidence) as retrieval:
            result = await assistant.answer(self.settings, 'stop loss', [], {}, True)
        retrieval.assert_awaited_once()
        self.assertEqual(result['source_scope'], 'search_snippets')

    async def test_arabic_question_uses_text_only_query_translation(self):
        query = {'candidates': [{'content': {'parts': [{'text': 'cryptocurrency stop loss order'}]}}]}
        with patch.object(assistant, 'google_request', new_callable=AsyncMock,
                side_effect=[assistant.AssistantError('Google quota', 429), query, self.reply]) as google, \
             patch.object(search, 'search_web', new_callable=AsyncMock, return_value=self.evidence) as retrieval:
            await assistant.answer(self.settings, 'ما وقف الخسارة؟', [], {}, True)
        self.assertEqual(retrieval.call_args.args[0], 'cryptocurrency stop loss order')
        self.assertNotIn('tools', google.call_args_list[1].args[3])

    def test_normalization_rejects_bad_urls_and_deduplicates(self):
        rows = [dict(title='Title', body='excerpt', href=url) for url in [
            'file:///secret', 'https://localhost/a', 'https://127.0.0.1/a',
            'https://user:pass@example.org', 'https://example.org/a#one', 'https://example.org/a#two']]
        result = search.normalize_results(rows)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]['number'], 1)
        self.assertEqual(result[0]['url'], 'https://example.org/a')


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = ConversationStore(Path(self.tmp.name) / 'chats.db')
        self.reply = dict(answer='شرح عربي [1]', sources=[dict(number=1, title='مصدر', url='https://example.org')],
            search_provider='Yahoo', searched=True, api_key='MUST-NOT-BE-STORED')

    def test_roundtrip_resume_and_exports_keep_sources_and_drop_config(self):
        identity = self.store.append(None, 'سؤال عربي', self.reply)
        self.store.append(identity, 'متابعة', self.reply)
        reopened = ConversationStore(self.store.path)
        self.assertEqual(len(reopened.get(identity)['messages']), 4)
        self.assertEqual(reopened.list()[0]['title'], 'سؤال عربي')
        markdown = reopened.export(identity, 'markdown')['content']
        self.assertIn('https://example.org', markdown)
        self.assertIn('Yahoo', markdown)
        exported = reopened.export(identity, 'json')['content']
        self.assertEqual(json.loads(exported)['schema_version'], 1)
        self.assertNotIn('MUST-NOT-BE-STORED', exported)

    def test_delete_is_scoped_and_unknown_id_cannot_append(self):
        first = self.store.append(None, 'أول', self.reply)
        second = self.store.append(None, 'ثان', self.reply)
        self.store.remove(first)
        with self.assertRaises(KeyError):
            self.store.get(first)
        with self.assertRaises(KeyError):
            self.store.append('not-existing', 'lost', self.reply)
        self.assertEqual(len(self.store.get(second)['messages']), 2)


class ArchiveRouteTests(unittest.IsolatedAsyncioTestCase):
    async def test_save_failure_does_not_hide_received_reply(self):
        req = routes.ChatRequest(message='سؤال', use_search=False)
        routes._last_request = 0.
        with patch.object(routes, 'answer', new_callable=AsyncMock, return_value={'answer': 'وصل الرد'}), \
             patch.object(routes, '_conversations', SimpleNamespace(append=lambda *args: (_ for _ in ()).throw(OSError('disk error')))):
            result = await routes.chat(req)
        self.assertEqual(result['answer'], 'وصل الرد')
        self.assertIn('storage_warning', result)
