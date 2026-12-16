import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from fastapi import HTTPException
from ai import learning_assistant as assistant
from api import assistant_routes as routes
from storage.assistant_conversations import ConversationStore


class AssistantTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        assistant._SEARCH_COOLDOWN.clear()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.settings = assistant.GeminiSettings(Path(self.tmp.name) / 'state/key.json')
        self.store_patch = patch.object(routes, '_conversations', ConversationStore(Path(self.tmp.name) / 'chats.db'))
        self.store_patch.start()
        self.addCleanup(self.store_patch.stop)
        self.environment = patch.dict(os.environ, {'GEMINI_API_KEY': '', 'GEMINI_MODEL': assistant.DEFAULT_MODEL})
        self.environment.start()
        self.addCleanup(self.environment.stop)
        routes._last_request = 0.

    def payload(self, text='شرح عربي بسيط'):
        return {'candidates': [{'content': {'parts': [{'text': text}]}, 'finishReason': 'STOP'}]}

    async def test_unconfigured_never_calls_google(self):
        with patch.object(assistant, 'google_request', new_callable=AsyncMock) as google:
            with self.assertRaises(assistant.AssistantError):
                await assistant.answer(self.settings, 'اشرح', [], {}, True)
            google.assert_not_awaited()

    async def test_configuration_validates_before_replacing_key_and_never_returns_it(self):
        metadata = {'supportedGenerationMethods': ['generateContent']}
        with patch.object(assistant, 'google_request', new_callable=AsyncMock, return_value=metadata):
            result = await assistant.validate_settings(self.settings, 'private-test-key', assistant.DEFAULT_MODEL)
        self.assertTrue(result['configured'])
        self.assertNotIn('private-test-key', json.dumps(result))
        self.assertEqual(self.settings.read()['api_key'], 'private-test-key')
        with patch.object(assistant, 'google_request', new_callable=AsyncMock,
                          side_effect=assistant.AssistantError('mock quota')):
            with self.assertRaises(assistant.AssistantError):
                await assistant.validate_settings(self.settings, 'new-key', assistant.DEFAULT_MODEL)
        self.assertEqual(self.settings.read()['api_key'], 'private-test-key')

    async def test_model_only_change_retains_key(self):
        self.settings.write('private-test-key', assistant.DEFAULT_MODEL)
        with patch.object(assistant, 'google_request', new_callable=AsyncMock,
                          return_value={'supportedGenerationMethods': ['generateContent']}):
            await assistant.validate_settings(self.settings, None, 'gemini-test')
        self.assertEqual(self.settings.read()['api_key'], 'private-test-key')

    def test_multiple_keys_switch_and_delete_without_exposing_secrets(self):
        self.settings.write('first-secret', 'gemini-test', 'أول')
        first = self.settings.public()['active_id']
        self.settings.write('second-secret', 'gemini-test', 'ثان')
        second = self.settings.public()['active_id']
        self.assertNotEqual(first, second)
        self.assertEqual(len(self.settings.public()['profiles']), 2)
        self.settings.activate(first)
        self.assertEqual(self.settings.read()['api_key'], 'first-secret')
        self.assertNotIn('secret', json.dumps(self.settings.public()))
        self.settings.remove(first)
        self.assertEqual(self.settings.read()['api_key'], 'second-secret')
        self.settings.remove(second)
        self.assertFalse(self.settings.public()['configured'])

    def test_legacy_single_key_migrates_without_loss(self):
        self.settings.path.parent.mkdir(parents=True)
        self.settings.path.write_text(json.dumps({'api_key': 'legacy-secret', 'model': 'gemini-test'}))
        self.settings.write('new-secret', 'gemini-test', 'جديد')
        self.assertEqual(len(self.settings.public()['profiles']), 2)
        self.settings.activate('default')
        self.assertEqual(self.settings.read()['api_key'], 'legacy-secret')

    async def test_request_has_search_and_readonly_guide_but_no_key_in_prompt(self):
        self.settings.write('private-test-key', assistant.DEFAULT_MODEL)
        payload = self.payload()
        payload['candidates'][0]['groundingMetadata'] = {'webSearchQueries': ['تعليم'],
            'groundingChunks': [{'web': {'uri': 'https://example.org/source', 'title': 'Source'}}]}
        with patch.object(assistant, 'google_request', new_callable=AsyncMock, return_value=payload) as google:
            await assistant.answer(self.settings, 'ما الانزلاق؟', [], {'screen': 'تجربة'}, True)
        args = google.call_args.args
        self.assertEqual(args[0], 'private-test-key')
        body = args[3]
        self.assertEqual(body['tools'], [{'google_search': {}}])
        self.assertNotIn('private-test-key', json.dumps(body))
        self.assertIn('لا تملك صلاحية تنفيذ صفقات', body['systemInstruction']['parts'][0]['text'])

    async def test_search_off_omits_search_tool(self):
        self.settings.write('private-test-key', assistant.DEFAULT_MODEL)
        with patch.object(assistant, 'google_request', new_callable=AsyncMock, return_value=self.payload()) as google:
            result = await assistant.answer(self.settings, 'اشرح', [], {}, False)
        self.assertNotIn('tools', google.call_args.args[3])
        self.assertFalse(result['searched'])

    def test_arabic_byte_offsets_get_correct_citation(self):
        text = 'شرح عربي بسيط. تتمة مفيدة.'
        quote = 'شرح عربي بسيط.'
        payload = self.payload(text)
        payload['candidates'][0]['groundingMetadata'] = {
            'webSearchQueries': ['تعليم'], 'searchEntryPoint': {'renderedContent': '<div>Google</div>'},
            'groundingChunks': [{'web': {'uri': 'https://example.org/source', 'title': 'Original'}}],
            'groundingSupports': [{'segment': {'startIndex': 0, 'endIndex': len(quote.encode('utf-8')), 'text': quote},
                                  'groundingChunkIndices': [0]}]}
        result = assistant.parse_response(payload, True)
        self.assertEqual(result['answer'], 'شرح عربي بسيط. [1] تتمة مفيدة.')
        self.assertTrue(result['searched'])
        self.assertEqual(result['search_html'], '<div>Google</div>')

    def test_sources_reject_non_web_schemes_and_userinfo(self):
        for uri in ['javascript:alert(1)', 'file:///secret', 'https://secret@example.org', 'http://example.org']:
            self.assertFalse(assistant.safe_source(uri))

    def test_no_metadata_never_claims_search(self):
        result = assistant.parse_response(self.payload(), True)
        self.assertFalse(result['searched'])
        self.assertTrue(result['search_requested'])
        self.assertEqual(result['sources'], [])

    def test_thoughts_not_returned_and_truncation_visible(self):
        payload = self.payload('الجواب')
        payload['candidates'][0]['content']['parts'].insert(0, {'text': 'hidden', 'thought': True})
        payload['candidates'][0]['finishReason'] = 'MAX_TOKENS'
        result = assistant.parse_response(payload, False)
        self.assertEqual(result['answer'], 'الجواب')
        self.assertTrue(result['truncated'])

    def test_missing_answer_produces_actionable_error(self):
        with self.assertRaises(assistant.AssistantError):
            assistant.parse_response({'candidates': []}, True)

    def test_model_path_injection_rejected(self):
        for value in ['../secrets', 'gemini-test?key=abc', 'gemini-/../../secret']:
            with self.assertRaises(assistant.AssistantError):
                assistant.model_name(value)

    def test_generic_quota_preserves_original_without_inventing_limit(self):
        error = assistant.google_error(429, {'error': {'status': 'RESOURCE_EXHAUSTED',
            'message': 'You exceeded your current quota, please check your plan and billing details.'}},
            model='gemini-test', search=True)
        self.assertEqual(error.status, 429)
        self.assertIn('لم يحدد', str(error))
        self.assertIn('RESOURCE_EXHAUSTED', str(error))
        self.assertIn('check your plan and billing', str(error))
        self.assertIn('البحث: مفعّل', str(error))
        self.assertNotIn('يومي', str(error))

    def test_minute_quota_and_retry_info_explained(self):
        error = assistant.google_error(429, {'error': {'details': [
            {'@type': 'type.googleapis.com/google.rpc.QuotaFailure', 'violations': [
                {'quotaMetric': 'generate_requests_per_minute', 'quotaId': 'RequestsPerMinute'}]},
            {'@type': 'type.googleapis.com/google.rpc.RetryInfo', 'retryDelay': '12.3s'}]}})
        self.assertIn('الدقيقة', str(error))
        self.assertIn('13 ثانية', str(error))
        self.assertIn('RequestsPerMinute', str(error))

    def test_zero_quota_not_presented_as_wait_and_retry(self):
        error = assistant.google_error(429, {'error': {'details': [
            {'@type': 'type.googleapis.com/google.rpc.QuotaFailure', 'violations': [
                {'quotaMetric': 'requests', 'quotaValue': 0, 'description': 'not allocated'}]}]}})
        self.assertIn('تساوي صفرًا', str(error))
        self.assertNotIn('يوصي بالانتظار', str(error))

    def test_upstream_errors_redact_key_and_other_credentials(self):
        key = 'private-test-key'
        error = assistant.google_error(403, {'error': {'message':
            f'{key} key=hidden-value Bearer private-token', 'details': [
            {'@type': 'google.rpc.ErrorInfo', 'reason': 'API_KEY_SERVICE_BLOCKED'}]}}, key)
        for secret in (key, 'hidden-value', 'private-token'):
            self.assertNotIn(secret, str(error))
        self.assertIn('API_KEY_SERVICE_BLOCKED', str(error))

    def test_retired_model_keeps_google_replacement_suggestion(self):
        error = assistant.google_error(404, {'error': {'status': 'NOT_FOUND',
            'message': 'Use models/gemini-3.5-flash-lite instead.'}})
        self.assertIn('gemini-3.5-flash-lite', str(error))
        self.assertIn('غير متاح', str(error))

    def test_non_json_error_and_retry_after_are_safe(self):
        error = assistant.google_error(503, None, retry_after='8')
        self.assertIn('8 ثانية', str(error))
        self.assertIn('لا يثبت', str(error))

    async def test_routes_status_and_settings_do_not_echo_keys(self):
        self.settings.write('private-test-key', assistant.DEFAULT_MODEL)
        request = SimpleNamespace(headers={}, json=AsyncMock(return_value={
            'model': assistant.DEFAULT_MODEL, 'api_key': {'wrong': 'private-test-key'}}))
        with patch.object(routes, '_settings', self.settings):
            status = await routes.status()
            self.assertNotIn('private-test-key', json.dumps(status))
            with self.assertRaises(HTTPException) as error:
                await routes.configure(request)
        self.assertNotIn('private-test-key', error.exception.detail)

    async def test_route_ignores_extra_context_and_rejects_parallel_request(self):
        req = routes.ChatRequest(message='اشرح', context={'screen': 'الشارت', 'api_key': 'must-not-forward'})
        with patch.object(routes, '_settings', self.settings), \
             patch.object(routes, 'answer', new_callable=AsyncMock, return_value={'answer': 'شرح'}) as answer:
            await routes.chat(req)
            self.assertNotIn('api_key', answer.call_args.args[3])
            async with routes._busy:
                with self.assertRaises(HTTPException) as error:
                    await routes.chat(req)
            self.assertEqual(error.exception.status_code, 429)


if __name__ == '__main__':
    unittest.main()
