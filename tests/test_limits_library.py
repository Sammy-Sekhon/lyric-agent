import io
import json
import os
import tempfile
import unittest
import urllib.error
from datetime import datetime
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo
from lyric_agent.core import Store, DEMO_RECORD, DEMO_TRANSLATIONS
from lyric_agent.providers import AzureModel, ProviderError, QuotaExceeded, YouTube, request_json

GOOGLE_QUOTA = json.dumps({'error': {'code': 429, 'message': 'Quota exceeded for quota metric ... secret text',
                                     'errors': [{'reason': 'rateLimitExceeded'}]}}).encode()


def http_error(code, body=b'{}', headers=None):
    return urllib.error.HTTPError('https://example.test', code, 'err', headers or {}, io.BytesIO(body))


class ErrorReportingTests(unittest.TestCase):
    @patch('urllib.request.urlopen')
    def test_errors_name_the_service_and_reason_but_not_the_body(self, urlopen):
        urlopen.side_effect = http_error(429, GOOGLE_QUOTA, {'Retry-After': '7'})
        with self.assertRaises(ProviderError) as caught:
            request_json('https://example.test', service='YouTube Data API')
        error = caught.exception
        self.assertEqual(str(error), 'YouTube Data API returned HTTP 429 (rateLimitExceeded). Rate or quota limit reached.')
        self.assertEqual((error.status, error.reason, error.retry_after), (429, 'rateLimitExceeded', 7.0))
        self.assertNotIn('secret', str(error))

    @patch('urllib.request.urlopen', side_effect=lambda *a, **k: (_ for _ in ()).throw(http_error(500, b'<html>oops')))
    def test_non_json_bodies_give_no_reason(self, urlopen):
        with self.assertRaisesRegex(ProviderError, r'^LRCLIB returned HTTP 500\.$'):
            request_json('https://example.test', service='LRCLIB')


class TransientFailureTests(unittest.TestCase):
    @patch('urllib.request.urlopen', side_effect=ConnectionResetError(54, 'Connection reset by peer'))
    def test_dropped_connections_become_named_provider_errors(self, urlopen):
        with self.assertRaisesRegex(ProviderError, r'^LRCLIB connection or response failed \(ConnectionResetError\)\.$'):
            request_json('https://example.test', service='LRCLIB')

    def run_agent(self, lyrics_error):
        import copy
        from lyric_agent.agent import Agent

        class Lyrics:
            calls = 0

            def search(self, title, artist):
                Lyrics.calls += 1
                if Lyrics.calls == 1:
                    raise lyrics_error
                return [{'id': 7, 'trackName': 'T', 'artistName': 'A', 'duration': 24, 'has_lyrics': True, 'has_timestamps': True}]

        class Model:
            name = 'scripted'
            steps = iter([('search_lyrics', {'title': 'T', 'artist': 'A'})] * 2 + ['stop', 'stop'])

            def complete(self, messages, tools, tool_choice='auto'):
                step = next(self.steps)
                if isinstance(step, str):
                    return {'role': 'assistant', 'content': step}, {}
                return {'role': 'assistant', 'content': None, 'tool_calls': [{'id': str(len(messages)), 'type': 'function',
                        'function': {'name': step[0], 'arguments': json.dumps(step[1])}}]}, {}
        events = []
        with tempfile.TemporaryDirectory() as temp:
            try:
                Agent(Model(), Lyrics(), Store(Path(temp) / 't.sqlite'), events.append, videos=object()).discover('T', 'A', 'Spanish')
            except Exception as exc:
                return events, exc, Lyrics.calls
        return events, None, Lyrics.calls

    def test_temporary_tool_failures_are_returned_to_the_agent_to_retry(self):
        events, error, calls = self.run_agent(ProviderError('LRCLIB returned HTTP 503.', 503))
        self.assertEqual(calls, 2)  # the agent retried and the second search worked
        results = [e for e in events if e['kind'] == 'tool_result']
        self.assertIn('may be temporary', results[0]['message'])
        self.assertTrue(results[1]['ok'])

    def test_quota_errors_still_end_the_job_immediately(self):
        events, error, calls = self.run_agent(QuotaExceeded('quota used up', 429, 'quotaExceeded'))
        self.assertIsInstance(error, QuotaExceeded)
        self.assertEqual(calls, 1)
        self.assertEqual(events[-1]['message'], 'quota used up')


class YouTubeQuotaTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.temp.name) / 't.sqlite')
        self.clock = [datetime(2026, 11, 17, 13, 30, tzinfo=ZoneInfo('America/Los_Angeles')).timestamp()]
        with patch.dict(os.environ, {'YOUTUBE_API_KEY': 'test-only'}):
            self.yt = YouTube(cache=self.store, now=lambda: self.clock[0])

    def tearDown(self):
        self.temp.cleanup()

    @patch('lyric_agent.providers.request_json')
    def test_quota_error_is_remembered_and_later_searches_fail_fast(self, request):
        request.side_effect = ProviderError('YouTube Data API returned HTTP 429 (rateLimitExceeded).', 429, 'rateLimitExceeded')
        with self.assertRaisesRegex(QuotaExceeded, r"daily search quota .*try YouTube again in about 30 min"):
            self.yt.search('GIMS Seya')
        self.assertTrue(self.yt.quota()['exhausted'])
        with self.assertRaises(QuotaExceeded):
            self.yt.search('another song')
        self.assertEqual(request.call_count, 1)  # no network while exhausted
        self.clock[0] += 31 * 60  # after the back-off, YouTube is tried again
        self.assertFalse(self.yt.quota()['exhausted'])

    @patch('lyric_agent.providers.request_json')
    def test_other_403s_are_not_mistaken_for_quota(self, request):
        request.side_effect = ProviderError('YouTube Data API returned HTTP 403 (forbidden).', 403, 'forbidden')
        with self.assertRaises(ProviderError) as caught:
            self.yt.search('x')
        self.assertNotIsInstance(caught.exception, QuotaExceeded)
        self.assertFalse(self.yt.quota()['exhausted'])

    @patch('lyric_agent.providers.request_json')
    def test_repeated_searches_are_served_from_cache(self, request):
        request.side_effect = [{'items': [{'id': {'videoId': 'abcdefghijk'}}]},
                               {'items': [{'id': 'abcdefghijk', 'snippet': {'title': 'Seya', 'channelTitle': 'GIMS - Topic'},
                                           'contentDetails': {'duration': 'PT3M'}, 'status': {'embeddable': True}}]}]
        first = self.yt.search('GIMS  Seya')
        again = self.yt.search('gims seya')  # same query after normalising case and spaces
        self.assertEqual(first, again)
        self.assertEqual(request.call_count, 2)  # search.list + videos.list once
        self.yt.exhausted_until = self.clock[0] + 3600
        self.assertEqual(self.yt.search('GIMS Seya'), first)  # cached results still work when exhausted
        self.clock[0] += 8 * 86400  # cache entries expire after a week...
        self.yt.exhausted_until = self.clock[0] + 3600  # ...so a fresh search needs quota again
        with self.assertRaises(QuotaExceeded):
            self.yt.search('GIMS Seya')


class AzureRetryTests(unittest.TestCase):
    def model(self):
        with patch.dict(os.environ, {'AZURE_OPENAI_ENDPOINT': 'https://example.openai.azure.com',
                                     'AZURE_OPENAI_API_KEY': 'test-only', 'AZURE_OPENAI_DEPLOYMENT': 'luna'}):
            model = AzureModel()
        model.waits = []
        model.sleep = model.waits.append
        return model

    @patch('lyric_agent.providers.request_json')
    def test_rate_limits_are_retried_with_the_requested_delay(self, request):
        ok = {'choices': [{'message': {'role': 'assistant', 'content': 'ok'}}]}
        request.side_effect = [ProviderError('429', 429, None, 3.0), ProviderError('429', 429), ok]
        model = self.model()
        message, _ = model.complete([], [])
        self.assertEqual(message['content'], 'ok')
        self.assertEqual(model.waits, [3.0, 4])

    @patch('lyric_agent.providers.request_json', side_effect=ProviderError('400', 400))
    def test_other_errors_are_not_retried(self, request):
        model = self.model()
        with self.assertRaises(ProviderError):
            model.complete([], [])
        self.assertEqual((request.call_count, model.waits), (1, []))

    @patch('lyric_agent.providers.request_json', side_effect=ProviderError('429', 429, None, 60))
    def test_retries_are_bounded(self, request):
        model = self.model()
        with self.assertRaises(ProviderError):
            model.complete([], [])
        self.assertEqual(request.call_count, 4)
        self.assertEqual(model.waits, [20, 20, 20])  # long Retry-After values are capped


class LibraryDeleteTests(unittest.TestCase):
    def test_delete_removes_the_translation_and_only_its_explanations(self):
        with tempfile.TemporaryDirectory() as temp:
            store = Store(Path(temp) / 't.sqlite')
            keep = store.save(DEMO_RECORD, 'Spanish', 'model-a', DEMO_TRANSLATIONS)
            gone = store.save(DEMO_RECORD, 'French', 'model-a', DEMO_TRANSLATIONS)
            store.save_explanation(f"{gone['id']}:L001:m:v", {'explanation': 'x'})
            store.save_explanation(f"{keep['id']}:L001:m:v", {'explanation': 'y'})
            self.assertTrue(store.delete(gone['id']))
            self.assertFalse(store.delete(gone['id']))
            self.assertEqual([a['id'] for a in store.list()], [keep['id']])
            self.assertIsNone(store.get_explanation(f"{gone['id']}:L001:m:v"))
            self.assertIsNotNone(store.get_explanation(f"{keep['id']}:L001:m:v"))


class LinkAndOffsetTests(unittest.TestCase):
    def test_video_ids_are_read_from_common_link_forms(self):
        for text in ['ZMJaSVW6rmQ', 'https://www.youtube.com/watch?v=ZMJaSVW6rmQ&t=42s', 'youtu.be/ZMJaSVW6rmQ?si=x',
                     'https://music.youtube.com/watch?v=ZMJaSVW6rmQ&list=RD', 'https://www.youtube.com/shorts/ZMJaSVW6rmQ',
                     'https://m.youtube.com/watch?v=ZMJaSVW6rmQ', 'https://www.youtube-nocookie.com/embed/ZMJaSVW6rmQ']:
            self.assertEqual(YouTube.video_id_from(text), 'ZMJaSVW6rmQ', text)
        for bad in ['', 'https://evil.example/watch?v=ZMJaSVW6rmQ', 'https://www.youtube.com/watch?v=short', 'not a link']:
            with self.assertRaises(ValueError):
                YouTube.video_id_from(bad)

    def test_relink_copies_the_translation_and_offsets_are_saved(self):
        with tempfile.TemporaryDirectory() as temp:
            store = Store(Path(temp) / 't.sqlite')
            original = store.save(DEMO_RECORD, 'Spanish', 'm', DEMO_TRANSLATIONS)
            music = {'provider': 'youtube', 'id': 'ZMJaSVW6rmQ', 'duration': 24, 'title': 'T', 'channel': 'C', 'alternates': []}
            linked = store.relink(original['id'], music)
            self.assertNotEqual(linked['id'], original['id'])
            self.assertEqual(linked['lines'], original['lines'])
            self.assertEqual((linked['music'], linked['linked_from']), (music, original['id']))
            self.assertEqual(store.relink(original['id'], music)['id'], linked['id'])  # linking twice reuses the copy
            self.assertEqual(len(store.list()), 2)
            self.assertIsNone(store.relink('0' * 24, music))
            self.assertEqual(store.set_offset(linked['id'], 0.754), 0.75)
            self.assertEqual(store.get(linked['id'])['offset'], 0.75)
            self.assertIsNone(store.get(original['id']).get('offset'))


if __name__ == '__main__':
    unittest.main()
