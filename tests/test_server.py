"""HTTP smoke tests against a real server instance on a scratch database."""
import json
import os
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.parse
import urllib.request

TEMP = tempfile.TemporaryDirectory()
os.environ['LYRIC_AGENT_DB'] = os.path.join(TEMP.name, 'server.sqlite3')
from lyric_agent import server  # noqa: E402  (must follow LYRIC_AGENT_DB)
from lyric_agent.core import DEMO_RECORD, DEMO_TRANSLATIONS  # noqa: E402


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd = server.ThreadingHTTPServer(('127.0.0.1', 0), server.Handler)
        cls.port = cls.httpd.server_port
        threading.Thread(target=cls.httpd.serve_forever, daemon=True).start()
        cls.artifact = server.STORE.save(DEMO_RECORD, 'Spanish', 'test-model', DEMO_TRANSLATIONS)

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def call(self, path, body=None, headers=None):
        base = f'http://127.0.0.1:{self.port}'
        data = json.dumps(body).encode() if body is not None else None
        hdrs = {'Content-Type': 'application/json', 'X-Lyric-Agent': '1', **(headers or {})}
        req = urllib.request.Request(base + path, data=data, headers=hdrs if data else {})
        try:
            with urllib.request.urlopen(req, timeout=5) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_scratch_database_is_used(self):
        self.assertTrue(server.STORE.path.startswith(TEMP.name))
        status, body = self.call('/api/library')
        self.assertEqual([a['id'] for a in body['artifacts']], [self.artifact['id']])

    def test_jobs_run_and_playback_reports_reach_the_gate(self):
        seen = {}

        def task(emit, gate):
            emit({'kind': 'selection', 'message': 'x'})
            seen.update(gate.wait('abcdefghijk', timeout=5))
            return {'done': True}
        job_id = server.start_job(task)
        time.sleep(0.1)
        status, _ = self.call(f'/api/jobs/{job_id}/playback', {'video_id': 'abcdefghijk', 'playable': False, 'code': 150})
        self.assertEqual(status, 200)
        for _ in range(50):
            status, job = self.call(f'/api/jobs/{job_id}')
            if job['status'] != 'running':
                break
            time.sleep(0.05)
        self.assertEqual(job['status'], 'complete')
        self.assertEqual(seen, {'playable': False, 'code': 150})
        status, _ = self.call(f'/api/jobs/{job_id}/playback', {'video_id': 'abcdefghijk', 'playable': True})
        self.assertEqual(status, 404)  # finished jobs accept no more reports

    def test_needs_input_status(self):
        def task(emit, gate):
            raise server.NeedsUserInput('Try another song.')
        job_id = server.start_job(task)
        time.sleep(0.2)
        _, job = self.call(f'/api/jobs/{job_id}')
        self.assertEqual((job['status'], job['error']), ('needs_input', 'Try another song.'))

    def test_explain_validates_and_serves_cache(self):
        self.assertEqual(self.call('/api/explain', {'artifact_id': self.artifact['id'], 'line_id': 'L999'})[0], 404)
        self.assertEqual(self.call('/api/explain', {'artifact_id': 5, 'line_id': 'L001'})[0], 400)
        from lyric_agent.explain import cache_key
        cached = {'explanation': 'Cached.', 'used_wikipedia': False, 'sources': [], 'searches': []}
        server.STORE.save_explanation(cache_key(self.artifact, 'L001', server.MODEL.name), cached)
        if server.MODEL.configured:
            status, body = self.call('/api/explain', {'artifact_id': self.artifact['id'], 'line_id': 'L001'})
            self.assertEqual((status, body['explanation']['explanation']), (200, 'Cached.'))

    def test_model_choice_is_validated(self):
        status, body = self.call('/api/discover', {'title': 'A', 'artist': 'B', 'target': 'Spanish', 'model': 'gpt-x'})
        self.assertEqual((status, body['error']), (400, 'Choose model "azure" or "local".'))
        server.LOCAL._checked = (time.monotonic(), False)  # pretend Ollama is not running
        status, body = self.call('/api/discover', {'title': 'A', 'artist': 'B', 'target': 'Spanish', 'model': 'local'})
        self.assertEqual(status, 503)
        self.assertIn('ollama pull', body['error'])
        server.LOCAL._checked = (time.monotonic(), True)  # pretend Ollama has the model
        saved_languages = server.LOCAL.languages
        server.LOCAL.languages = [l for l in saved_languages if l != 'Punjabi (Shahmukhi)']  # e.g. a Qwen3 model
        try:
            status, body = self.call('/api/discover', {'title': 'A', 'artist': 'B', 'target': 'Punjabi (Shahmukhi)', 'model': 'local'})
            self.assertEqual(status, 400)
            self.assertIn('does not support Punjabi (Shahmukhi)', body['error'])
            _, status_body = self.call('/api/status')
            self.assertNotIn('Punjabi (Shahmukhi)', status_body['models'][1]['languages'])
        finally:
            server.LOCAL.languages = saved_languages
            server.LOCAL._checked = (0.0, False)
        _, status_body = self.call('/api/status')
        self.assertEqual([m['id'] for m in status_body['models']], ['azure', 'local'])

    def test_library_entries_can_be_removed(self):
        extra = server.STORE.save(DEMO_RECORD, 'German', 'test-model', DEMO_TRANSLATIONS)
        self.assertEqual(self.call(f"/api/library/{extra['id']}/delete", {})[0], 200)
        self.assertEqual(self.call(f"/api/library/{extra['id']}/delete", {})[0], 404)
        self.assertEqual(self.call('/api/library/../../etc/delete', {})[0], 400)
        self.assertNotIn(extra['id'], [a['id'] for a in self.call('/api/library')[1]['artifacts']])
        status, _ = self.call(f"/api/library/{self.artifact['id']}/delete", {}, {'X-Lyric-Agent': '0'})
        self.assertEqual(status, 403)

    def test_used_up_search_quota_no_longer_blocks_discovery(self):
        # The agent first looks on the artist's official channel, which needs no search quota.
        from unittest.mock import patch
        server.VIDEOS.exhausted_until = time.time() + 3600
        try:
            with patch.object(server.MODEL, 'key', 'test-only'), patch.object(server.MODEL, 'endpoint', 'https://x.test'), \
                    patch.object(server.MODEL, 'name', 'luna'), patch.object(server.VIDEOS, 'key', 'test-only'), \
                    patch.object(server, 'start_job', return_value='job') as start:
                status, body = self.call('/api/discover', {'title': 'A', 'artist': 'B', 'target': 'Spanish'})
            self.assertEqual((status, body), (202, {'job_id': 'job'}))
            start.assert_called_once()
            _, status_body = self.call('/api/status')
            self.assertTrue(status_body['youtube_quota']['exhausted'])
        finally:
            server.VIDEOS.exhausted_until = 0.0

    def test_music_app_routes(self):
        from unittest.mock import patch
        from lyric_agent.music_app import MusicAppError
        track = {'provider': 'apple_music', 'id': '2A85EF14537DAC46', 'title': 'Ace', 'artist': 'Shubh',
                 'album': 'EP', 'duration': 165.0}

        class FakeMusic:
            available = True
            playing = track

            def now(self):
                return {'running': True, 'state': 'playing', 'track': self.playing, 'position': 3.0, 'sampled_at': 1.0}

            def control(self, action, position=None):
                if action not in ('toggle', 'seek'):
                    raise ValueError('Action must be play, pause, toggle or seek.')
                return self.now()
        music = FakeMusic()
        with patch.object(server, 'MUSIC', music), patch.object(server.MODEL, 'key', 'test-only'), \
                patch.object(server.MODEL, 'endpoint', 'https://x.test'), patch.object(server.MODEL, 'name', 'luna'), \
                patch.object(server, 'start_job', return_value='job') as start:
            self.assertTrue(self.call('/api/status')[1]['apple_music']['available'])
            self.assertEqual(self.call('/api/music/now')[1]['track']['title'], 'Ace')
            self.assertEqual(self.call('/api/music/control', {'action': 'seek', 'position': 10})[0], 200)
            self.assertEqual(self.call('/api/music/control', {'action': 'quit'})[0], 400)
            status, body = self.call('/api/music/translate', {'target': 'English'})
            self.assertEqual((status, body['job_id'], body['track']['id']), (202, 'job', track['id']))
            self.assertEqual(self.call('/api/music/translate', {'target': 'Klingon'})[0], 400)
            music.playing = None
            status, body = self.call('/api/music/translate', {'target': 'English'})
            self.assertEqual(status, 409)
            self.assertIn('Nothing is playing', body['error'])
            self.assertEqual(start.call_count, 1)
            music.now = lambda: (_ for _ in ()).throw(MusicAppError('permission needed'))
            self.assertEqual(self.call('/api/music/now'), (409, {'error': 'permission needed'}))
        music.available = False
        with patch.object(server, 'MUSIC', music):  # other computers: the feature is simply absent
            self.assertFalse(self.call('/api/status')[1]['apple_music']['available'])
            self.assertEqual(self.call('/api/music/now')[0], 503)
            self.assertEqual(self.call('/api/music/translate', {'target': 'English'})[0], 503)

    def test_link_youtube_video_without_search(self):
        video = {'video_id': 'ZMJaSVW6rmQ', 'title': 'Across (Official Audio)', 'channel': 'Sample - Topic',
                 'duration': 24, 'topic_channel': True}
        from unittest.mock import patch
        with patch.object(server.VIDEOS, 'video', return_value=video) as lookup:
            status, body = self.call(f"/api/library/{self.artifact['id']}/link", {'url': 'https://youtu.be/ZMJaSVW6rmQ'})
            self.assertEqual(status, 200)
            lookup.assert_called_once_with('ZMJaSVW6rmQ')
            self.assertEqual(body['artifact']['music']['id'], 'ZMJaSVW6rmQ')
            with patch.object(server.VIDEOS, 'video', return_value=video | {'duration': 60}):
                status, body = self.call(f"/api/library/{self.artifact['id']}/link", {'url': 'ZMJaSVW6rmQ'})
            self.assertEqual(status, 400)
            self.assertIn('would not line up', body['error'])
            status, _ = self.call(f"/api/library/{self.artifact['id']}/link", {'url': 'https://evil.example/x'})
            self.assertEqual(status, 400)
        server.STORE.delete(server.STORE.relink(self.artifact['id'], {'provider': 'youtube', 'id': 'ZMJaSVW6rmQ'})['id'])

    def test_offset_is_validated_and_saved(self):
        self.assertEqual(self.call(f"/api/library/{self.artifact['id']}/offset", {'offset': 1.25}), (200, {'offset': 1.25}))
        self.assertEqual(server.STORE.get(self.artifact['id'])['offset'], 1.25)
        for bad in (31, -31, True, '1', None):
            self.assertEqual(self.call(f"/api/library/{self.artifact['id']}/offset", {'offset': bad})[0], 400, bad)
        self.assertEqual(self.call(f"/api/library/{'0' * 24}/offset", {'offset': 0})[0], 404)
        server.STORE.set_offset(self.artifact['id'], 0)

    def test_romanize_route(self):
        from unittest.mock import patch
        status, body = self.call('/api/romanize', {'artifact_id': self.artifact['id']})
        self.assertEqual((status, body), (200, {'romanization': {'original': {}, 'translation': {}, 'style': 'romanized'}}))  # Latin only: no model
        record = dict(DEMO_RECORD, id='pa-x', syncedLyrics='[00:01.00]ਤੇਰੇ ਬਿਨਾ\n[00:05.00]')
        punjabi = server.STORE.save(record, 'English', 'test-model', [{'id': 'L001', 'translation': 'Without you'}])
        with patch.object(server.MODEL, 'key', 'test-only'), patch.object(server.MODEL, 'endpoint', 'https://x.test'), \
                patch.object(server.MODEL, 'name', 'luna'), patch.object(server, 'start_job', return_value='job'):
            self.assertEqual(self.call('/api/romanize', {'artifact_id': punjabi['id']}), (202, {'job_id': 'job'}))
            cached = {'original': {'L001': 'tere bina'}, 'translation': {}}
            server.STORE.set_romanization(punjabi['id'], 'romanized', cached)
            self.assertEqual(self.call('/api/romanize', {'artifact_id': punjabi['id']}), (200, {'romanization': cached}))
            # The other style is generated separately.
            self.assertEqual(self.call('/api/romanize', {'artifact_id': punjabi['id'], 'style': 'transliterated'}), (202, {'job_id': 'job'}))
            self.assertEqual(self.call('/api/romanize', {'artifact_id': punjabi['id'], 'style': 'x'})[0], 400)
        self.assertEqual(self.call('/api/romanize', {'artifact_id': '../x'})[0], 400)
        self.assertEqual(self.call('/api/romanize', {'artifact_id': '0' * 24})[0], 404)
        server.STORE.delete(punjabi['id'])

    def test_library_search(self):
        status, body = self.call('/api/library?q=' + urllib.parse.quote('VENTANA'))  # a lyric line, any case
        self.assertEqual(status, 200)
        self.assertEqual(body['artifacts'][0]['match']['line_id'], 'L001')
        status, body = self.call('/api/library?q=spanish')  # the target language
        self.assertEqual([a['id'] for a in body['artifacts']], [self.artifact['id']])
        self.assertNotIn('match', body['artifacts'][0])
        self.assertEqual(self.call('/api/library?q=zzzz')[1]['artifacts'], [])

    def test_word_timing_route(self):
        from unittest.mock import patch
        status, body = self.call('/api/words', {'artifact_id': self.artifact['id']})
        self.assertEqual(status, 400)  # no recording to listen to (the sample has none)
        music = {'provider': 'local_audio', 'id': 'a' * 64, 'duration': 24}
        linked = server.STORE.save(dict(DEMO_RECORD, id='w-x', music=music), 'Spanish', 'test-model', DEMO_TRANSLATIONS)
        try:
            with patch.object(type(server.LISTENER), 'available', True), patch.object(server, 'start_job', return_value='job'):
                status, body = self.call('/api/words', {'artifact_id': linked['id']})
                self.assertEqual((status, body.get('need_audio')), (409, True))  # file not shared yet
                with patch.object(server.UPLOADS, 'path', return_value='/tmp/x.mp3'):
                    self.assertEqual(self.call('/api/words', {'artifact_id': linked['id']}), (202, {'job_id': 'job'}))
                words = {'lines': {'L001': [[2.0, 2.4]]}, 'coverage': 0.25, 'timed_lines': 4}
                server.STORE.set_words(linked['id'], words)
                self.assertEqual(self.call('/api/words', {'artifact_id': linked['id']}), (200, {'words': words}))
            self.assertEqual(self.call('/api/words', {'artifact_id': 'nope'})[0], 400)
        finally:
            server.STORE.delete(linked['id'])

    def test_dj_routes(self):
        import hashlib
        import io
        from unittest import mock
        from lyric_agent.dj.service import DJService
        from test_dj_service import stub_renderer
        from test_dj_setagent import three_tracks
        fixtures = three_tracks()
        analyses = {}

        def analyze(path, name=None, progress=lambda m: None):
            sha = hashlib.sha256(open(path, 'rb').read()).hexdigest()
            return dict(analyses[sha], file=name, sha256=sha)
        dj = DJService(server.STORE, TEMP.name, analyze=analyze, renderer=stub_renderer)
        base = f'http://127.0.0.1:{self.port}'
        with mock.patch.object(server, 'DJ', dj), mock.patch('lyric_agent.dj.service.available', return_value=True):
            status, body = self.call('/api/status')
            self.assertTrue(body['dj']['available'])
            shas = []
            for k in range(2):
                data = f'track {k}'.encode()
                sha = hashlib.sha256(data).hexdigest()
                analyses[sha] = fixtures[k]
                req = urllib.request.Request(base + '/api/dj/track', data=data, headers={
                    'Content-Type': 'application/octet-stream', 'X-Lyric-Agent': '1', 'X-Audio-Sha256': sha,
                    'X-File-Name': 'My%20Song%20' + str(k) + '.mp3'})
                with urllib.request.urlopen(req, timeout=5) as r:
                    job_id = json.loads(r.read())['job_id']
                for _ in range(50):
                    _, job = self.call(f'/api/jobs/{job_id}')
                    if job['status'] != 'running':
                        break
                    time.sleep(0.05)
                self.assertEqual(job['status'], 'complete', job.get('error'))
                self.assertEqual(job['artifact']['file'], f'My Song {k}.mp3')
                shas.append(sha)
            bad = urllib.request.Request(base + '/api/dj/track', data=b'zz', headers={
                'Content-Type': 'application/octet-stream', 'X-Lyric-Agent': '1', 'X-Audio-Sha256': 'f' * 64})
            with self.assertRaises(urllib.error.HTTPError) as caught:
                urllib.request.urlopen(bad, timeout=5)
            self.assertEqual(caught.exception.code, 400)
            status, body = self.call('/api/dj/plan', {'tracks': shas[:1], 'model': 'azure'})
            self.assertEqual(status, 400)
            set_id = dj.render({'title': 'S', 'description': '', 'brief': None, 'model': 'm', 'created': 'now',
                                'metrics': {}, 'tokens': 0, 'seconds': 0,
                                'tracks': [{'id': f'T{k + 1}', 'sha256': shas[k], 'file': f'f{k}', 'title': f't{k}',
                                            'artifact_id': None} for k in range(2)],
                                'transitions': [{'from': 'T1', 'to': 'T2', 'reason': 'r',
                                                 'plan': __import__('lyric_agent.dj.planner', fromlist=['plan']).plan(fixtures[0], fixtures[1])}]},
                               [dict(fixtures[k], sha256=shas[k]) for k in range(2)])['id']
            status, body = self.call('/api/dj/sets')
            self.assertEqual(body['sets'][0]['id'], set_id)
            status, body = self.call(f'/api/dj/sets/{set_id}')
            self.assertEqual(body['transitions'][0]['audio'], f'/api/dj/sets/{set_id}/t0.wav')
            with urllib.request.urlopen(base + body['transitions'][0]['audio'], timeout=5) as r:
                self.assertEqual(r.headers['Content-Type'], 'audio/wav')
                self.assertEqual(r.read(), b'RIFF-fake')
            self.assertEqual(self.call(f'/api/dj/sets/{set_id}/t9.wav')[0], 404)
            self.assertEqual(self.call('/api/dj/sets/0000000000000000')[0], 404)

    def test_settings_are_saved_applied_and_never_echoed(self):
        from unittest.mock import patch
        env = os.path.join(TEMP.name, 'settings.env')
        key = 'k' * 39
        with patch.object(server, 'ENV_FILE', server.Path(env)), \
                patch.dict(os.environ, {}, clear=False), \
                patch.object(server.MODEL, 'complete', side_effect=server.ProviderError('x', status=401)), \
                patch.object(server.VIDEOS, '_get', return_value={'items': []}):
            status, body = self.call('/api/settings', {'values': {
                'AZURE_OPENAI_ENDPOINT': 'https://unit.openai.azure.com/openai/v1/chat/completions',
                'AZURE_OPENAI_DEPLOYMENT': 'luna', 'AZURE_OPENAI_API_KEY': key, 'YOUTUBE_API_KEY': key}, 'test': True})
            self.assertEqual(status, 200)
            self.assertNotIn(key, json.dumps(body))
            self.assertEqual(body['settings']['AZURE_OPENAI_ENDPOINT']['value'], 'https://unit.openai.azure.com')
            self.assertTrue(body['checks']['youtube']['ok'])
            self.assertFalse(body['checks']['azure']['ok'])
            self.assertIn('refused', body['checks']['azure']['message'])
            self.assertTrue(server.MODEL.configured)
            self.assertIn(f'YOUTUBE_API_KEY={key}', server.Path(env).read_text())
            status, page = self.call('/api/status')
            self.assertNotIn(key, json.dumps(page))
            status, body = self.call('/api/settings', {'values': {'AZURE_OPENAI_ENDPOINT': 'https://example.com'}})
            self.assertEqual(status, 400)
            status, _ = self.call('/api/settings', {'values': {}}, headers={'X-Lyric-Agent': '0'})
            self.assertEqual(status, 403)
        server.MODEL.__init__()  # back to the environment without the test keys
        server.VIDEOS.key = os.getenv('YOUTUBE_API_KEY', '')

    def test_posts_require_the_app_header(self):
        status, _ = self.call('/api/explain', {'artifact_id': 'x', 'line_id': 'L001'}, {'X-Lyric-Agent': '0'})
        self.assertEqual(status, 403)


if __name__ == '__main__':
    unittest.main()
