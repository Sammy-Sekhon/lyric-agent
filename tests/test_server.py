"""HTTP smoke tests against a real server instance on a scratch database."""
import json
import os
import tempfile
import threading
import time
import unittest
import urllib.error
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

    def test_posts_require_the_app_header(self):
        status, _ = self.call('/api/explain', {'artifact_id': 'x', 'line_id': 'L001'}, {'X-Lyric-Agent': '0'})
        self.assertEqual(status, 403)


if __name__ == '__main__':
    unittest.main()
