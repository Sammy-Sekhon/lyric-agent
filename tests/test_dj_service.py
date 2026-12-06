import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from lyric_agent.core import Store
from lyric_agent.dj import service
from lyric_agent.dj.mixer import set_timeline
from lyric_agent.dj.planner import plan
from lyric_agent.dj.service import DJService, browser_set, playback
from test_dj_planner import bar_time, track
from test_dj_setagent import Scripted, three_tracks


def stub_renderer(plans, analyses, folder, progress=lambda k: None):
    for k in range(len(plans)):
        progress(k)
        (folder / f't{k}.wav').write_bytes(b'RIFF-fake')
    return set_timeline(plans, [a['duration'] for a in analyses]), [0.0] * len(analyses)


class PlaybackMapTests(unittest.TestCase):
    def test_beatmatch_and_echo_maps(self):
        a, b, c = three_tracks()
        p = plan(a, b)
        info = playback(p, offset=50.0)
        self.assertEqual(info['start'], round(50 + p['cues']['mix_start'], 4))
        self.assertEqual(info['b_map']['track'][-1], p['cues']['b_resume'])
        self.assertTrue(info['start'] <= info['handoff'] <= info['end'])
        far = track('far', 170, 64, [[0.5, bar_time(170, 60)]])
        slow = track('slow', 120, 64, [[0.2, 100.0]])
        echo = plan(far, slow)
        self.assertEqual(echo['strategy'], 'echo_out')
        info = playback(echo, offset=0.0)
        self.assertEqual(info['handoff'], echo['cues']['b_drop'])   # lyrics switch when B drops in
        self.assertEqual(info['b_map']['track'], [echo['cues']['mix_in_b'], echo['cues']['b_resume']])

    def test_browser_set_spans_overlap_the_windows_by_the_crossfade(self):
        a, b, _ = three_tracks()
        p = plan(a, b)
        timeline = set_timeline([p], [a['duration'], b['duration']])
        result = {'title': 'T', 'description': '', 'brief': None, 'model': 'm', 'created': 'now', 'metrics': {},
                  'tokens': 1, 'seconds': 1,
                  'tracks': [{'id': 'T1', 'sha256': 'a' * 64, 'file': 'a.mp3', 'title': 'A', 'artifact_id': None},
                             {'id': 'T2', 'sha256': 'b' * 64, 'file': 'b.mp3', 'title': 'B', 'artifact_id': None}],
                  'transitions': [{'from': 'T1', 'to': 'T2', 'reason': 'r', 'plan': p}]}
        out = browser_set('0123456789abcdef', result, timeline, [0.0, -2.0])
        first, second = out['spans']
        self.assertEqual(first['to'], round(p['cues']['mix_start'] + service.XFADE, 4))
        self.assertTrue(second['fade_in'] and not second['fade_out'])
        self.assertAlmostEqual(second['at'], out['transitions'][0]['end'] - service.XFADE, places=3)
        self.assertEqual(out['transitions'][0]['audio'], '/api/dj/sets/0123456789abcdef/t0.wav')
        self.assertEqual(out['tracks'][1]['gain_db'], -2.0)


class ServiceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.temp.name) / 'lib.sqlite')
        self.tracks = {}
        fixtures = three_tracks()

        def analyze(path, name=None, progress=lambda m: None):
            sha = hashlib.sha256(Path(path).read_bytes()).hexdigest()
            return dict(self.tracks[sha], file=name, sha256=sha)
        self.service = DJService(self.store, self.temp.name, analyze=analyze, renderer=stub_renderer)
        self.shas = []
        for k, fixture in enumerate(fixtures):
            data = f'song {k}'.encode()
            sha = hashlib.sha256(data).hexdigest()
            self.tracks[sha] = fixture
            self.service.receive(io.BytesIO(data), len(data), sha, f'Song {k}.mp3')
            self.shas.append(sha)

    def tearDown(self):
        self.temp.cleanup()

    def test_upload_analyze_plan_and_serve(self):
        path = self.service.uploads.path(self.shas[0])
        self.assertEqual(path.suffix, '.mp3')  # decoders that go by extension work
        facts = self.service.analyze_task(self.shas[0])(lambda e: None, None)
        self.assertEqual((facts['file'], facts['facts']['key']), ('Song 0.mp3', 'Am (8A)'))
        model = Scripted([
            [('transition_options', {'from_id': 'T1', 'to_id': 'T2'}), ('transition_options', {'from_id': 'T2', 'to_id': 'T3'})],
            [('choose_transition', {'from_id': 'T1', 'to_id': 'T2', 'option': 1, 'reason': 'a'}),
             ('choose_transition', {'from_id': 'T2', 'to_id': 'T3', 'option': 1, 'reason': 'b'})],
            [('validate_set', {'order': ['T1', 'T2', 'T3']})],
            [('save_set', {'title': 'Test set', 'description': 'd'})]])
        events = []
        out = self.service.plan_task(self.shas, 'smooth', model)(events.append, None)
        self.assertEqual(out['title'], 'Test set')
        self.assertEqual([t['file'] for t in out['tracks']], ['Song 0.mp3', 'Song 1.mp3', 'Song 2.mp3'])
        self.assertNotIn('path', out['tracks'][0])  # server temp paths never reach the browser
        self.assertEqual(len(out['transitions']), 2)
        self.assertIn('Rendering transition 2 of 2', [e['message'] for e in events if e['kind'] == 'progress'])
        self.assertEqual(self.service.get_set(out['id'])['title'], 'Test set')
        self.assertEqual(self.service.list_sets()[0]['id'], out['id'])
        self.assertEqual(self.service.transition_file(out['id'], '1').read_bytes(), b'RIFF-fake')
        self.assertIsNone(self.service.transition_file(out['id'], '7'))
        saved = json.loads((Path(self.temp.name) / 'data' / 'dj' / 'sets' / out['id'] / 'set.json').read_text())
        self.assertEqual(saved['agent']['order'], ['T1', 'T2', 'T3'])

    def test_input_checks(self):
        with self.assertRaisesRegex(ValueError, '2 to'):
            self.service.plan_task(self.shas[:1], None, None)
        with self.assertRaisesRegex(ValueError, 'once'):
            self.service.plan_task([self.shas[0], self.shas[0]], None, None)
        with self.assertRaisesRegex(ValueError, 'no longer loaded'):
            self.service.plan_task([self.shas[0], 'f' * 64], None, None)
        with self.assertRaisesRegex(ValueError, 'under 500'):
            self.service.plan_task(self.shas, 'x' * 501, None)
        with self.assertRaisesRegex(ValueError, 'fingerprint'):
            self.service.receive(io.BytesIO(b'x'), 1, 'nope', 'a.mp3')
        with self.assertRaises(ValueError):
            self.service.receive(io.BytesIO(b'x'), 1, 'f' * 64, 'a.mp3')  # bytes do not match the fingerprint
        with self.assertRaises(ValueError):
            self.service.get_set('../../etc')
        with self.assertRaises(ValueError):
            self.service.transition_file('0123456789abcdef', '../x')


if __name__ == '__main__':
    unittest.main()
