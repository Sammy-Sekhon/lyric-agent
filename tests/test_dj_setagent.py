import copy
import json
import tempfile
import unittest
from pathlib import Path
from lyric_agent.core import DEMO_RECORD, DEMO_TRANSLATIONS, Store
from lyric_agent.dj import setagent
from lyric_agent.dj.mixer import set_timeline
from lyric_agent.dj.setagent import SetAgent, check_order
from test_dj_planner import bar_time, track


class Scripted:
    name = 'scripted'

    def __init__(self, steps):
        self.steps, self.seen = iter(steps), []

    def complete(self, messages, tools, tool_choice='auto'):
        self.seen.append(copy.deepcopy(messages))
        step = next(self.steps)
        if isinstance(step, str):
            return {'role': 'assistant', 'content': step}, {}
        calls = step if isinstance(step, list) else [step]
        return {'role': 'assistant', 'content': None, 'tool_calls': [
            {'id': f'{len(messages)}-{i}', 'type': 'function',
             'function': {'name': n, 'arguments': json.dumps(a)}} for i, (n, a) in enumerate(calls)]}, {'total_tokens': 10}


def three_tracks():
    """Three 128-ish BPM tracks with instrumental intros/outros so every pair beatmatches."""
    def make(name, bpm, tonic):
        return track(name, bpm, 96, [[bar_time(bpm, 16), bar_time(bpm, 72)]], tonic=tonic,
                     labels=['intro', 'intro'] + ['vocal'] * 7 + ['outro'] * 3)
    return [make('a', 128, 9), make('b', 126, 4), make('c', 124, 11)]  # Am 8A, Em 9A, Bm 10A


def results(model):
    """Tool results the model saw, by call order."""
    return [json.loads(m['content']) for m in model.seen[-1] if m['role'] == 'tool']


class SetAgentTests(unittest.TestCase):
    def test_full_set_flow_and_server_checks(self):
        model = Scripted([
            ('list_tracks', {}),
            [('transition_options', {'from_id': 'T1', 'to_id': 'T2'}),
             ('transition_options', {'from_id': 'T2', 'to_id': 'T3'})],
            ('save_set', {'title': 'Too early', 'description': ''}),
            ('choose_transition', {'from_id': 'T1', 'to_id': 'T2', 'option': 9, 'reason': 'x'}),
            [('choose_transition', {'from_id': 'T1', 'to_id': 'T2', 'option': 1, 'reason': 'Keys 8A to 9A, same tempo.'}),
             ('validate_set', {'order': ['T1', 'T2', 'T3']})],
            ('choose_transition', {'from_id': 'T2', 'to_id': 'T3', 'option': 1, 'reason': 'Builds into the last song.'}),
            ('validate_set', {'order': ['T1', 'T2', 'T3']}),
            ('save_set', {'title': 'Night drive', 'description': 'Smooth 8A to 10A climb.'}),
        ])
        events = []
        result = SetAgent(model, three_tracks(), emit=events.append).run('keep it smooth')
        self.assertEqual(result['order'], ['T1', 'T2', 'T3'])
        self.assertEqual(result['title'], 'Night drive')
        self.assertEqual([t['reason'] for t in result['transitions']],
                         ['Keys 8A to 9A, same tempo.', 'Builds into the last song.'])
        self.assertTrue(all(t['plan']['vocals']['pass'] for t in result['transitions']))
        self.assertEqual(result['metrics']['transitions'], 2)
        seen = results(model)
        listed = seen[0]['tracks']
        self.assertEqual([t['id'] for t in listed], ['T1', 'T2', 'T3'])
        self.assertEqual(listed[0]['key'], 'Am (8A)')
        self.assertIn('options', seen[1])
        self.assertEqual(seen[3], {'error': 'Validate the complete order successfully before saving.'})
        self.assertIn('option must be 1 to', seen[4]['error'])
        self.assertIn('No transition chosen for T2 -> T3', seen[6]['errors'][0])
        self.assertTrue(seen[8]['valid'])
        request = json.loads(model.seen[0][1]['content'])
        self.assertEqual(request['brief'], 'keep it smooth')
        failures = [e for e in events if e['kind'] == 'tool_result' and not e['ok']]
        self.assertEqual(len(failures), 3)

    def test_validated_set_is_kept_when_the_model_forgets_to_save(self):
        steps = [[('transition_options', {'from_id': 'T1', 'to_id': 'T2'})],
                 [('choose_transition', {'from_id': 'T1', 'to_id': 'T2', 'option': 1, 'reason': 'ok'})],
                 [('validate_set', {'order': ['T1', 'T2']})], 'All done!', 'Really done.']
        result = SetAgent(Scripted(steps), three_tracks()[:2]).run()
        self.assertEqual(result['title'], 'Untitled set')
        with self.assertRaisesRegex(ValueError, 'without a valid set'):
            SetAgent(Scripted(['hello', 'bye']), three_tracks()[:2]).run()

    def test_order_checks(self):
        ids = ['T1', 'T2', 'T3']
        tracks = dict(zip(ids, three_tracks()))
        from lyric_agent.dj.planner import plan
        chosen = {('T1', 'T2'): plan(tracks['T1'], tracks['T2']), ('T2', 'T3'): plan(tracks['T2'], tracks['T3'])}
        self.assertEqual(check_order(['T1', 'T2', 'T3'], ids, chosen), [])
        self.assertIn('Missing tracks: T3', check_order(['T1', 'T2'], ids, chosen)[0])
        self.assertTrue(any('Unknown' in e for e in check_order(['T1', 'T2', 'T9'], ids, chosen)))
        self.assertTrue(any('only once' in e for e in check_order(['T1', 'T2', 'T3', 'T1'], ids, chosen)))
        self.assertIn('No transition chosen for T3 -> T2', check_order(['T3', 'T2', 'T1'], ids, chosen)[0])
        squeezed = dict(chosen)
        squeezed[('T2', 'T3')] = dict(chosen[('T2', 'T3')],
                                      cues=dict(chosen[('T2', 'T3')]['cues'],
                                                mix_start=chosen[('T1', 'T2')]['cues']['b_resume'] + 5))
        self.assertIn('needs 20 s on its own', check_order(ids, ids, squeezed)[0])
        self.assertEqual(check_order('T1,T2', ids, chosen), ['order must be a list of track ids.'])
        self.assertIn('same song', check_order(ids, ids, chosen, twins={('T2', 'T3'), ('T3', 'T2')})[0])
        self.assertEqual(check_order(ids, ids, chosen, twins={('T1', 'T3'), ('T3', 'T1')}), [])  # apart is fine

    def test_bad_inputs(self):
        agent = SetAgent(Scripted([]), three_tracks())
        with self.assertRaisesRegex(ValueError, 'Unknown track id'):
            agent.call('transition_options', {'from_id': 'T1', 'to_id': 'T7'})
        with self.assertRaisesRegex(ValueError, 'two different'):
            agent.call('transition_options', {'from_id': 'T1', 'to_id': 'T1'})
        with self.assertRaisesRegex(ValueError, 'reason'):
            agent.call('choose_transition', {'from_id': 'T1', 'to_id': 'T2', 'option': 1, 'reason': ' '})
        with self.assertRaisesRegex(ValueError, '2 to'):
            SetAgent(Scripted([]), three_tracks()[:1])

    def test_compare_all_rates_every_ordered_pair_in_one_call(self):
        agent = SetAgent(Scripted([]), three_tracks())
        rows, summary = agent.call('compare_all', {})
        self.assertEqual(summary, '6 pairs')
        first = rows['pairs'][0]
        self.assertEqual((first['from'], first['to'], first['keys']), ('T1', 'T2', 'compatible'))
        self.assertIn(first['best'], ('bass_swap', 'stem_swap'))
        self.assertEqual(len(agent.options), 6)  # cached for transition_options

    def test_two_recordings_of_one_song_are_flagged(self):
        ashke = {'how': 'title', 'artifact': {'title': 'Ashke', 'artist': 'Karan Aujla', 'target': 'English',
                                              'lines': [], 'id': 'x'}}
        agent = SetAgent(Scripted([]), three_tracks(), links=[ashke, None, ashke])
        tracks, _ = agent.call('list_tracks', {})
        self.assertEqual(agent.twins, {('T1', 'T3'), ('T3', 'T1')})
        self.assertEqual([t.get('same_song_as') for t in tracks['tracks']], [['T3'], None, ['T1']])
        self.assertIn('same_song_as', setagent.SYSTEM)

    def test_baselines(self):
        tracks = three_tracks()
        base = setagent.baseline_orders(tracks, samples=5)
        self.assertEqual(base['tempo_sorted'], ['T3', 'T2', 'T1'])
        self.assertEqual(sorted(base['greedy']), ['T1', 'T2', 'T3'])
        self.assertEqual(len(base['random']), 5)
        by_id = dict(zip(['T1', 'T2', 'T3'], tracks))
        self.assertIsNone(setagent.evaluate_order(['T1', 'T3', 'T2'], by_id, twins={('T1', 'T3')}))
        apart = setagent.baseline_orders(tracks, twins={('T1', 'T2'), ('T2', 'T1')})['greedy']
        self.assertNotIn(abs(apart.index('T1') - apart.index('T2')), (0, 1))
        m = setagent.evaluate_order(['T1', 'T2', 'T3'], by_id)
        self.assertEqual(m['beatmatched'], 2)
        self.assertLess(m['mean_tempo_delta_pct'], 2)

    def test_set_timeline(self):
        plans = [{'cues': {'mix_start': 100.0, 'mix_end': 120.0, 'b_resume': 30.0}},
                 {'cues': {'mix_start': 150.0, 'mix_end': 160.0, 'b_resume': 8.0}}]
        t = set_timeline(plans, [200.0, 180.0, 90.0])
        # Track 2 at its own 30 s plays at set time 120 (offset 90); track 3 at its own 8 s at 250.
        self.assertEqual(t['offsets'], [0.0, 90.0, 242.0])
        self.assertEqual(t['transitions'][1], {'index': 1, 'start': 240.0, 'end': 250.0})
        self.assertEqual(t['length'], 332.0)
        self.assertEqual(t['spans'][1], {'track': 1, 'from': 30.0, 'to': 150.0})


class LibraryLinkTests(unittest.TestCase):
    def test_fingerprint_title_and_none(self):
        with tempfile.TemporaryDirectory() as folder:
            store = Store(Path(folder) / 'lib.sqlite')
            saved = store.save(DEMO_RECORD, 'Spanish', 'm', DEMO_TRANSLATIONS)
            local = store.relink(saved['id'], {'provider': 'local_audio', 'id': 'f' * 64, 'duration': 24})
            a = {'file': 'whatever.mp3', 'sha256': 'f' * 64}
            b = {'file': 'Original project sample - Across the Window (Official Audio).mp3', 'sha256': 'e' * 64}
            c = {'file': 'Something Else.mp3', 'sha256': 'd' * 64}
            links = setagent.link_library(store, [a, b, c])
        self.assertEqual((links[0]['how'], links[0]['artifact']['id']), ('fingerprint', local['id']))
        self.assertEqual(links[1]['how'], 'title')
        self.assertIsNone(links[2])
        self.assertEqual(len(setagent.timed_lines(links[0])), 4)
        self.assertEqual(setagent.timed_lines(links[1]), [])  # a title match never supplies timing
        self.assertEqual(setagent.lines_around(links[0], before=13)['original'], 'Your laughter follows through the hallway')
        self.assertEqual(setagent.lines_around(links[0], after=13)['original'], 'And turns the quiet into gold')
        self.assertEqual(setagent.link_library(None, [a]), [None])


if __name__ == '__main__':
    unittest.main()
