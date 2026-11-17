import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse
from lyric_agent.agent import Agent, DISCOVER_TOOLS
from lyric_agent.core import Store, DEMO_RECORD, DEMO_TRANSLATIONS
from lyric_agent.providers import YouTube, ProviderError, iso_seconds

CANDIDATE = {'id': 7, 'trackName': DEMO_RECORD['trackName'], 'artistName': DEMO_RECORD['artistName'],
             'albumName': '', 'duration': 24, 'instrumental': False, 'has_timestamps': True, 'has_lyrics': True}
TOPIC = {'video_id': 'abcdefghijk', 'title': 'Across the Window', 'channel': 'Sample - Topic',
         'duration': 25, 'topic_channel': True}
MUSIC_VIDEO = {'video_id': 'ZYXWVUTSRQP', 'title': 'Across the Window (Official Video)', 'channel': 'SampleVEVO',
               'duration': 41, 'topic_channel': False}


class FakeLyrics:
    def __init__(self):
        self.searches = []

    def search(self, title, artist):
        self.searches.append((title, artist))
        return [dict(CANDIDATE)]

    def fetch(self, record_id):
        return copy.deepcopy(DEMO_RECORD) | {'id': record_id}


class FakeVideos:
    def __init__(self):
        self.queries = []

    def search(self, query):
        self.queries.append(query)
        return [dict(MUSIC_VIDEO), dict(TOPIC)]


class ScriptedModel:
    name = 'scripted-test-model'

    def __init__(self, steps):
        self.steps = iter(steps)
        self.tools = None

    def complete(self, messages, tools):
        self.tools = tools
        self.messages = copy.deepcopy(messages)
        step = next(self.steps)
        if isinstance(step, str):
            return {'role': 'assistant', 'content': step}, {'total_tokens': 5}
        name, args = step
        return {'role': 'assistant', 'content': None, 'tool_calls': [{'id': str(len(messages)), 'type': 'function',
                'function': {'name': name, 'arguments': json.dumps(args)}}]}, {'total_tokens': 10}


def steps_for(video_id):
    return [('search_lyrics', {'title': 'Across the Window', 'artist': 'Sample'}),
            ('search_music_video', {'query': 'Sample Across the Window audio', 'match_lyrics_record_id': 7}),
            ('select_recording', {'lyrics_record_id': 7, 'video_id': video_id}),
            ('validate_lyrics', {}),
            ('validate_translation', {'translations': DEMO_TRANSLATIONS}),
            ('save_translation', {'translations': DEMO_TRANSLATIONS})]


class DiscoveryTests(unittest.TestCase):
    def run_agent(self, steps):
        with tempfile.TemporaryDirectory() as temp:
            store = Store(Path(temp) / 'test.sqlite')
            events = []
            model = ScriptedModel(steps)
            try:
                result = Agent(model, FakeLyrics(), store, events.append, FakeVideos()).discover('Across the Window', 'Sample', 'Spanish')
            except ValueError as exc:
                return None, events, store.list(), exc
            return result, events, store.list(), None

    def test_duration_matched_topic_upload_keeps_timestamps_and_binds_video(self):
        artifact, events, saved, error = self.run_agent(steps_for(TOPIC['video_id']))
        self.assertIsNone(error)
        self.assertEqual(artifact['timing'], 'timed')
        self.assertEqual(artifact['music']['provider'], 'youtube')
        self.assertEqual(artifact['music']['id'], TOPIC['video_id'])
        self.assertEqual(artifact['duration'], 25)  # playback length, not the LRCLIB length
        self.assertEqual(saved[0]['playback'], 'youtube')
        selection = [e for e in events if e['kind'] == 'selection']
        self.assertEqual(selection[0]['music']['id'], TOPIC['video_id'])
        self.assertTrue(selection[0]['timed'])
        # The 41 s music video breaks timing, so it is not a fallback for a timed artifact.
        self.assertEqual(artifact['music']['alternates'], [])

    def test_timing_compatible_upload_of_same_song_becomes_alternate(self):
        lyric_video = {'video_id': 'LyricVideo1', 'title': 'Sample - Across the Window (Lyrics)', 'channel': 'Fan',
                       'duration': 23.5, 'topic_channel': False}
        other_song = {'video_id': 'OtherSong01', 'title': 'Different Song', 'channel': 'Fan', 'duration': 24, 'topic_channel': False}
        videos = FakeVideos()
        videos.search = lambda query: [dict(TOPIC), lyric_video, other_song, dict(MUSIC_VIDEO)]
        with tempfile.TemporaryDirectory() as temp:
            artifact = Agent(ScriptedModel(steps_for(TOPIC['video_id'])), FakeLyrics(), Store(Path(temp) / 't.sqlite'),
                             videos=videos).discover('A', 'B', 'Spanish')
        self.assertEqual([a['id'] for a in artifact['music']['alternates']], ['LyricVideo1'])

    def test_video_results_list_every_timed_record_they_fit(self):
        model = ScriptedModel(steps_for(TOPIC['video_id']))
        with tempfile.TemporaryDirectory() as temp:
            Agent(model, FakeLyrics(), Store(Path(temp) / 't.sqlite'), videos=FakeVideos()).discover('A', 'B', 'Spanish')
        video_result = json.loads(next(m['content'] for m in model.messages if m['role'] == 'tool' and 'channel' in m['content']))
        fits = {row['video_id']: row['timed_lyrics_record_ids_within_2s'] for row in video_result['results']}
        self.assertEqual(fits, {TOPIC['video_id']: [7], MUSIC_VIDEO['video_id']: []})

    def test_longer_music_video_strips_timestamps(self):
        artifact, events, _, error = self.run_agent(steps_for(MUSIC_VIDEO['video_id']))
        self.assertIsNone(error)
        self.assertEqual(artifact['timing'], 'untimed')
        self.assertTrue(all(line['start'] is None for line in artifact['lines']))

    def test_ids_not_returned_by_searches_are_rejected(self):
        steps = [('search_lyrics', {'title': 'Across the Window', 'artist': 'Sample'}),
                 ('search_music_video', {'query': 'q', 'match_lyrics_record_id': 999}),
                 ('select_recording', {'lyrics_record_id': 7, 'video_id': 'notSeenVid1'}),
                 ('select_recording', {'lyrics_record_id': 999, 'video_id': TOPIC['video_id']}),
                 ('validate_lyrics', {}), 'I could not finish.', 'Still unable.']
        artifact, events, saved, error = self.run_agent(steps)
        self.assertIsNone(artifact)
        self.assertEqual(saved, [])
        self.assertRegex(str(error), 'Still unable')
        errors = [e['message'] for e in events if e.get('ok') is False]
        self.assertIn('match_lyrics_record_id must come from search_lyrics results (or be null).', errors)
        self.assertIn('Choose a video returned by search_music_video.', errors)
        self.assertIn('Choose a lyric record returned by search_lyrics (or null if none exists).', errors)
        self.assertIn('Select a recording first.', errors)

    def test_search_budget_is_enforced(self):
        steps = [('search_lyrics', {'title': 'A', 'artist': 'B'})] * 4 + ['done', 'done']
        _, events, _, _ = self.run_agent(steps)
        self.assertEqual(sum(e.get('tool') == 'search_lyrics' and e.get('ok') for e in events), 3)
        self.assertTrue(any('budget' in e['message'] for e in events if e.get('ok') is False))

    def test_selected_record_tools_are_not_available_in_discovery(self):
        artifact, events, _, _ = self.run_agent([('fetch_lyrics', {}), 'x', 'y'])
        self.assertIsNone(artifact)
        self.assertTrue(any(e['message'] == 'Unknown tool.' for e in events))
        names = [t['function']['name'] for t in DISCOVER_TOOLS]
        self.assertNotIn('fetch_lyrics', names)


class YouTubeProviderTests(unittest.TestCase):
    def test_iso_durations(self):
        self.assertEqual(iso_seconds('PT3M25S'), 205)
        self.assertEqual(iso_seconds('PT1H2M'), 3720)
        self.assertEqual(iso_seconds('P0D'), 0)
        self.assertEqual(iso_seconds('bogus'), 0)

    @patch.dict('os.environ', {'YOUTUBE_API_KEY': 'test-only'})
    @patch('lyric_agent.providers.request_json')
    def test_search_filters_unembeddable_live_and_overlong_videos(self, request):
        ids = ['aaaaaaaaaaa', 'bbbbbbbbbbb', 'ccccccccccc', 'ddddddddddd', '../bad']
        request.side_effect = [
            {'items': [{'id': {'videoId': x}} for x in ids]},
            {'items': [
                {'id': 'bbbbbbbbbbb', 'snippet': {'title': 'Song', 'channelTitle': 'Singer - Topic', 'liveBroadcastContent': 'none'},
                 'contentDetails': {'duration': 'PT3M5S'}, 'status': {'embeddable': True}},
                {'id': 'aaaaaaaaaaa', 'snippet': {'title': 'Song (Video)', 'channelTitle': 'SingerVEVO'},
                 'contentDetails': {'duration': 'PT4M'}, 'status': {'embeddable': False}},
                {'id': 'ccccccccccc', 'snippet': {'title': 'Live', 'channelTitle': 'X', 'liveBroadcastContent': 'live'},
                 'contentDetails': {'duration': 'P0D'}, 'status': {'embeddable': True}},
                {'id': 'ddddddddddd', 'snippet': {'title': '10 hours', 'channelTitle': 'Y'},
                 'contentDetails': {'duration': 'PT10H'}, 'status': {'embeddable': True}}]}]
        results = YouTube().search('Singer Song audio')
        self.assertEqual([r['video_id'] for r in results], ['bbbbbbbbbbb'])
        self.assertTrue(results[0]['topic_channel'])
        self.assertEqual(results[0]['duration'], 185)
        search_query = parse_qs(urlparse(request.call_args_list[0].args[0]).query)
        self.assertEqual(search_query['videoEmbeddable'], ['true'])
        self.assertEqual(parse_qs(urlparse(request.call_args_list[1].args[0]).query)['id'],
                         ['aaaaaaaaaaa,bbbbbbbbbbb,ccccccccccc,ddddddddddd'])

    @patch.dict('os.environ', {'YOUTUBE_API_KEY': ''})
    def test_missing_key_fails_explicitly(self):
        with self.assertRaises(ProviderError):
            YouTube().search('anything')

    @patch.dict('os.environ', {'YOUTUBE_API_KEY': 'test-only'})
    @patch('lyric_agent.providers.request_json', side_effect=ProviderError('Provider returned HTTP 403.'))
    def test_quota_errors_are_not_hidden(self, request):
        with self.assertRaises(ProviderError):
            YouTube().search('anything')
        self.assertEqual(request.call_count, 1)


if __name__ == '__main__':
    unittest.main()
