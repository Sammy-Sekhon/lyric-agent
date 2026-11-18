import copy
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from lyric_agent.agent import Agent
from lyric_agent.core import DEMO_RECORD, DEMO_TRANSLATIONS, Store
from lyric_agent.music_app import PERMISSION_HELP, MusicApp, MusicAppError, parse_now
from lyric_agent.providers import ProviderError, QuotaExceeded, Wikidata, YouTube

SEP = '\x1f'
TRACK = {'provider': 'apple_music', 'id': '2A85EF14537DAC46', 'title': 'Across the Window',
         'artist': 'Original project sample', 'album': 'EP', 'duration': 24.0}


class Done:
    def __init__(self, stdout='', returncode=0, stderr=''):
        self.stdout, self.returncode, self.stderr = stdout, returncode, stderr


class MusicAppTests(unittest.TestCase):
    def app(self, *outputs, platform='darwin'):
        calls = []

        def run(args, **kwargs):
            calls.append(args[2])
            out = outputs[min(len(calls), len(outputs)) - 1]
            if isinstance(out, Exception):
                raise out
            return out
        clock = iter(range(0, 10000, 10))  # every reading is 10 s apart: no caching between calls
        with patch('shutil.which', return_value='/usr/bin/osascript'):
            app = MusicApp(run=run, platform=platform, app=Path('/'), clock=lambda: next(clock))
        return app, calls

    def test_now_playing_is_parsed_with_locale_decimals(self):
        out = SEP.join(['playing', 'Ace', 'Shubh', 'Chapter IV - EP', '165,0', '33,813', '2A85EF14537DAC46'])
        app, calls = self.app(Done(out))
        now = app.now()
        self.assertEqual(now['track'], {'provider': 'apple_music', 'id': '2A85EF14537DAC46', 'title': 'Ace',
                                        'artist': 'Shubh', 'album': 'Chapter IV - EP', 'duration': 165.0})
        self.assertEqual((now['state'], now['position'], now['sampled_at']), ('playing', 33.813, 5.0))
        self.assertIn('is not running', calls[0])  # never launches the Music app by polling

    def test_not_running_stopped_and_bad_output(self):
        self.assertEqual(parse_now('not_running'), {'running': False, 'state': 'stopped', 'track': None, 'position': 0.0})
        self.assertIsNone(parse_now('stopped')['track'])
        with self.assertRaises(MusicAppError):
            parse_now('playing' + SEP + 'only two')

    def test_permission_and_timeout_errors_explain_what_to_do(self):
        app, _ = self.app(Done(returncode=1, stderr='execution error: Not authorized to send Apple events to Music. (-1743)'))
        with self.assertRaisesRegex(MusicAppError, 'Automation'):
            app.now()
        self.assertIn('Privacy & Security', PERMISSION_HELP)
        app, _ = self.app(subprocess.TimeoutExpired('osascript', 120))
        with self.assertRaisesRegex(MusicAppError, 'click OK'):
            app.now()

    def test_controls_are_whitelisted(self):
        playing = Done(SEP.join(['paused', 'Ace', 'Shubh', 'EP', '165', '10', 'X']))
        app, calls = self.app(playing)
        app.control('seek', 42.5)
        self.assertIn('set player position to 42.500', calls[1])
        app.control('toggle')
        self.assertIn('playpause', calls[4])  # each control: read, act, read again
        for bad in [('quit', None), ('seek', -1), ('seek', 'x'), ('seek', True)]:
            with self.assertRaises(ValueError):
                app.control(*bad)

    def test_unavailable_off_macos_or_when_disabled(self):
        app, _ = self.app(Done(), platform='linux')
        self.assertFalse(app.available)
        with self.assertRaises(MusicAppError):
            app.now()
        with patch.dict(os.environ, {'APPLE_MUSIC_APP': '0'}):
            self.assertFalse(self.app(Done())[0].available)


class Scripted:
    name = 'scripted'

    def __init__(self, steps):
        self.steps, self.messages = iter(steps), []

    def complete(self, messages, tools, tool_choice='auto'):
        self.messages, self.tools = copy.deepcopy(messages), [t['function']['name'] for t in tools]
        step = next(self.steps)
        if isinstance(step, str):
            return {'role': 'assistant', 'content': step}, {}
        return {'role': 'assistant', 'content': None, 'tool_calls': [{'id': str(len(messages)), 'type': 'function',
                'function': {'name': step[0], 'arguments': json.dumps(step[1])}}]}, {'total_tokens': 10}


class Lyrics:
    def __init__(self, duration=24):
        self.duration = duration

    def search(self, title, artist):
        return [{'id': 7, 'trackName': DEMO_RECORD['trackName'], 'artistName': DEMO_RECORD['artistName'],
                 'duration': self.duration, 'has_lyrics': True, 'has_timestamps': True}]

    def fetch(self, record_id):
        return copy.deepcopy(DEMO_RECORD) | {'id': record_id, 'duration': self.duration}


TRANSLATE = [('validate_lyrics', {}), ('validate_translation', {'translations': DEMO_TRANSLATIONS}), ('save_translation', {})]


class FollowMusicAppTests(unittest.TestCase):
    def run_follow(self, steps, duration=24):
        events = []
        with tempfile.TemporaryDirectory() as temp:
            model = Scripted(steps)
            result = Agent(model, Lyrics(duration), Store(Path(temp) / 't.sqlite'), events.append).follow('Spanish', TRACK)
        return result, events, model

    def test_reads_now_playing_finds_lyrics_and_keeps_timing(self):
        steps = [('select_lyrics', {'lyrics_record_id': 7}), ('now_playing', {'stray': 1}),
                 ('search_lyrics', {'title': 'Across the Window', 'artist': 'Original project sample'}),
                 ('select_lyrics', {'lyrics_record_id': 7})] + TRANSLATE
        result, events, model = self.run_follow(steps, duration=24.9)
        self.assertEqual(result['music'], TRACK)
        self.assertEqual(result['timing'], 'timed')
        self.assertEqual(result['duration'], 24.0)  # the playing track's length
        self.assertEqual(events[2]['message'], 'Call now_playing first.')
        self.assertNotIn('transcribe_audio', model.tools)  # no audio access in this mode
        self.assertTrue(any(e['kind'] == 'selection' and e['music'] == TRACK for e in events))

    def test_other_lengths_become_reading_only(self):
        steps = [('now_playing', {}), ('search_lyrics', {'title': 'A', 'artist': 'B'}),
                 ('select_lyrics', {'lyrics_record_id': 7})] + TRANSLATE
        result, events, _ = self.run_follow(steps, duration=40)
        self.assertEqual(result['timing'], 'untimed')
        self.assertIn('Reading-only', [e['message'] for e in events if e['kind'] == 'tool_result'][2])

    def test_needs_a_music_app_track(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):
                Agent(Scripted([]), Lyrics(), Store(Path(temp) / 't.sqlite')).follow('Spanish', None)


class ArtistChannelTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.temp.name) / 't.sqlite')

    def tearDown(self):
        self.temp.cleanup()

    @patch('lyric_agent.providers.request_json')
    def test_wikidata_names_the_artists_channel_and_is_cached(self, request):
        channel = 'UC3XBkDeCVXCoCofFgfUZXGw'
        request.side_effect = [
            {'search': [{'id': 'Q1', 'label': 'Ashke', 'match': {'text': 'Ashke'}},  # a song, not the artist
                        {'id': 'Q58008320', 'label': 'Karan Aujla', 'match': {'text': 'Karan Aujla'}}]},
            {'entities': {'Q58008320': {'claims': {'P2397': [
                {'rank': 'normal', 'mainsnak': {'datavalue': {'value': channel}}},
                {'rank': 'deprecated', 'mainsnak': {'datavalue': {'value': 'UC' + 'x' * 22}}},
                {'rank': 'normal', 'mainsnak': {'datavalue': {'value': 'not-a-channel'}}}]}}}}]
        wiki = Wikidata(cache=self.store)
        self.assertEqual(wiki.youtube_channels('Karan Aujla'), [channel])
        self.assertEqual(wiki.youtube_channels('karan  AUJLA'), [channel])  # cached by normalized name
        self.assertEqual(request.call_count, 2)
        self.assertEqual(request.call_args_list[1].args[0].count('Q1'), 0)  # only the matching entity is read

    @patch('lyric_agent.providers.request_json')
    def test_song_is_found_in_channel_uploads_without_search(self, request):
        channel = 'UC3XBkDeCVXCoCofFgfUZXGw'

        class Artists:
            def youtube_channels(self, artist):
                return [channel]
        page1 = {'items': [{'snippet': {'title': 'Ashke (Music Video) Karan Aujla', 'resourceId': {'videoId': 'Pd1yGW_g2T8'}}},
                           {'snippet': {'title': 'Ashkeyaan (other song)', 'resourceId': {'videoId': 'aaaaaaaaaaa'}}}],
                 'nextPageToken': 'p2'}
        page2 = {'items': [{'snippet': {'title': 'ASHKE. out now #shorts', 'resourceId': {'videoId': 'pv4P4ehRiQI'}}}]}
        details = {'items': [
            {'id': 'Pd1yGW_g2T8', 'snippet': {'title': 'Ashke (Music Video)', 'channelTitle': 'Karan Aujla'},
             'contentDetails': {'duration': 'PT3M38S'}, 'status': {'embeddable': True}},
            {'id': 'pv4P4ehRiQI', 'snippet': {'title': 'ASHKE. out now', 'channelTitle': 'Karan Aujla'},
             'contentDetails': {'duration': 'PT20S'}, 'status': {'embeddable': True}}]}
        request.side_effect = [page1, page2, details]
        with patch.dict(os.environ, {'YOUTUBE_API_KEY': 'test-only'}):
            yt = YouTube(cache=self.store, artists=Artists())
        found = yt.from_artist_channel('Karan Aujla', 'Ashke')
        self.assertEqual([(v['video_id'], v['duration'], v['source']) for v in found], [('Pd1yGW_g2T8', 218, 'artist_channel')])
        urls = [c.args[0] for c in request.call_args_list]
        self.assertTrue(all('/search?' not in u for u in urls))  # no 100-unit search
        self.assertIn('playlistId=UU3XBkDeCVXCoCofFgfUZXGw', urls[0])
        request.side_effect = [details]
        yt.from_artist_channel('Karan Aujla', 'Ashke')  # uploads list is cached
        self.assertEqual(request.call_count, 4)


class Videos:
    """Fake YouTube provider: one channel upload, and a search that may be out of quota."""
    def __init__(self, channel, search_error=None):
        self.channel, self.search_error, self.searches = channel, search_error, 0

    def from_artist_channel(self, artist, title):
        return [dict(v) for v in self.channel]

    def search(self, query):
        self.searches += 1
        if self.search_error:
            raise self.search_error
        return [{'video_id': 'bbbbbbbbbbb', 'title': 'Across the Window (Official Audio)', 'channel': 'X - Topic',
                 'duration': 24, 'topic_channel': True}]


UPLOAD = {'video_id': 'aaaaaaaaaaa', 'title': 'Across the Window (Video)', 'channel': 'Sample', 'duration': 24,
          'topic_channel': False, 'source': 'artist_channel'}


class ChannelFirstDiscoveryTests(unittest.TestCase):
    def discover(self, videos, steps):
        events = []
        with tempfile.TemporaryDirectory() as temp:
            result = Agent(Scripted(steps), Lyrics(), Store(Path(temp) / 't.sqlite'), events.append, videos=videos) \
                .discover('Across the Window', 'Original project sample', 'Spanish')
        return result, events

    def test_channel_upload_is_used_without_a_search(self):
        videos = Videos([UPLOAD])
        steps = [('search_lyrics', {'title': 'Across the Window', 'artist': 'Original project sample'}),
                 ('search_music_video', {'query': 'sample across the window', 'match_lyrics_record_id': 7}),
                 ('select_recording', {'lyrics_record_id': 7, 'video_id': 'aaaaaaaaaaa'})] + TRANSLATE
        result, events = self.discover(videos, steps)
        self.assertEqual((videos.searches, result['music']['id'], result['timing']), (0, 'aaaaaaaaaaa', 'timed'))
        self.assertIn("from the artist's channel", [e['message'] for e in events if e['kind'] == 'tool_result'][1])

    def test_used_up_search_quota_lets_the_agent_keep_channel_results(self):
        videos = Videos([UPLOAD], QuotaExceeded('quota used up', 429, 'quotaExceeded'))
        steps = [('search_lyrics', {'title': 'Across the Window', 'artist': 'Original project sample'}),
                 ('search_music_video', {'query': 'q', 'match_lyrics_record_id': 7}),
                 ('search_music_video', {'query': 'q official audio', 'match_lyrics_record_id': 7}),
                 ('select_recording', {'lyrics_record_id': 7, 'video_id': 'aaaaaaaaaaa'})] + TRANSLATE
        result, events = self.discover(videos, steps)
        self.assertEqual(result['music']['id'], 'aaaaaaaaaaa')
        failed = [e for e in events if e['kind'] == 'tool_result' and e['ok'] is False]
        self.assertIn('choose from the videos already found', failed[0]['message'])

    def test_with_nothing_on_the_channel_a_used_up_quota_still_ends_the_job(self):
        videos = Videos([], QuotaExceeded('quota used up', 429, 'quotaExceeded'))
        steps = [('search_music_video', {'query': 'q', 'match_lyrics_record_id': None})]
        with self.assertRaises(QuotaExceeded):
            self.discover(videos, steps)

    def test_channel_lookup_failures_fall_back_to_search(self):
        class Broken(Videos):
            def from_artist_channel(self, artist, title):
                raise ProviderError('Wikidata returned HTTP 429.', 429)
        videos = Broken([])
        steps = [('search_lyrics', {'title': 'Across the Window', 'artist': 'Original project sample'}),
                 ('search_music_video', {'query': 'q', 'match_lyrics_record_id': 7}),
                 ('select_recording', {'lyrics_record_id': 7, 'video_id': 'bbbbbbbbbbb'})] + TRANSLATE
        result, events = self.discover(videos, steps)
        self.assertEqual((videos.searches, result['music']['id']), (1, 'bbbbbbbbbbb'))
        self.assertTrue(any('Artist channel lookup skipped' in e['message'] for e in events))


if __name__ == '__main__':
    unittest.main()
