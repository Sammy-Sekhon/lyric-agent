import json
import tempfile
import unittest
from pathlib import Path
from lyric_agent.core import Store
from lyric_agent.dj.autodj import (
    AutoDJAgent,
    get_auto_set,
    list_auto_sets,
    save_auto_set,
)
from lyric_agent.providers import QuotaExceeded


def call(cid, name, args):
    return {'id': cid, 'function': {'name': name, 'arguments': json.dumps(args)}}


class ScriptedModel:
    name = 'test-model'

    def __init__(self, turns):
        self.turns = list(turns)
        self.seen = []

    def complete(self, messages, tools, tool_choice='auto'):
        self.seen.append(list(messages))
        return self.turns.pop(0), {'total_tokens': 100}


class FakeVideos:
    def __init__(self, channel_map=None, search_map=None, quota_after=None):
        self.channel_map = channel_map or {}
        self.search_map = search_map or {}
        self.quota_after = quota_after
        self.search_calls = 0

    def from_artist_channel(self, artist, title):
        return list(self.channel_map.get((artist, title), []))

    def search(self, query):
        self.search_calls += 1
        if self.quota_after is not None and self.search_calls > self.quota_after:
            raise QuotaExceeded('YouTube Data API quota exceeded.')
        return list(self.search_map.get(query, []))


class AutoDJAgentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.tmp.name) / 'test.sqlite3')

    def tearDown(self):
        self.tmp.cleanup()

    def test_happy_path_channel_search_probe_and_save(self):
        videos = FakeVideos(
            channel_map={
                ('Nujabes', 'Feather'): [
                    {'video_id': 'vid00000001', 'title': 'Feather (Official)', 'channel': 'Nujabes', 'duration': 175},
                ],
            },
            search_map={
                'J Dilla Donuts official audio': [
                    {'video_id': 'vid_blocked', 'title': 'Blocked Upload', 'channel': 'Label', 'duration': 120},
                    {'video_id': 'vid00000002', 'title': 'Donuts (Outro)', 'channel': 'J Dilla - Topic', 'duration': 140},
                ],
            },
        )
        model = ScriptedModel([
            {'role': 'assistant', 'tool_calls': [
                call('c1', 'find_track', {'title': 'Feather', 'artist': 'Nujabes', 'query': 'Nujabes Feather official audio'}),
                call('c2', 'find_track', {'title': 'Donuts', 'artist': 'J Dilla', 'query': 'J Dilla Donuts official audio'}),
            ]},
            {'role': 'assistant', 'tool_calls': [
                call('c3', 'validate_playlist', {'tracks': [
                    {'video_id': 'vid00000001', 'title': 'Feather', 'artist': 'Nujabes', 'reason': 'Warm piano opens the late-night vibe.'},
                    {'video_id': 'vid00000002', 'title': 'Donuts', 'artist': 'J Dilla', 'reason': 'Dusty drums keep the groove relaxed.'},
                ]}),
            ]},
            {'role': 'assistant', 'tool_calls': [
                call('c4', 'save_playlist', {'title': 'Midnight Crate', 'description': 'Two dusty, soulful lo-fi classics.'}),
            ]},
        ])

        def verify(ids):
            return {
                vid: ({'playable': False, 'code': 150} if vid == 'vid_blocked' else {'playable': True, 'code': None})
                for vid in ids
            }

        events = []
        result = AutoDJAgent(model, videos, self.store, emit=events.append, verify=verify).run('Lo-fi hip hop', 'chill study', count=2)
        self.assertEqual(result['kind'], 'youtube_auto')
        self.assertEqual(result['title'], 'Midnight Crate')
        self.assertEqual([t['video_id'] for t in result['tracks']], ['vid00000001', 'vid00000002'])
        self.assertEqual(videos.search_calls, 1)  # Feather came from artist channel without search
        self.assertIn('vid_blocked', self.store.blocked_videos(['vid_blocked', 'vid00000002']))
        self.assertTrue(any(e['kind'] == 'complete' for e in events))

    def test_rejects_invented_duplicate_and_excluded_tracks_then_recovers(self):
        videos = FakeVideos(search_map={
            'q1': [{'video_id': 'vid00000001', 'title': 'Song A', 'channel': 'Ch', 'duration': 200}],
            'q2': [{'video_id': 'vid00000002', 'title': 'Song B', 'channel': 'Ch', 'duration': 210}],
        })
        model = ScriptedModel([
            {'role': 'assistant', 'tool_calls': [
                call('c1', 'find_track', {'title': 'Song A', 'artist': 'Art A', 'query': 'q1'}),
                call('c2', 'find_track', {'title': 'Song B', 'artist': 'Art B', 'query': 'q2'}),
            ]},
            # Invalid: invented video_id and duplicate
            {'role': 'assistant', 'tool_calls': [
                call('c3', 'validate_playlist', {'tracks': [
                    {'video_id': 'invented123', 'title': 'Song A', 'artist': 'Art A', 'reason': 'Nice'},
                    {'video_id': 'vid00000001', 'title': 'Song A', 'artist': 'Art A', 'reason': 'Nice'},
                ]}),
            ]},
            # Valid on retry
            {'role': 'assistant', 'tool_calls': [
                call('c4', 'validate_playlist', {'tracks': [
                    {'video_id': 'vid00000001', 'title': 'Song A', 'artist': 'Art A', 'reason': 'Opener'},
                    {'video_id': 'vid00000002', 'title': 'Song B', 'artist': 'Art B', 'reason': 'Closer'},
                ]}),
            ]},
            # Stops without save_playlist -> server auto-saves the validated playlist
            {'role': 'assistant', 'content': 'All done!'},
        ])
        result = AutoDJAgent(model, videos, self.store).run(
            'House', 'upbeat', count=2,
            exclude=[{'video_id': 'vid_old0000', 'title': 'Old Song', 'artist': 'Old Art'}],
        )
        self.assertEqual([t['video_id'] for t in result['tracks']], ['vid00000001', 'vid00000002'])
        self.assertEqual(result['genre'], 'House')

    def test_quota_hit_after_enough_candidates_allows_shorter_playlist(self):
        videos = FakeVideos(
            search_map={
                'q1': [{'video_id': 'vid00000001', 'title': 'A', 'channel': 'C', 'duration': 180}],
                'q2': [{'video_id': 'vid00000002', 'title': 'B', 'channel': 'C', 'duration': 190}],
            },
            quota_after=2,
        )
        model = ScriptedModel([
            {'role': 'assistant', 'tool_calls': [
                call('c1', 'find_track', {'title': 'A', 'artist': 'X', 'query': 'q1'}),
                call('c2', 'find_track', {'title': 'B', 'artist': 'Y', 'query': 'q2'}),
                call('c3', 'find_track', {'title': 'C', 'artist': 'Z', 'query': 'q3'}),
            ]},
            {'role': 'assistant', 'tool_calls': [
                call('c4', 'validate_playlist', {'tracks': [
                    {'video_id': 'vid00000001', 'title': 'A', 'artist': 'X', 'reason': 'Start'},
                    {'video_id': 'vid00000002', 'title': 'B', 'artist': 'Y', 'reason': 'End'},
                ]}),
            ]},
            {'role': 'assistant', 'tool_calls': [
                call('c5', 'save_playlist', {'title': 'Short Set', 'description': 'Two tracks before quota.'}),
            ]},
        ])
        result = AutoDJAgent(model, videos, self.store).run('Jazz', 'mellow', count=3)
        self.assertEqual(len(result['tracks']), 2)

    def test_persistence_round_trip(self):
        playlist = {
            'id': 'abcdef0123456789',
            'kind': 'youtube_auto',
            'title': 'Night Drive',
            'description': 'Synthwave cruising.',
            'genre': 'Synthwave',
            'mood': 'late-night drive',
            'created': '2026-12-06T00:00:00+00:00',
            'tracks': [{'video_id': 'vid00000001', 'title': 'Nightcall', 'artist': 'Kavinsky', 'channel': 'Kavinsky', 'duration': 258, 'reason': 'Iconic opener'}],
        }
        save_auto_set(self.tmp.name, playlist)
        listed = list_auto_sets(self.tmp.name)
        self.assertEqual(len(listed), 1)
        self.assertEqual(listed[0]['id'], 'abcdef0123456789')
        loaded = get_auto_set(self.tmp.name, 'abcdef0123456789')
        self.assertEqual(loaded['title'], 'Night Drive')
        self.assertIsNone(get_auto_set(self.tmp.name, '0000000000000000'))
        with self.assertRaises(ValueError):
            get_auto_set(self.tmp.name, '../bad')


if __name__ == '__main__':
    unittest.main()
