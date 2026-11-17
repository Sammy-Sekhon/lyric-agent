import tempfile
import unittest
from pathlib import Path
from lyric_agent.local_audio import validate_track, LocalLyrics
from lyric_agent.languages import LANGUAGES
from lyric_agent.matching import normalized
from lyric_agent.core import Store

TRACK = {'id': 'a'*64, 'provider': 'local_audio', 'title': 'Song', 'artist': 'Singer', 'duration': 120.5}
RECORD = {'id': 1, 'provider': 'lrclib', 'trackName': 'Song', 'artistName': 'Singer', 'duration': 120,
          'syncedLyrics': '[00:01.00]Hello\n[00:02.00]World', 'albumName': ''}
class Provider:
    def fetch(self, record_id):
        return dict(RECORD)

class LocalTests(unittest.TestCase):
    def test_metadata_validation(self):
        self.assertEqual(validate_track(TRACK), TRACK)
        for patch in ({'duration': float('nan')}, {'duration': True}, {'duration': 7201}, {'id': '../file'}, {'artist': ''}):
            with self.assertRaises(ValueError):
                validate_track(TRACK | patch)

    def test_matching_rechecked_and_uses_audio_duration(self):
        record = LocalLyrics(Provider(), TRACK).fetch(1)
        self.assertEqual(record['duration'], 120.5)
        self.assertEqual(record['music']['id'], TRACK['id'])
        for patch in ({'title': 'Song Live'}, {'artist': 'Other'}, {'duration': 125}):
            with self.assertRaises(ValueError):
                LocalLyrics(Provider(), TRACK | patch).fetch(1)

    def test_unicode_translation_roundtrip_and_file_binding(self):
        with tempfile.TemporaryDirectory() as directory:
            store = Store(Path(directory)/'test.sqlite3')
            record = LocalLyrics(Provider(), TRACK).fetch(1)
            rows = [{'id': 'L001', 'translation': 'ਸਤ ਸ੍ਰੀ ਅਕਾਲ'}, {'id': 'L002', 'translation': 'ਦੁਨੀਆ'}]
            artifact = store.save(record, 'Punjabi (Gurmukhi)', 'test', rows, 'v2-multilingual')
            restored = store.get(artifact['id'])
            self.assertEqual(restored['lines'][0]['translation'], 'ਸਤ ਸ੍ਰੀ ਅਕਾਲ')
            self.assertEqual(restored['lines'][-1]['end'], 120.5)
            second = store.save(record | {'music': TRACK | {'id': 'b'*64}}, 'Punjabi (Gurmukhi)', 'test', rows, 'v2-multilingual')
            self.assertNotEqual(artifact['id'], second['id'])

    def test_punjabi_scripts_available(self):
        self.assertEqual(LANGUAGES['Punjabi (Gurmukhi)'], 'pa-Guru')
        self.assertEqual(LANGUAGES['Punjabi (Shahmukhi)'], 'pa-Arab')
        self.assertGreaterEqual(len(LANGUAGES), 30)

    def test_indic_vowel_marks_remain_distinct_when_matching(self):
        self.assertNotEqual(normalized('ਕਲਾ'), normalized('ਕਲ'))
        self.assertEqual(normalized('Song — Live!'), normalized('song live'))

    def test_confirmed_alternate_match_is_untimed_even_with_only_lrc(self):
        record = LocalLyrics(Provider(), TRACK | {'duration': 160}, allow_mismatch=True).fetch(1)
        self.assertIsNone(record['syncedLyrics'])
        self.assertEqual(record['plainLyrics'], 'Hello\nWorld')
        from lyric_agent.core import parse_lyrics
        lines, timing = parse_lyrics(record)
        self.assertEqual(timing, 'untimed')
        self.assertTrue(all(line['start'] is None for line in lines))

    def test_unconfirmed_alternate_still_rejected(self):
        with self.assertRaises(ValueError):
            LocalLyrics(Provider(), TRACK | {'artist': 'Another artist'}).fetch(1)
