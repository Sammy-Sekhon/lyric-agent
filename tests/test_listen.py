import copy
import hashlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from lyric_agent.agent import Agent
from lyric_agent.align import align_lines, to_lrc
from lyric_agent.core import Store, parse_lyrics, DEMO_TRANSLATIONS
from lyric_agent.listen import UploadCache, YouTubeAudio, collapse_loops

LINES = ['The morning rests against my window', 'I leave a little room for light',
         'Your laughter follows through the hallway', 'And turns the quiet into gold']
STARTS = [2.0, 7.0, 12.0, 18.0]


def heard(misheard=None, drop=()):
    """Word timings as a recogniser would report them, with optional errors."""
    words = []
    for line_no, (line, start) in enumerate(zip(LINES, STARTS)):
        for k, word in enumerate(line.split()):
            if (line_no, k) in drop:
                continue
            text = (misheard or {}).get((line_no, k), word)
            words.append({'word': text, 'start': start + 0.4 * k, 'end': start + 0.4 * k + 0.35, 'p': 0.9})
    return words


class AlignTests(unittest.TestCase):
    def test_exact_transcript_recovers_line_starts(self):
        result = align_lines(LINES, heard(), 24)
        self.assertEqual(result['coverage'], 1)
        for got, want in zip(result['starts'], STARTS):
            self.assertAlmostEqual(got, want, places=2)

    def test_mishearings_and_missing_words_still_anchor(self):
        words = heard(misheard={(0, 1): 'mornin', (2, 2): 'follow', (3, 4): 'cold'}, drop={(1, 0), (1, 1)})
        result = align_lines(LINES, words, 24)
        self.assertEqual(result['coverage'], 1)
        # Line 2 lost its first two words; its start is estimated back from the first match.
        self.assertLess(abs(result['starts'][1] - STARTS[1]), 0.4)

    def test_unmatched_lines_are_interpolated_in_order(self):
        words = [w for w in heard() if not (7 <= w['start'] < 12)]  # second line never heard
        result = align_lines(LINES, words, 24)
        self.assertEqual(result['anchored'], [True, False, True, True])
        self.assertTrue(STARTS[0] < result['starts'][1] < STARTS[2])

    def test_unrelated_transcript_is_refused(self):
        noise = [{'word': w, 'start': i, 'end': i + .3} for i, w in enumerate('zz qq xx vv ww kk'.split())]
        with self.assertRaisesRegex(ValueError, 'unreliable'):
            align_lines(LINES, noise, 24)

    def test_lrc_round_trips_with_gap_markers(self):
        result = align_lines(LINES, heard(), 40)
        starts = result['starts'][:3] + [30.0]
        lrc = to_lrc(LINES, starts, result['ends'], 40)
        lines, timing = parse_lyrics({'duration': 40, 'syncedLyrics': lrc})
        self.assertEqual(timing, 'timed')
        self.assertEqual([l['original'] for l in lines], LINES)
        # The singer stops ~19 s before the last line: line 3 must end early, not run on.
        self.assertLess(lines[2]['end'], 20)

    def test_lyrics_in_one_indic_script_match_speech_heard_in_another(self):
        devanagari = ['थाने विच लैंबो आ खड़ाई गोरीए', 'नी तेरे पिछे हो गई आ लड़ाई गोरीए']
        gurmukhi = 'ਥਾਨੇ ਵਿਚ ਲੈਂਬੋ ਆ ਖੜਾਈ ਗੋਰੀਏ ਨੀ ਤੇਰੇ ਪਿਛੇ ਹੋ ਗਈ ਆ ਲੜਾਈ ਗੋਰੀਏ'.split()
        words = [{'word': w, 'start': 3 + 0.5 * i, 'end': 3.4 + 0.5 * i} for i, w in enumerate(gurmukhi)]
        result = align_lines(devanagari, words, 20)
        self.assertEqual(result['coverage'], 1)
        self.assertAlmostEqual(result['starts'][1], 6.0, places=1)

    def test_whisper_loops_are_collapsed(self):
        words = [{'word': 'la'} for _ in range(9)] + [{'word': 'end'}]
        self.assertEqual([w['word'] for w in collapse_loops(words)], ['la', 'la', 'la', 'end'])


class UploadTests(unittest.TestCase):
    def test_hash_verified_upload_and_rejection(self):
        cache = UploadCache()
        data = b'audio bytes' * 100
        digest = hashlib.sha256(data).hexdigest()
        path = cache.save(io.BytesIO(data), len(data), digest)
        self.assertEqual(cache.path(digest), path)
        self.assertEqual(path.read_bytes(), data)
        with self.assertRaisesRegex(ValueError, 'does not match'):
            cache.save(io.BytesIO(data), len(data), 'a' * 64)
        with self.assertRaisesRegex(ValueError, 'ended early'):
            cache.save(io.BytesIO(data[:10]), len(data), digest)
        self.assertEqual(sorted(p.name for p in cache.dir.iterdir()), [digest])  # no temp leftovers

    def test_old_uploads_are_evicted(self):
        cache = UploadCache(keep=2)
        digests = []
        for n in range(3):
            data = f'file {n}'.encode()
            digests.append(hashlib.sha256(data).hexdigest())
            cache.save(io.BytesIO(data), len(data), digests[-1])
        self.assertIsNone(cache.path(digests[0]))
        self.assertIsNotNone(cache.path(digests[2]))

    @patch.dict(os.environ, {'YOUTUBE_AUDIO_DOWNLOAD': ''})
    def test_youtube_audio_is_opt_in(self):
        with self.assertRaisesRegex(ValueError, 'disabled'):
            YouTubeAudio().fetch('abcdefghijk', tempfile.gettempdir())


PLAIN = {'id': 9, 'trackName': 'Across the Window', 'artistName': 'Sample', 'albumName': '', 'duration': 24,
         'plainLyrics': '\n'.join(LINES), 'syncedLyrics': None, 'instrumental': False}
VIDEO = {'video_id': 'abcdefghijk', 'title': 'Across the Window (Official Video)', 'channel': 'Sample',
         'duration': 31, 'topic_channel': False}


class FakeLyrics:
    def search(self, title, artist):
        return [{'id': 9, 'trackName': PLAIN['trackName'], 'artistName': 'Sample', 'duration': 24,
                 'has_timestamps': False, 'has_lyrics': True}]

    def fetch(self, record_id):
        return copy.deepcopy(PLAIN)


class FakeVideos:
    def search(self, query):
        return [dict(VIDEO)]


class FakeListener:
    available, model = True, 'test-whisper'

    def __init__(self, words=None):
        self.calls = []
        self.words = words if words is not None else [dict(w, start=w['start'] + 7, end=w['end'] + 7) for w in heard()]

    def transcribe(self, music, language=None, progress=lambda d, t: None, notify=lambda t: None):
        self.calls.append((music['provider'], music['id'], language))
        progress(31, 31)
        return {'model': self.model, 'language': language or 'en', 'duration': 31, 'words': self.words, 'seconds': 1}


class ScriptedModel:
    name = 'scripted-test-model'

    def __init__(self, steps):
        self.steps = iter(steps)

    def complete(self, messages, tools):
        self.messages, self.tools = copy.deepcopy(messages), tools
        step = next(self.steps)
        if isinstance(step, str):
            return {'role': 'assistant', 'content': step}, {}
        name, args = step
        return {'role': 'assistant', 'content': None, 'tool_calls': [{'id': str(len(messages)), 'type': 'function',
                'function': {'name': name, 'arguments': json.dumps(args)}}]}, {'total_tokens': 1}


def discover(steps, listener=None):
    with tempfile.TemporaryDirectory() as temp:
        store, events = Store(Path(temp) / 't.sqlite'), []
        model = ScriptedModel(steps)
        try:
            artifact = Agent(model, FakeLyrics(), store, events.append, FakeVideos(), listener).discover('Across the Window', 'Sample', 'Spanish')
        except ValueError as exc:
            return None, events, model, exc
        return artifact, events, model, None


SEARCH = [('search_lyrics', {'title': 'Across the Window', 'artist': 'Sample'}),
          ('search_music_video', {'query': 'Sample Across the Window', 'match_lyrics_record_id': 9})]
FINISH = [('validate_lyrics', {}), ('validate_translation', {'translations': DEMO_TRANSLATIONS}),
          ('save_translation', {'translations': DEMO_TRANSLATIONS})]


class ListeningAgentTests(unittest.TestCase):
    def test_untimed_lyrics_are_aligned_to_the_played_recording(self):
        listener = FakeListener()
        steps = SEARCH + [('select_recording', {'lyrics_record_id': 9, 'video_id': VIDEO['video_id']}),
                          ('transcribe_audio', {'language': 'en'}), ('align_lyrics', {})] + FINISH
        artifact, events, _, error = discover(steps, listener)
        self.assertIsNone(error)
        self.assertEqual(listener.calls, [('youtube', VIDEO['video_id'], 'en')])
        self.assertEqual(artifact['timing'], 'timed')
        self.assertEqual(artifact['timing_source'], 'aligned')
        self.assertEqual([round(l['start']) for l in artifact['lines']], [9, 14, 19, 25])  # +7 s video intro
        self.assertEqual(artifact['transcription'], {'model': 'test-whisper', 'language': 'en', 'vocals': False})
        self.assertTrue(any(e['kind'] == 'progress' for e in events))
        # The same transcript times every word, for word-by-word highlighting.
        self.assertEqual(artifact['words']['coverage'], 1)
        first = artifact['words']['lines']['L001']
        self.assertEqual(len(first), len(LINES[0].split()))
        self.assertAlmostEqual(first[1][0] - first[0][0], 0.4, places=2)
        self.assertAlmostEqual(first[0][0], artifact['lines'][0]['start'], delta=0.05)

    def test_no_lyric_record_is_transcribed_and_inventions_are_rejected(self):
        listener = FakeListener()
        invented = [{'first_word': 0, 'last_word': 5, 'text': 'A completely different verse about the sea'}]
        lines = [{'first_word': 0, 'last_word': 5, 'text': 'The morning rests against my window'},
                 {'first_word': 6, 'last_word': 12, 'text': 'I leave a little room for light'},
                 {'first_word': 13, 'last_word': 18, 'text': 'Your laughter follows through the hallway'},
                 {'first_word': 19, 'last_word': 24, 'text': 'And turns the quiet into gold'}]
        steps = [('search_lyrics', {'title': 'Across the Window', 'artist': 'Sample'}),
                 ('search_music_video', {'query': 'Sample Across the Window', 'match_lyrics_record_id': None}),
                 ('select_recording', {'lyrics_record_id': None, 'video_id': VIDEO['video_id']}),
                 ('transcribe_audio', {'language': ''}),
                 ('segment_transcript', {'lines': invented}),
                 ('segment_transcript', {'lines': lines})] + FINISH
        artifact, events, model, error = discover(steps, listener)
        self.assertIsNone(error)
        self.assertEqual(artifact['timing_source'], 'transcribed')
        self.assertEqual(artifact['source']['provider'], 'transcript')
        self.assertEqual(artifact['lines'][0]['original'], 'The morning rests against my window')
        self.assertAlmostEqual(artifact['lines'][0]['start'], 9.0)
        rejected = [e for e in events if e.get('tool') == 'segment_transcript' and e['ok'] is False]
        self.assertEqual(len(rejected), 1)
        transcript_result = next(m for m in model.messages if m['role'] == 'tool'
                                 and json.loads(m['content']).get('next') == 'segment_transcript')
        self.assertIn('0:The', transcript_result['content'])

    def test_long_lines_are_split_at_pauses_with_text_kept_in_place(self):
        listener = FakeListener()
        whole = [{'first_word': 0, 'last_word': 24, 'text': ' '.join(LINES)}]
        three = [{'id': f'L00{i}', 'translation': t} for i, t in enumerate(['uno', 'dos', 'tres'], 1)]
        steps = [('search_lyrics', {'title': 'Across the Window', 'artist': 'Sample'}),
                 ('search_music_video', {'query': 'q', 'match_lyrics_record_id': None}),
                 ('select_recording', {'lyrics_record_id': None, 'video_id': VIDEO['video_id']}),
                 ('transcribe_audio', {'language': 'en'}), ('segment_transcript', {'lines': whole}),
                 ('validate_lyrics', {}), ('validate_translation', {'translations': three}),
                 ('save_translation', {'translations': three})]
        artifact, _, _, error = discover(steps, listener)
        self.assertIsNone(error)
        # A 25-word "line" is split at the two pauses over 2.5 s; lines 2–3 (2.25 s apart,
        # 13 words together) legitimately stay one phrase. Text stays with its words.
        self.assertEqual([l['original'] for l in artifact['lines']], [LINES[0], LINES[1] + ' ' + LINES[2], LINES[3]])
        self.assertEqual([round(l['start']) for l in artifact['lines']], [9, 14, 25])

    def test_timed_lyrics_never_trigger_transcription(self):
        timed = dict(PLAIN, syncedLyrics='[00:02.00]' + LINES[0] + '\n[00:07.00]' + LINES[1], duration=31)
        listener = FakeListener()
        with patch.object(FakeLyrics, 'fetch', lambda self, rid: copy.deepcopy(timed)):
            _, events, _, _ = discover(SEARCH + [('select_recording', {'lyrics_record_id': 9, 'video_id': VIDEO['video_id']}),
                                                 ('transcribe_audio', {'language': 'en'}), 'x', 'y'], listener)
        self.assertEqual(listener.calls, [])
        self.assertTrue(any('already have timestamps' in e['message'] for e in events if e.get('ok') is False))

    def test_listening_tools_absent_without_a_listener(self):
        _, events, model, _ = discover(SEARCH + [('transcribe_audio', {'language': 'en'}), 'x', 'y'])
        self.assertNotIn('transcribe_audio', [t['function']['name'] for t in model.tools])
        self.assertTrue(any(e['message'] == 'Unknown tool.' for e in events))

    def test_transcription_runs_once_and_align_needs_a_transcript(self):
        listener = FakeListener()
        steps = SEARCH + [('select_recording', {'lyrics_record_id': 9, 'video_id': VIDEO['video_id']}),
                          ('align_lyrics', {}), ('transcribe_audio', {'language': 'en'}),
                          ('transcribe_audio', {'language': 'es'}), ('transcribe_audio', {'language': 'pa'}), 'x', 'y']
        _, events, _, _ = discover(steps, listener)
        errors = [e['message'] for e in events if e.get('ok') is False]
        self.assertIn('Transcribe the audio first.', errors)
        self.assertIn('The recording was already transcribed; use the existing transcript.', errors)
        # Same language twice is refused; one retry in a different language is allowed; no third.
        self.assertEqual([c[2] for c in listener.calls], ['en', 'es'])

    def test_empty_lrclib_entry_falls_through_to_transcription(self):
        # Real LRCLIB shape for "Baile Inolvidable": a lone timestamp and no words.
        empty = {'id': 30348947, 'trackName': 'Baile Inolvidable', 'artistName': 'Bad Bunny', 'albumName': '',
                 'duration': 31, 'syncedLyrics': '[00:20.73] ', 'plainLyrics': None, 'instrumental': False}

        class Lyrics:
            track = {'id': 'a' * 64, 'provider': 'local_audio', 'duration': 31, 'title': 'Baile Inolvidable', 'artist': 'Bad Bunny'}

            def fetch(self, record_id):
                return copy.deepcopy(empty) | {'music': dict(self.track)}
        lines = [{'first_word': 0, 'last_word': 5, 'text': LINES[0]}, {'first_word': 6, 'last_word': 12, 'text': LINES[1]},
                 {'first_word': 13, 'last_word': 18, 'text': LINES[2]}, {'first_word': 19, 'last_word': 24, 'text': LINES[3]}]
        steps = [('fetch_lyrics', {}), ('validate_lyrics', {}), ('transcribe_audio', {'language': 'es'}),
                 ('segment_transcript', {'lines': lines})] + FINISH
        events = []
        with tempfile.TemporaryDirectory() as temp:
            artifact = Agent(ScriptedModel(steps), Lyrics(), Store(Path(temp) / 't.sqlite'), events.append,
                             listener=FakeListener()).run(30348947, 'English')
        first_error = next(e['message'] for e in events if e.get('ok') is False)
        self.assertIn('empty entry', first_error)
        self.assertIn('transcribe_audio', first_error)
        self.assertEqual(artifact['timing_source'], 'transcribed')
        self.assertEqual(artifact['title'], 'Baile Inolvidable')
        self.assertEqual(len(artifact['lines']), 4)

    def test_lyric_line_counts_ignore_empty_timestamps(self):
        from lyric_agent.core import lyric_line_counts
        self.assertEqual(lyric_line_counts({'syncedLyrics': '[04:20.73] ', 'plainLyrics': None}), (0, 0))
        self.assertEqual(lyric_line_counts({'syncedLyrics': '[00:01.00]Hola\n[00:02.00]\n[00:03.00]Adiós', 'plainLyrics': 'Hola\n\nAdiós'}), (2, 2))

    def test_local_file_without_lyrics_requires_listener(self):
        class Local:
            track = {'id': 'a' * 64, 'provider': 'local_audio', 'duration': 31, 'title': 'T', 'artist': 'A'}
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, 'Transcription is not available'):
                Agent(ScriptedModel([]), Local(), Store(Path(temp) / 't.sqlite')).run(None, 'Spanish')


if __name__ == '__main__':
    unittest.main()
