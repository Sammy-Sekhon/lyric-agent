import unittest
from lyric_agent.words import line_words, word_timing


def heard(*rows):
    return [{'word': w, 'start': s, 'end': e} for w, s, e in rows]


class WordTimingTests(unittest.TestCase):
    def test_matched_words_take_heard_times_and_the_rest_are_spread(self):
        words = heard(('pensaba', 3.6, 4.0), ('que', 4.0, 4.2), ('contigo', 4.3, 4.9), ('envejecer', 6.0, 7.2))
        times = line_words('Pensaba que contigo iba a envejecer', 3.57, 9.33, words)
        self.assertEqual(len(times), 6)
        self.assertEqual(times[0], [3.6, 4.0])
        self.assertEqual(times[2], [4.3, 4.9])
        self.assertEqual(times[5], [6.0, 7.2])
        # "iba a" was not heard: placed inside the gap, in order.
        self.assertTrue(4.9 <= times[3][0] < times[4][0] < 6.0)
        self.assertEqual(times, sorted(times))

    def test_too_little_heard_gives_no_timing(self):
        words = heard(('hola', 1.0, 1.3))
        self.assertIsNone(line_words('one two three four five', 0.5, 4.0, words))
        self.assertIsNone(line_words('one two three', 0.5, 4.0, []))

    def test_only_words_inside_the_line_window_are_used(self):
        # The same word sung in the next line must not be borrowed.
        words = heard(('love', 1.0, 1.4), ('you', 1.5, 1.8), ('love', 9.0, 9.4), ('you', 9.5, 9.8))
        self.assertEqual(line_words('love you', 0.9, 5.0, words), [[1.0, 1.4], [1.5, 1.8]])
        self.assertEqual(line_words('love you', 8.8, 12.0, words), [[9.0, 9.4], [9.5, 9.8]])

    def test_punctuation_and_scripts(self):
        # A dash token has no letters: it keeps its slot. Devanagari speech matches Gurmukhi lyrics.
        words = heard(('बाबे', 2.0, 2.4), ('दी', 2.4, 2.6), ('सानू', 2.7, 3.1))
        times = line_words('ਬਾਬੇ ਦੀ — ਸਾਨੂੰ', 1.9, 5.0, words)
        self.assertEqual(len(times), 4)
        self.assertEqual(times[0], [2.0, 2.4])
        self.assertEqual(times[3], [2.7, 3.1])

    def test_word_timing_over_lines(self):
        lines = [{'id': 'L001', 'original': 'love you', 'start': 0.9, 'end': 5.0},
                 {'id': 'L002', 'original': 'never heard', 'start': 5.0, 'end': 8.0},
                 {'id': 'L003', 'original': 'untimed', 'start': None, 'end': None}]
        words = heard(('love', 1.0, 1.4), ('you', 1.5, 1.8))
        out = word_timing(lines, words, {'model': 'm'})
        self.assertEqual(out['lines'], {'L001': [[1.0, 1.4], [1.5, 1.8]]})
        self.assertEqual((out['coverage'], out['timed_lines'], out['model']), (0.5, 2, 'm'))
        with self.assertRaises(ValueError):
            word_timing(lines[2:], words)


class SearchAndLanguageTests(unittest.TestCase):
    def test_guess_language_from_script(self):
        from lyric_agent.words import guess_language
        self.assertEqual(guess_language([{'original': 'ਬਾਬੇ ਦੀ ਸਾਨੂੰ, yeah'}]), 'pa')
        self.assertIsNone(guess_language([{'original': 'Pensaba que contigo'}]))  # Latin: Whisper detects it

    def test_search_key_ignores_case_and_accents_but_keeps_matching_indic(self):
        from lyric_agent.core import search_key
        self.assertIn(search_key('titi'), search_key('Tití Me Preguntó'))
        self.assertIn(search_key('ਸਾਨੂੰ'), search_key('ਬਾਬੇ ਦੀ ਸਾਨੂੰ'))

    def test_transcripts_of_isolated_vocals_are_cached_apart(self):
        import os, tempfile
        from unittest.mock import patch
        from lyric_agent import listen
        t = listen.Transcriber(tempfile.mkdtemp())
        with patch.object(listen, 'vocals_available', return_value=True):
            vocal = t._cache_file('local_audio:x', 'pa')
        with patch.object(listen, 'vocals_available', return_value=False):
            mix = t._cache_file('local_audio:x', 'pa')
        self.assertNotEqual(vocal, mix)
        with patch.dict(os.environ, {'WHISPER_VOCALS': '0'}):
            self.assertFalse(listen.vocals_available())


if __name__ == '__main__':
    unittest.main()
