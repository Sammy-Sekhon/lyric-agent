import unittest
from lyric_agent.dj import theory as t


class CamelotTests(unittest.TestCase):
    def test_wheel(self):
        cases = {('C', 'major'): '8B', ('A', 'minor'): '8A', ('G', 'major'): '9B', ('E', 'minor'): '9A',
                 ('F', 'major'): '7B', ('D', 'minor'): '7A', ('B', 'major'): '1B', ('G#', 'minor'): '1A',
                 ('Db', 'major'): '3B', ('Bb', 'minor'): '3A', ('E', 'major'): '12B', ('C#', 'minor'): '12A',
                 ('F#', 'major'): '2B', ('Eb', 'minor'): '2A', ('C', 'minor'): '5A', ('Eb', 'major'): '5B'}
        for (pitch, mode), code in cases.items():
            self.assertEqual(t.camelot(t.pitch_class(pitch), mode), code, (pitch, mode))
        self.assertEqual(len({t.camelot(pc, m) for pc in range(12) for m in ('major', 'minor')}), 24)

    def test_distance(self):
        self.assertEqual(t.camelot_distance('8A', '8A'), 0)
        self.assertEqual(t.camelot_distance('8A', '9A'), 1)
        self.assertEqual(t.camelot_distance('12A', '1A'), 1)  # wraps around
        self.assertEqual(t.camelot_distance('8A', '8B'), 1)  # relative major/minor
        self.assertEqual(t.camelot_distance('8A', '9B'), 2)
        self.assertEqual(t.camelot_distance('1B', '7B'), 6)
        self.assertTrue(t.compatible('5A', '4A'))
        self.assertFalse(t.compatible('5A', '7A'))
        with self.assertRaises(ValueError):
            t.parse_camelot('13A')

    def test_best_shift(self):
        am, bbm = (9, 'minor'), (10, 'minor')  # 8A and 3A: far apart, but one semitone
        self.assertEqual(t.best_shift(am, bbm), {'shift': -1, 'camelot': '8A', 'distance': 0, 'compatible': True})
        self.assertEqual(t.best_shift(am, (4, 'minor'))['shift'], 0)  # Em = 9A already fits
        # Bm (10A) is two wheel steps from Am, and two semitones down lands exactly on 8A.
        self.assertEqual(t.best_shift(am, (11, 'minor')), {'shift': -2, 'camelot': '8A', 'distance': 0, 'compatible': True})
        self.assertFalse(t.best_shift(am, (11, 'minor'), max_shift=1)['compatible'])


class TempoTests(unittest.TestCase):
    def test_half_and_double_time(self):
        self.assertEqual(t.tempo_relation(140, 70)['factor'], 2.0)
        self.assertEqual(t.tempo_relation(70, 140)['factor'], 0.5)
        r = t.tempo_relation(128, 124)
        self.assertEqual(r['factor'], 1.0)
        self.assertAlmostEqual(r['delta'], -0.03125, places=5)
        self.assertAlmostEqual(r['stretch'], 128 / 124, places=4)
        self.assertEqual(t.tempo_relation(174, 90)['factor'], 2.0)  # 180 vs 174
        with self.assertRaises(ValueError):
            t.tempo_relation(0, 120)

    def test_strategy(self):
        self.assertEqual(t.choose_strategy(0.05), 'beatmatch')
        self.assertEqual(t.choose_strategy(0.08), 'echo_out')  # vocals would audibly stretch
        self.assertEqual(t.choose_strategy(0.08, vocals_overlap=False), 'beatmatch')
        self.assertEqual(t.choose_strategy(-0.12, vocals_overlap=False), 'echo_out')

    def test_bpm_from_beats(self):
        beats = [i * 0.5 for i in range(20)]
        beats.insert(7, 3.3)  # one spurious beat
        self.assertAlmostEqual(t.bpm_from_beats(beats), 120.0, places=6)


class IntervalTests(unittest.TestCase):
    def test_merge_and_overlap(self):
        self.assertEqual(t.merge([[5, 6], [1, 2], [2, 3], [3.4, 4]], gap=0.5), [[1, 4], [5, 6]])
        a, b = [[0, 10], [20, 30]], [[10, 20]]
        self.assertEqual(t.overlap_seconds(a, b), 0.0)  # touching is not overlapping
        self.assertEqual(t.overlap_seconds(a, [[9, 21]]), 2.0)
        self.assertEqual(t.overlap_seconds(a, t.shift(b, 0.5)), 0.5)
        self.assertEqual(t.overlap_seconds([], a), 0.0)
        self.assertEqual(t.total([[0, 2], [1, 3]]), 3.0)
        self.assertEqual(t.clip([[0, 5], [8, 12]], 3, 10), [[3, 5], [8, 10]])

    def test_lyric_mask(self):
        lines = [{'start': 10.0, 'end': 13.0}, {'start': 13.5, 'end': 40.0}, {'start': 60.0, 'end': None},
                 {'start': None, 'end': None}]
        self.assertEqual(t.lyric_intervals(lines, pad=0.5, max_line=10),
                         [[9.5, 24.0], [59.5, 70.5]])  # second line capped at 10 s, last line assumed 10 s
        self.assertEqual(t.lyric_intervals(lines, duration=65)[-1][1], 65)

    def test_envelope_mask(self):
        times = [i * 0.1 for i in range(100)]
        values = [0] * 100
        for i in list(range(10, 30)) + list(range(33, 50)) + [70]:  # 0.3 s dropout, then a blip
            values[i] = 1
        windows = t.envelope_intervals(times, values, 0.5, min_gap=0.75, min_length=0.3, pad=0.0)
        self.assertEqual(len(windows), 1)
        self.assertAlmostEqual(windows[0][0], 0.95)
        self.assertAlmostEqual(windows[0][1], 4.95)
        self.assertEqual(t.envelope_intervals([], [], 0), [])

    def test_union_of_stem_and_lyrics_catches_unlisted_ad_libs(self):
        stem, lyrics = [[30, 32]], [[10, 20]]
        mask = t.union(stem, lyrics)
        self.assertEqual(mask, [[10, 20], [30, 32]])
        self.assertGreater(t.overlap_seconds(mask, [[31, 40]]), 0)


class PhraseTests(unittest.TestCase):
    def test_phrase_offset_follows_changes(self):
        novelty = [0.0] * 40
        for i in (2, 10, 18, 26, 34):
            novelty[i] = 1.0
        self.assertEqual(t.best_phrase_offset(novelty, 8), 2)
        self.assertEqual(t.best_phrase_offset([], 8), 0)
        self.assertEqual(t.phrase_starts([0, 2, 4, 6, 8, 10], bars=2, offset=1), [2, 6, 10])


class MaskTests(unittest.TestCase):
    def test_lyrics_widen_the_stem_mask_and_cli_reads_lrc(self):
        import tempfile
        from pathlib import Path
        from lyric_agent.dj.analysis import with_lyrics
        from lyric_agent.dj.__main__ import load_lyrics
        base = {'duration': 30.0, 'vocals': {'stem': [[2.0, 4.0]], 'threshold_db': -40.0, 'seconds': 2.0}}
        self.assertEqual(with_lyrics(base, [])['vocals']['mask_source'], 'stem')
        with tempfile.TemporaryDirectory() as folder:
            lrc = Path(folder) / 'a.lrc'
            lrc.write_text('[00:03.00]hola\n[00:06.00]\n[00:20.00]adios\n', encoding='utf-8')
            lines = load_lyrics(str(lrc), 30.0)
        result = with_lyrics(base, lines)['vocals']
        self.assertEqual(result['mask_source'], 'stem+lyrics')
        self.assertEqual(result['mask'], [[2.0, 6.5], [19.5, 30.0]])
        self.assertEqual(base['vocals'].get('mask'), None)  # cached analysis is not mutated


if __name__ == '__main__':
    unittest.main()
