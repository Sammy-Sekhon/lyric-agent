import importlib.util
import unittest
from lyric_agent.dj import theory
from lyric_agent.dj.planner import Overlap, plan, validate_plan


def track(name, bpm, bars, vocals, tonic=9, mode='minor', lufs=-9.0, labels=None):
    """A synthetic analysis: a steady 4/4 grid, 8-bar phrases, and a vocal mask."""
    beat = 60 / bpm
    beats = [round(i * beat, 6) for i in range(bars * 4 + 1)]
    downbeats = beats[::4]
    duration = beats[-1]
    phrases = []
    for i, first in enumerate(range(0, bars, 8)):
        start, end = downbeats[first], downbeats[min(first + 8, bars)]
        sung = theory.total(theory.clip(vocals, start, end)) / (end - start)
        label = labels[i] if labels else ('vocal' if sung > 0.15 else 'break')
        phrases.append({'start': start, 'end': end, 'bars': min(8, bars - first), 'first_bar': first,
                        'vocal': sung, 'label': label, 'db': -10.0 if sung > 0.15 else -15.0})
    return {'file': name, 'sha256': name * 4, 'duration': duration, 'bpm': bpm, 'bpm_start': bpm, 'bpm_end': bpm,
            'beats': beats, 'downbeats': downbeats, 'phrases': phrases, 'lufs': lufs,
            'key': {'tonic': tonic, 'mode': mode, 'name': theory.key_name(tonic, mode),
                    'camelot': theory.camelot(tonic, mode)},
            'vocals': {'mask': vocals, 'stem': vocals, 'threshold_db': -40.0, 'mask_source': 'stem'}}


def bar_time(bpm, bar):
    return bar * 4 * 60 / bpm


class PlannerTests(unittest.TestCase):
    def test_close_tempos_and_instrumental_ends_give_a_clean_bass_swap(self):
        a = track('a', 128, 96, [[bar_time(128, 2), bar_time(128, 72)]],
                  labels=['intro'] + ['vocal'] * 8 + ['outro'] * 3)
        b = track('b', 124, 96, [[bar_time(124, 16), bar_time(124, 90)]], tonic=4,  # Em = 9A, next to Am = 8A
                  labels=['intro', 'intro'] + ['vocal'] * 9 + ['outro'])
        p = plan(a, b)
        self.assertEqual(p['strategy'], 'bass_swap')
        self.assertEqual(validate_plan(p), [])
        self.assertEqual(p['vocals']['planned_overlap_seconds'], 0.0)
        self.assertIsNone(p['vocals']['a_vocal_fade_at'])  # primary rule: nothing needed muting
        ramp = p['tempo_ramp']
        self.assertEqual(ramp[0]['a_speed'], 1.0)    # A untouched where the overlap starts
        self.assertEqual(ramp[-1]['b_speed'], 1.0)   # B untouched where it continues alone
        self.assertGreaterEqual(p['cues']['mix_out_a'], bar_time(128, 72) - 1e-6)  # after A's last vocal
        mix = p['overlap']['mix']
        self.assertTrue(all(y > x for x, y in zip(mix, mix[1:])))
        a_auto = p['automation']['a']
        self.assertTrue(all(curve[-1][1] == 0 for curve in a_auto.values()))  # A fully out at the end

    def test_far_tempos_echo_out_and_the_tail_never_meets_b_vocals(self):
        a = track('a', 170, 64, [[0.5, bar_time(170, 60)]])
        b = track('b', 120, 64, [[0.2, 100.0]])  # B sings from its very first beat
        p = plan(a, b)
        self.assertEqual(p['strategy'], 'echo_out')
        self.assertIn('tempos differ', p['reasons'][0])
        self.assertEqual(validate_plan(p), [])
        self.assertTrue(p['vocals']['pass'])
        self.assertGreater(p['cues']['b_drop'], p['cues']['mix_out_a'])

    def test_vocals_everywhere_use_the_secondary_rule(self):
        a = track('a', 128, 96, [[0, bar_time(128, 96)]])
        b = track('b', 128, 96, [[bar_time(128, 4), bar_time(128, 96)]])
        p = plan(a, b)
        self.assertIn(p['strategy'], ('bass_swap', 'stem_swap'))
        fade = p['vocals']['a_vocal_fade_at']
        self.assertIsNotNone(fade)
        first_b = p['vocals']['b_mask_mix'][0][0]
        self.assertLessEqual(fade, first_b - 2 * 60 / 128 + 1e-6)  # >= 2 beats before B sings
        self.assertEqual(p['vocals']['planned_overlap_seconds'], 0.0)
        cut_bar = p['automation']['a']['vocals'][-1][0]
        self.assertLess(cut_bar, p['overlap']['bars'])

    def test_clashing_keys_swap_harmony_at_one_downbeat(self):
        a = track('a', 128, 96, [[0, bar_time(128, 70)]], tonic=9)           # Am 8A
        b = track('b', 126, 96, [[bar_time(126, 20), 200]], tonic=3)         # D#m 2A
        p = plan(a, b)
        self.assertEqual(p['strategy'], 'stem_swap')
        auto = p['automation']
        self.assertEqual(auto['a']['other'][-1], auto['b']['other'][-1][:1] + [0])  # A harmony gone where B's arrives
        self.assertFalse(p['key']['compatible'])

    def test_forced_beatmatch_is_refused_when_tempos_are_far(self):
        a = track('a', 170, 64, [[0, 10]])
        b = track('b', 120, 64, [[0, 10]])
        with self.assertRaisesRegex(ValueError, 'bass_swap is not possible'):
            plan(a, b, 'bass_swap')
        with self.assertRaises(ValueError):
            plan(a, b, 'scratch')

    def test_half_time_tracks_are_beatmatched_by_counting_b_twice(self):
        a = track('a', 140, 96, [[0, bar_time(140, 70)]])
        b = track('b', 71, 48, [[bar_time(71, 12), 300]])
        p = plan(a, b)
        self.assertEqual(p['tempo']['factor'], 2.0)
        self.assertIn(p['strategy'], ('bass_swap', 'stem_swap'))
        self.assertAlmostEqual(p['overlap']['b_bars'], p['overlap']['bars'] / 2)

    def test_inconsistent_beat_grids_are_rejected(self):
        a = track('a', 128, 64, [[0, 1]])
        b = track('b', 128, 64, [[0, 1]])
        b['beats'] = [t / 2 for t in b['beats']]  # B tracked at double time but factor says 1
        self.assertFalse(Overlap(a, b, 32, 0, 8, 1.0).valid)
        self.assertTrue(Overlap(a, a, 32, 0, 8, 1.0).valid)

    def test_validate_plan(self):
        a = track('a', 170, 64, [[0.5, 20]])
        b = track('b', 120, 64, [[0.2, 30]])
        good = plan(a, b)
        self.assertEqual(validate_plan(good), [])
        broken = dict(good, vocals=dict(good['vocals'], **{'pass': False}), cues=dict(good['cues'], mix_end=0))
        errors = validate_plan(broken)
        self.assertTrue(any('vocals apart' in e for e in errors))
        self.assertTrue(any('end after' in e for e in errors))


class BeatGridTests(unittest.TestCase):
    def test_cleans_missed_extra_and_half_time_beats(self):
        period = 0.36
        truth = [5 + k * period for k in range(200)]
        tracked = [t for k, t in enumerate(truth) if k % 7]                   # missed beats
        tracked += [truth[k] + period / 2 for k in range(0, 200, 11)]           # extra half beats
        tracked.sort()
        grid = theory.beat_grid(tracked, truth[::4], duration=80)
        self.assertTrue(grid['steady'])
        self.assertAlmostEqual(grid['bpm'], 60 / period, delta=0.5)
        self.assertLess(grid['median_residual_ms'], 1)
        self.assertEqual(len(grid['runs']), 1)
        # Phase follows the tracker's downbeats (every 4th true beat from 5.0 s). The first
        # true beat was one of the missed ones, so the grid starts a beat later.
        bars_from_first = (grid['downbeats'][0] - 5) / (4 * period)
        self.assertAlmostEqual(bars_from_first, round(bars_from_first), places=3)

    def test_a_jump_starts_a_new_run(self):
        first = [k * 0.9 for k in range(30)]
        second = [first[-1] + 2.3 + k * 0.9 for k in range(30)]  # a skit: the grid restarts off phase
        grid = theory.beat_grid(first + second, first[::4] + second[::4], duration=60)
        self.assertTrue(grid['steady'])
        self.assertEqual(len(grid['runs']), 2)

    def test_period_prefers_the_pulse_that_explains_half_and_double_gaps(self):
        beats, t = [], 0.0
        for k in range(120):  # a tracker alternating between 0.36 s and 0.72 s gaps
            t += 0.36 if (k // 10) % 2 else 0.72
            beats.append(t)
        self.assertAlmostEqual(theory.beat_period(beats), 0.36, places=2)
        self.assertEqual(theory.run_bpm([{'start': 0, 'end': 60, 'bpm': 166}, {'start': 60, 'end': 300, 'bpm': 180}],
                                        100, 300), 180)
        many = [{'start': 0, 'end': 60, 'bpm': 166}] + [{'start': 60 + 20 * i, 'end': 75 + 20 * i, 'bpm': 180 + (i % 2)}
                                                         for i in range(10)]
        self.assertAlmostEqual(theory.run_bpm(many, 0, 300), 180.5)  # many short 180 runs beat one 166 run


@unittest.skipUnless(importlib.util.find_spec('pedalboard') and importlib.util.find_spec('numpy'),
                     'pedalboard not installed (requirements-dj.txt)')
class StretchTests(unittest.TestCase):
    def test_bars_land_within_ten_ms_after_stretching(self):
        import numpy as np
        from lyric_agent.dj.mixer import curve, stretch
        sr = 44100
        src = [1.0 + k * 2.0 for k in range(9)]                        # 120 BPM bars
        out = [1.875 * (1.0 + 0.004 * k) for k in range(8)]           # ramping towards ~124 BPM bars
        mix = [1.0]
        for d in out:
            mix.append(mix[-1] + d)
        audio = np.zeros((2, int(20 * sr)), dtype='float32')
        clicks = [t + 0.5 * b for t in src[:-1] for b in range(4)]
        for c in clicks:
            audio[:, int(c * sr):int(c * sr) + 64] = np.hanning(64)
        y, _ = stretch(audio, src, mix)
        self.assertEqual(y.shape[-1], round(mix[-1] * sr) - round(mix[0] * sr))
        env = np.abs(y.mean(axis=0))
        errors = []
        for c in clicks:
            k = min(int((c - src[0]) // 2.0), 7)
            expect = mix[k] + (c - src[k]) * (mix[k + 1] - mix[k]) / 2.0 - mix[0]
            i, w = int(expect * sr), int(0.05 * sr)
            errors.append(abs((np.argmax(env[max(0, i - w):i + w]) + max(0, i - w)) / sr - expect))
        self.assertLess(max(errors), 0.010)
        self.assertEqual(list(np.round(curve([[0, 0], [2, 1]], [0, 1, 2, 3]), 3)), [0.0, 0.5, 1.0, 1.0])

    def test_limiter_is_transparent_below_the_ceiling(self):
        import numpy as np
        from lyric_agent.dj.mixer import limit
        t = np.arange(44100) / 44100
        quiet = np.stack([0.1 * np.sin(2 * np.pi * 440 * t)] * 2).astype('float32')
        self.assertIs(limit(quiet), quiet)  # pedalboard's limiter turned this up by 4.7 dB
        loud = quiet * 15
        loud[:, 30000:] *= 0.05  # a loud passage, then a quiet one
        out = limit(loud, ceiling_db=-1.0)
        self.assertLessEqual(float(np.abs(out).max()), 10 ** (-1 / 20) + 1e-6)
        self.assertTrue(np.allclose(out[:, 33000:], loud[:, 33000:]))  # back to unity after release


if __name__ == '__main__':
    unittest.main()
