"""Stage 3: choose cue points and a transition so the two vocals never overlap.

Pure Python over two analyses (see analysis.py). Every candidate is a pair of phrase
starts; the planner maps both tracks' vocal masks into mix time and rejects or repairs
any candidate where they would be heard together. The result is a self-contained plan
the mixer renders and the app can replay.

Mix time: 0 is the start of track A. A plays untouched until the transition starts and
B plays untouched after it ends, so only the transition window is ever processed.
"""
from . import theory

PLAN_VERSION = 'dj-plan-v1'
STRATEGIES = ('auto', 'bass_swap', 'stem_swap', 'echo_out')
BEATMATCH_LIMIT = 0.10      # max tempo difference when only instrumentals overlap
VOCAL_STRETCH_LIMIT = 0.06  # stricter when B sings during the stretched overlap
LABEL_OUT = {'outro': 3, 'break': 2, 'intro': 1}
LABEL_IN = {'intro': 3, 'break': 2}


def _interp(x, xs, ys):
    """Linear interpolation (and extrapolation at the ends) of ys over increasing xs."""
    if x <= xs[0]:
        i = 0
    elif x >= xs[-1]:
        i = len(xs) - 2
    else:
        lo, hi = 0, len(xs) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            lo, hi = (mid, hi) if xs[mid] <= x else (lo, mid)
        i = lo
    x0, x1 = xs[i], xs[i + 1]
    return ys[i] + (ys[i + 1] - ys[i]) * (x - x0) / (x1 - x0)


def _nearest(times, t):
    return min(range(len(times)), key=lambda k: abs(times[k] - t))


def _phrase_at(analysis, bar):
    for phrase in analysis['phrases']:
        if phrase['first_bar'] <= bar < phrase['first_bar'] + phrase['bars']:
            return phrase
    return {'label': 'vocal'}


def _bar_seconds(analysis):
    d = analysis['downbeats']
    gaps = sorted(b - a for a, b in zip(d, d[1:]))
    return gaps[len(gaps) // 2]


class Overlap:
    """Beatmatched overlap of `bars` output bars of four A beats, starting on A's downbeat
    `i`, against B from its downbeat `j`, B counted at `factor` (70 BPM ~ 140 BPM).

    The grid is built from beats, not downbeats: trackers count beats consistently but
    often disagree on where bars are (the same song gave 56 bars in one file and 85 in
    another). The common tempo ramps bar by bar from A's own bar length (bar 0, A
    untouched) to B's (last bar, B untouched), so both ends join the original audio."""

    MAX_STRETCH = 0.15

    def __init__(self, a, b, i, j, bars, factor):
        self.a_d, self.b_d = a['downbeats'], b['downbeats']
        self.i, self.j, self.bars, self.factor = i, j, bars, factor
        self.a_beats, self.b_beats = a['beats'], b['beats']
        self.ia = _nearest(self.a_beats, self.a_d[i])
        self.jb = _nearest(self.b_beats, self.b_d[j])
        self.b_index = list(range(len(self.b_beats)))
        self.valid = (self.ia + 4 * bars < len(self.a_beats)
                      and self.jb + 4 * bars / factor < len(self.b_beats))
        if not self.valid:
            return
        a_src = [self.a_beats[self.ia + 4 * k] for k in range(bars + 1)]
        b_src = [self.b_pos(k) for k in range(bars + 1)]
        self.a_src, self.b_src = a_src, b_src
        self.out, self.mix = [], [a_src[0]]
        for k in range(bars):
            w = k / (bars - 1) if bars > 1 else 1.0
            a_len, b_len = a_src[k + 1] - a_src[k], b_src[k + 1] - b_src[k]
            if a_len <= 0 or b_len <= 0 or abs(b_len / a_len - 1) > self.MAX_STRETCH:
                self.valid = False  # beat grids disagree (missed beats or wrong factor)
                return
            self.out.append(a_len + (b_len - a_len) * w)
            self.mix.append(self.mix[-1] + self.out[-1])

    def b_pos(self, k):
        return _interp(self.jb + 4 * k / self.factor, self.b_index, self.b_beats)

    @property
    def start(self):
        return self.mix[0]

    @property
    def end(self):
        return self.mix[-1]

    def a_to_mix(self, t):
        return _interp(t, self.a_src, self.mix)

    def b_to_mix(self, t):
        return _interp(t, self.b_src, self.mix)

    def mix_to_bar(self, t):
        return _interp(t, self.mix, list(range(self.bars + 1)))

    def a_mask(self, mask):
        return [[self.a_to_mix(s), self.a_to_mix(e)] for s, e in theory.clip(mask, self.a_src[0], self.a_src[-1])]

    def b_mask(self, mask):
        return [[self.b_to_mix(s), self.b_to_mix(e)] for s, e in theory.clip(mask, self.b_src[0], self.b_src[-1])]

    def tempo_ramp(self):
        return [{'bar': k, 'seconds': round(self.out[k], 4),
                 'a_speed': round((self.a_src[k + 1] - self.a_src[k]) / self.out[k], 5),
                 'b_speed': round((self.b_src[k + 1] - self.b_src[k]) / self.out[k], 5),
                 'bpm': round(240 / self.out[k] * 1, 2)} for k in range(self.bars)]


def _beatmatch_candidates(a, b, tempo, bars_options=(16, 8)):
    a_mask, b_mask = a['vocals']['mask'], b['vocals']['mask']
    out = []
    a_starts = [p['first_bar'] for p in a['phrases'] if a['downbeats'][p['first_bar']] >= 0.4 * a['duration']]
    b_starts = [p['first_bar'] for p in b['phrases'] if b['downbeats'][p['first_bar']] <= 0.5 * b['duration']]
    for bars in bars_options:
        for i in a_starts:
            for j in b_starts:
                ov = Overlap(a, b, i, j, bars, tempo['factor'])
                if not ov.valid:
                    continue
                a_mix, b_mix = ov.a_mask(a_mask), ov.b_mask(b_mask)
                b_sings = theory.total(b_mix) > 0
                if b_sings and abs(tempo['delta']) > VOCAL_STRETCH_LIMIT:
                    continue  # B's voice would be audibly stretched
                cut, muted = None, 0.0
                if theory.overlap_seconds(a_mix, b_mix) > 0:
                    # Secondary rule: keep A's instruments, fade A's vocal out >= 2 beats
                    # before B's first vocal in the overlap.
                    first_b = b_mix[0][0]
                    beat = ov.out[min(int(ov.mix_to_bar(first_b)), bars - 1)] / 4
                    cut = first_b - 2 * beat
                    if cut < ov.start + beat:
                        continue
                    muted = theory.total(theory.clip(a_mix, cut, ov.end))
                    a_mix = theory.clip(a_mix, ov.start, cut)
                if theory.overlap_seconds(a_mix, b_mix) > 0:
                    continue
                score = (LABEL_OUT.get(_phrase_at(a, i)['label'], 0) + LABEL_IN.get(_phrase_at(b, j)['label'], 0)
                         - 0.15 * muted
                         - 0.05 * theory.total(theory.clip(a_mask, ov.a_src[-1], a['duration']))
                         - 0.05 * theory.total(theory.clip(b_mask, 0, ov.b_src[0]))
                         - 0.01 * ov.b_src[0] + (0.5 if bars == 16 else 0))
                out.append({'score': round(score, 3), 'overlap': ov, 'cut': cut, 'muted': round(muted, 2),
                            'a_mix': a_mix, 'b_mix': b_mix})
    return sorted(out, key=lambda c: -c['score'])


def _echo_candidates(a, b):
    a_mask, b_mask = a['vocals']['mask'], b['vocals']['mask']
    bar = _bar_seconds(a)
    beat = bar / 4
    tail = 2 * bar
    out = []
    a_starts = [p['first_bar'] for p in a['phrases'] if a['downbeats'][p['first_bar']] >= 0.4 * a['duration']]
    b_starts = [p['first_bar'] for p in b['phrases'] if b['downbeats'][p['first_bar']] <= 0.4 * b['duration']] or [0]
    for i in a_starts:
        cut = a['downbeats'][i]
        if cut - bar < 0:
            continue
        echo_vocal = theory.total(theory.clip(a_mask, cut - beat, cut)) > 0
        a_mix = theory.clip(a_mask, 0, cut) + ([[cut, cut + tail]] if echo_vocal else [])
        for j in b_starts:
            b_in = b['downbeats'][j]
            for gap_bars in (1, 2):  # with a 2-bar gap the echo tail has ended: always clean
                drop = cut + gap_bars * bar
                b_mix = theory.shift(theory.clip(b_mask, b_in, b['duration']), drop - b_in)
                if theory.overlap_seconds(a_mix, b_mix) > 0:
                    continue
                score = (LABEL_OUT.get(_phrase_at(a, i)['label'], 0) + LABEL_IN.get(_phrase_at(b, j)['label'], 0)
                         - 0.05 * theory.total(theory.clip(a_mask, cut, a['duration']))
                         - 0.05 * theory.total(theory.clip(b_mask, 0, b_in))
                         - 0.01 * b_in - 0.2 * (gap_bars - 1) + (0.5 if echo_vocal else 0))
                out.append({'score': round(score, 3), 'i': i, 'j': j, 'cut': cut, 'drop': drop, 'b_in': b_in,
                            'tail': tail, 'beat': beat, 'bar': bar, 'echo_vocal': echo_vocal,
                            'a_mix': a_mix, 'b_mix': b_mix})
                break
    return sorted(out, key=lambda c: -c['score'])


def _curve(*points):
    return [[round(x, 4), round(y, 4)] for x, y in points]


def automation(strategy, bars, cut_bar=None):
    """Gain curves per stem over the overlap, in bars (0..bars). Fades are equal-power
    in the renderer (sine-shaped between points)."""
    h = bars / 2
    if cut_bar is None:
        a_vocals = _curve((0, 1), (h, 1), (bars, 0))
    else:  # secondary rule: a one-beat fade that ends before B's first vocal
        a_vocals = _curve((0, 1), (max(cut_bar - 0.25, 0), 1), (cut_bar, 0))
    if strategy == 'bass_swap':
        return {
            # Drums trade places (complementary sine fades) instead of stacking, which
            # pushed peaks to ~1.9 and left the limiter squashing ~5 dB.
            'a': {'drums': _curve((0, 1), (bars * 0.25, 1), (bars * 0.75, 0)), 'bass': _curve((0, 1), (h - 0.02, 1), (h, 0)),
                  'other': _curve((0, 1), (h, 1), (bars, 0)), 'vocals': a_vocals},
            'b': {'drums': _curve((0, 0), (bars * 0.25, 0), (bars * 0.75, 1)), 'bass': _curve((0, 0), (h - 0.02, 0), (h, 1)),
                  'other': _curve((0, 0), (bars * 0.25, 0), (bars * 0.75, 1)), 'vocals': _curve((0, 1), (bars, 1))},
            'a_highpass_hz': _curve((0, 20), (h, 20), (bars, 400)),
        }
    if strategy == 'stem_swap':  # harmonic swap: the two keys are never heard together
        return {
            'a': {'drums': _curve((0, 1), (bars * 0.25, 0.8), (bars * 0.75, 0)), 'bass': _curve((0, 1), (h - 0.02, 1), (h, 0)),
                  'other': _curve((0, 1), (h - 0.02, 1), (h, 0)), 'vocals': a_vocals},
            'b': {'drums': _curve((0, 0), (bars * 0.25, 0.6), (bars * 0.75, 1)), 'bass': _curve((0, 0), (h - 0.02, 0), (h, 1)),
                  'other': _curve((0, 0), (h - 0.02, 0), (h, 1)), 'vocals': _curve((0, 1), (bars, 1))},
            'a_highpass_hz': _curve((0, 20), (bars, 20)),
        }
    raise ValueError(f'No automation for {strategy}.')


def b_gain_db(a, b, limit=6.0):
    if a.get('lufs') is None or b.get('lufs') is None:
        return 0.0
    return round(max(-limit, min(limit, a['lufs'] - b['lufs'])), 2)


def _base(a, b):
    """Everything about a pair that does not depend on the chosen cue points."""
    # Tempo where the songs meet: A's ending and B's opening (songs can change tempo).
    tempo = theory.tempo_relation(a.get('bpm_end', a['bpm']), b.get('bpm_start', b['bpm']))
    key_a, key_b = a['key']['camelot'], b['key']['camelot']
    shift = theory.best_shift((a['key']['tonic'], a['key']['mode']), (b['key']['tonic'], b['key']['mode']))
    return {
        'version': PLAN_VERSION,
        'tracks': {side: {'file': t['file'], 'sha256': t['sha256'], 'duration': t['duration'], 'bpm': t['bpm'],
                          'bpm_at_transition': t.get('bpm_end' if side == 'a' else 'bpm_start', t['bpm']),
                          'key': t['key']['name'], 'camelot': t['key']['camelot'], 'lufs': t['lufs'],
                          'vocal_mask_source': t['vocals']['mask_source']}
                   for side, t in (('a', a), ('b', b))},
        'tempo': tempo,
        'key': {'camelot': [key_a, key_b], 'distance': theory.camelot_distance(key_a, key_b),
                'compatible': theory.compatible(key_a, key_b), 'pitch_shift_semitones': 0, 'suggested_shift': shift},
        'b_gain_db': b_gain_db(a, b),
    }


def _distinct(candidates, limit, key):
    """Top candidates whose cue points differ by more than 8 s from every one already kept."""
    kept = []
    for c in candidates:
        if all(abs(key(c)[0] - key(k)[0]) > 8 or abs(key(c)[1] - key(k)[1]) > 8 for k in kept):
            kept.append(c)
        if len(kept) == limit:
            break
    return kept


def plan_options(a, b, strategy='auto', limit=3):
    """Up to `limit` full, clash-free plans for A -> B, best first.

    With strategy 'auto' and beatmatchable tempos this returns distinct beatmatched
    options plus the best echo-out as a fallback, so a caller (the set agent) can choose."""
    if strategy not in STRATEGIES:
        raise ValueError(f'strategy must be one of {", ".join(STRATEGIES)}.')
    base = _base(a, b)
    tempo, keys_ok = base['tempo'], base['key']['compatible']
    reasons, options = [], []
    if strategy in ('auto', 'bass_swap', 'stem_swap'):
        if abs(tempo['delta']) > BEATMATCH_LIMIT:
            reasons.append(f'tempos differ by {tempo["delta"]:+.1%} (> ±{BEATMATCH_LIMIT:.0%})')
        else:
            candidates = _beatmatch_candidates(a, b, tempo)
            if candidates:
                chosen = strategy if strategy != 'auto' else ('bass_swap' if keys_ok else 'stem_swap')
                picks = _distinct(candidates, limit, lambda c: (c['overlap'].a_src[0], c['overlap'].b_src[0]))
                options += [_beatmatch_plan(base, chosen, candidates, reasons, candidates.index(c)) for c in picks]
            else:
                reasons.append('no phrase pair keeps the vocals apart')
        if strategy != 'auto' and not options:
            raise ValueError(f'{strategy} is not possible: {"; ".join(reasons)}.')
    if strategy in ('auto', 'echo_out') and len(options) < limit + (1 if options else 0):
        candidates = _echo_candidates(a, b)
        if not candidates and not options:
            raise ValueError('No echo-out point found (track A may be too short).')
        room = limit - len(options) if not options else 1
        picks = _distinct(candidates, room, lambda c: (c['cut'], c['b_in']))
        options += [_echo_plan(base, candidates, reasons, candidates.index(c)) for c in picks]
    return options


def plan(a, b, strategy='auto'):
    """The best transition plan from two analyses (with vocal masks, see analysis.with_lyrics)."""
    return plan_options(a, b, strategy, limit=1)[0]


def _beatmatch_plan(base, strategy, candidates, reasons, index=0):
    best = candidates[index]
    ov = best['overlap']
    cut_bar = None if best['cut'] is None else round(ov.mix_to_bar(best['cut']), 4)
    note = ('A and B keys clash, so bass and harmony swap at one downbeat instead of overlapping'
            if strategy == 'stem_swap' and not base['key']['compatible'] else None)
    return dict(base, strategy=strategy, score=best['score'], reasons=reasons + ([note] if note else []), cues={
        'mix_out_a': round(ov.a_src[0], 4), 'a_end': round(ov.a_src[-1], 4),
        'mix_in_b': round(ov.b_src[0], 4), 'b_resume': round(ov.b_src[-1], 4),
        'a_downbeat': ov.i, 'b_downbeat': ov.j,
        'mix_start': round(ov.start, 4), 'mix_end': round(ov.end, 4),
    }, overlap={'bars': ov.bars, 'b_bars': round(ov.bars / ov.factor, 3), 'a_beat': ov.ia, 'b_beat': ov.jb,
                'seconds': round(ov.end - ov.start, 3),
                'a_src': [round(x, 4) for x in ov.a_src], 'b_src': [round(x, 4) for x in ov.b_src],
                'mix': [round(x, 4) for x in ov.mix]},
        tempo_ramp=ov.tempo_ramp(), automation=automation(strategy, ov.bars, cut_bar),
        vocals=_vocal_summary(best['a_mix'], best['b_mix'], cut=best['cut'], muted=best['muted']),
        alternatives=[_describe(c) for k, c in enumerate(candidates[:6]) if k != index][:5])


def _echo_plan(base, candidates, reasons, index=0):
    best = candidates[index]
    end = best['cut'] + best['tail']
    return dict(base, strategy='echo_out', score=best['score'], reasons=reasons, cues={
        'mix_out_a': round(best['cut'], 4), 'mix_in_b': round(best['b_in'], 4),
        'a_downbeat': best['i'], 'b_downbeat': best['j'],
        'mix_start': round(best['cut'] - best['bar'], 4), 'mix_end': round(end, 4),
        'b_drop': round(best['drop'], 4), 'b_resume': round(best['b_in'] + end - best['drop'], 4),
    }, echo={'beat': round(best['beat'], 4), 'bar': round(best['bar'], 4), 'tail': round(best['tail'], 4),
             'feedback': 0.45, 'echo_vocals': best['echo_vocal']},
        vocals=_vocal_summary(best['a_mix'], best['b_mix']),
        alternatives=[_describe(c) for k, c in enumerate(candidates[:6]) if k != index][:5])


def _vocal_summary(a_mix, b_mix, cut=None, muted=0.0):
    seconds = theory.overlap_seconds(a_mix, b_mix)
    return {'planned_overlap_seconds': seconds, 'pass': seconds == 0.0,
            'a_vocal_fade_at': None if cut is None else round(cut, 3), 'a_vocal_seconds_muted': muted,
            'a_mask_mix': [[round(s, 3), round(e, 3)] for s, e in a_mix[-6:]],
            'b_mask_mix': [[round(s, 3), round(e, 3)] for s, e in b_mix[:6]]}


def _describe(c):
    if 'overlap' in c:
        ov = c['overlap']
        return {'score': c['score'], 'bars': ov.bars, 'mix_out_a': round(ov.a_src[0], 2), 'mix_in_b': round(ov.b_src[0], 2),
                'a_vocal_seconds_muted': c['muted']}
    return {'score': c['score'], 'mix_out_a': round(c['cut'], 2), 'mix_in_b': round(c['b_in'], 2),
            'gap_seconds': round(c['drop'] - c['cut'], 2)}


def validate_plan(plan):
    """Structural checks before rendering a plan (from this module or replayed from JSON)."""
    errors = []
    if plan.get('version') != PLAN_VERSION:
        errors.append('Unknown plan version.')
    if plan.get('strategy') not in STRATEGIES[1:]:
        errors.append('Unknown strategy.')
    cues = plan.get('cues') or {}
    for key in ('mix_out_a', 'mix_in_b', 'mix_start', 'mix_end'):
        if not theory.finite(cues.get(key)):
            errors.append(f'cues.{key} must be a number.')
    if not errors and cues['mix_end'] <= cues['mix_start']:
        errors.append('The transition must end after it starts.')
    if not (plan.get('vocals') or {}).get('pass'):
        errors.append('The plan does not keep the vocals apart.')
    if plan.get('strategy') in ('bass_swap', 'stem_swap'):
        ov = plan.get('overlap') or {}
        n = ov.get('bars')
        if not isinstance(n, int) or n < 1 or any(len(ov.get(k) or []) != n + 1 for k in ('a_src', 'b_src', 'mix')):
            errors.append('overlap needs bars + 1 source and mix positions.')
        elif any(y <= x for side in ('a_src', 'b_src', 'mix') for x, y in zip(ov[side], ov[side][1:])):
            errors.append('overlap positions must increase.')
    return errors
