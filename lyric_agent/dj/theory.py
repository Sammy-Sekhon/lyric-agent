"""Music theory and interval math for the DJ engine. Standard library only.

Everything here is deterministic and unit-tested: the Camelot wheel, half/double-time tempo
relations, phrase grids, and the vocal activity intervals the planner must never overlap.
"""
import math

PITCHES = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B']
ALIASES = {'Db': 1, 'D#': 3, 'Gb': 6, 'G#': 8, 'A#': 10, 'Cb': 11, 'B#': 0, 'E#': 5, 'Fb': 4}


def pitch_class(name):
    if name in PITCHES:
        return PITCHES.index(name)
    if name in ALIASES:
        return ALIASES[name]
    raise ValueError(f'Unknown pitch {name!r}.')


def camelot(tonic, mode):
    """Camelot code for a key, e.g. (0, 'major') -> '8B', (9, 'minor') -> '8A'.

    Going up a fifth (+7 semitones) is one step clockwise, so number = 7*pc + offset (mod 12)."""
    if mode not in ('major', 'minor'):
        raise ValueError('mode must be "major" or "minor".')
    number = (7 * (tonic % 12) + (8 if mode == 'major' else 5)) % 12 or 12
    return f'{number}{"B" if mode == "major" else "A"}'


def key_name(tonic, mode):
    return PITCHES[tonic % 12] + ('m' if mode == 'minor' else '')


def parse_camelot(code):
    number, letter = int(code[:-1]), code[-1].upper()
    if not 1 <= number <= 12 or letter not in 'AB':
        raise ValueError(f'Bad Camelot code {code!r}.')
    return number, letter


def camelot_distance(a, b):
    """Mixing distance: 0 same key, 1 a neighbour (±1 on the wheel or relative major/minor)."""
    (na, la), (nb, lb) = parse_camelot(a), parse_camelot(b)
    steps = min((na - nb) % 12, (nb - na) % 12)
    return steps + (la != lb)


def compatible(a, b):
    return camelot_distance(a, b) <= 1


def best_shift(key_a, key_b, max_shift=2):
    """Smallest pitch shift (semitones, applied to B) that makes B mix with A.

    key_* are (tonic, mode). Note +1 semitone moves 7 steps on the wheel, so a one-semitone
    shift only rescues keys that are already a semitone apart; we search -max..+max."""
    target = camelot(*key_a)
    options = []
    for shift in range(-max_shift, max_shift + 1):
        code = camelot(key_b[0] + shift, key_b[1])
        options.append((camelot_distance(target, code), abs(shift), shift, code))
    distance, _, shift, code = min(options)
    return {'shift': shift, 'camelot': code, 'distance': distance, 'compatible': distance <= 1}


def tempo_relation(bpm_a, bpm_b):
    """How B's tempo relates to A's, allowing half/double time (70 BPM ~ 140 BPM).

    Returns the factor B's beat is counted at (0.5, 1 or 2), the effective BPM and the
    stretch B needs to match A (ratio), with delta as a signed fraction."""
    if not (bpm_a > 0 and bpm_b > 0):
        raise ValueError('BPMs must be positive.')
    best = None
    for factor in (0.5, 1.0, 2.0):
        effective = bpm_b * factor
        delta = effective / bpm_a - 1
        if best is None or abs(delta) < abs(best['delta']) - 1e-9:
            best = {'factor': factor, 'effective_bpm': round(effective, 3), 'delta': delta}
    best['delta'] = round(best['delta'], 5)
    best['stretch'] = round(bpm_a / best['effective_bpm'], 5)
    return best


def choose_strategy(delta, vocals_overlap=True):
    """Beatmatch only within what stretching can hide. Vocals show stretching sooner."""
    limit = 0.06 if vocals_overlap else 0.10
    return 'beatmatch' if abs(delta) <= limit else 'echo_out'


# --- intervals -----------------------------------------------------------------------

def merge(intervals, gap=0.0):
    """Sorted, merged [start, end] pairs; intervals closer than `gap` seconds are joined."""
    out = []
    for start, end in sorted((float(s), float(e)) for s, e in intervals if e > s):
        if out and start - out[-1][1] <= gap:
            out[-1][1] = max(out[-1][1], end)
        else:
            out.append([start, end])
    return out


def union(*lists):
    return merge([iv for ivs in lists for iv in ivs])


def shift(intervals, offset):
    return [[s + offset, e + offset] for s, e in intervals]


def clip(intervals, start, end):
    return [[max(s, start), min(e, end)] for s, e in intervals if e > start and s < end]


def overlap_seconds(a, b):
    """Total time both interval lists are active. The planner requires this to be 0.0."""
    a, b = merge(a), merge(b)
    total, i, j = 0.0, 0, 0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if hi > lo:
            total += hi - lo
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return round(total, 6)


def total(intervals):
    return round(sum(e - s for s, e in merge(intervals)), 6)


def lyric_intervals(lines, pad=0.5, max_line=10.0, duration=None):
    """Vocal windows from timed lyric lines ({'start', 'end'} seconds; 'end' may be None).

    LRC only stores start times; an end is the next line's start, which can include an
    instrumental gap, so one line is assumed to last at most `max_line` seconds."""
    windows = []
    timed = sorted((l for l in lines if l.get('start') is not None), key=lambda l: l['start'])
    for i, line in enumerate(timed):
        start = float(line['start'])
        end = line.get('end')
        if end is None:
            end = timed[i + 1]['start'] if i + 1 < len(timed) else start + max_line
        end = min(float(end), start + max_line)
        windows.append([max(0.0, start - pad), end + pad])
    merged = merge(windows)
    return clip(merged, 0.0, duration) if duration else merged


def envelope_intervals(times, values, threshold, min_gap=0.75, min_length=0.3, pad=0.25):
    """Active windows where an energy envelope is at or above `threshold`.

    `times` are frame centres (seconds, evenly spaced). Short dropouts (< min_gap) are
    bridged; blips shorter than min_length are dropped; windows are padded."""
    if len(times) != len(values):
        raise ValueError('times and values must have the same length.')
    if not times:
        return []
    hop = (times[-1] - times[0]) / (len(times) - 1) if len(times) > 1 else 0.0
    raw, start = [], None
    for t, v in zip(times, values):
        if v >= threshold and start is None:
            start = t - hop / 2
        elif v < threshold and start is not None:
            raw.append([start, t - hop / 2])
            start = None
    if start is not None:
        raw.append([start, times[-1] + hop / 2])
    joined = [iv for iv in merge(raw, gap=min_gap) if iv[1] - iv[0] >= min_length]
    return merge([[max(0.0, s - pad), e + pad] for s, e in joined])


# --- beats and phrases -------------------------------------------------------------------

def bpm_from_beats(beats):
    """Median inter-beat interval tempo; robust to a few missed or extra beats."""
    gaps = sorted(b - a for a, b in zip(beats, beats[1:]) if b > a)
    if not gaps:
        raise ValueError('Need at least two beats.')
    mid = len(gaps) // 2
    median = gaps[mid] if len(gaps) % 2 else (gaps[mid - 1] + gaps[mid]) / 2
    return 60.0 / median


def phrase_starts(downbeats, bars=8, offset=0):
    """Downbeat times that begin a phrase of `bars` bars, starting at downbeat `offset`."""
    return [downbeats[i] for i in range(offset, len(downbeats), bars)]


def best_phrase_offset(bar_novelty, bars=8):
    """Phrase alignment: the offset (0..bars-1) whose boundaries land on the biggest changes.

    bar_novelty[i] measures how much bar i differs from bar i-1 (energy, vocals starting...)."""
    if not bar_novelty:
        return 0
    scores = []
    for offset in range(min(bars, len(bar_novelty))):
        picks = bar_novelty[offset::bars]
        scores.append((sum(picks) / len(picks), -offset))
    return -max(scores)[1]


def finite(x):
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)
