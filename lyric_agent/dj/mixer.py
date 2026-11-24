"""Stage 4: render a transition plan with deterministic DSP (no generative audio).

Outside the transition window both tracks are their original decoded audio; inside it the
mixer works on Demucs stems: Rubber Band time-stretching (via pedalboard) along the plan's
bar-by-bar tempo ramp, equal-power gain automation per stem, a sweeping high-pass on A,
a tempo-synced echo for echo_out, and a limiter on the window only. 30 ms crossfades join
the window to the original audio. Afterwards the rendered vocal buses are measured again,
so the vocal-clash check covers what was actually rendered, not just the plan.
"""
import math
from . import stems as stem_io
from . import theory

SR = stem_io.SAMPLE_RATE
XFADE = 0.03
CHUNK = 1024


def _np():
    import numpy
    return numpy


def curve(points, x):
    """Evaluate gain points [[x, y], ...] at positions x (array), sine-eased between points."""
    np = _np()
    x = np.asarray(x, dtype='float64')
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    out = np.full(x.shape, float(ys[0]))
    for (x0, y0), (x1, y1) in zip(zip(xs, ys), zip(xs[1:], ys[1:])):
        if x1 <= x0:
            out[x >= x1] = y1
            continue
        inside = (x >= x0) & (x < x1)
        u = (x[inside] - x0) / (x1 - x0)
        out[inside] = y0 + (y1 - y0) * (1 - np.cos(np.pi * u)) / 2
        out[x >= x1] = y1
    return out


def _seconds_to_samples(t):
    return int(round(t * SR))


def _slice(audio, start, end):
    """audio[:, start:end] in seconds, zero-padded where the range leaves the track."""
    np = _np()
    a, b = _seconds_to_samples(start), _seconds_to_samples(end)
    out = np.zeros((audio.shape[0], max(b - a, 0)), dtype='float32')
    lo, hi = max(a, 0), min(b, audio.shape[-1])
    if hi > lo:
        out[:, lo - a:hi - a] = audio[:, lo:hi]
    return out


def _take(audio, start, n):
    """Exactly n samples of audio from `start` seconds (zero-padded outside the track)."""
    np = _np()
    a = _seconds_to_samples(start)
    out = np.zeros((audio.shape[0], n), dtype='float32')
    lo, hi = max(a, 0), min(a + n, audio.shape[-1])
    if hi > lo:
        out[:, lo - a:hi - a] = audio[:, lo:hi]
    return out


def _fit(audio, n):
    """Resample a (2, m) buffer to exactly n samples (tiny corrections after stretching)."""
    np = _np()
    if audio.shape[-1] == n:
        return audio
    src = np.linspace(0, audio.shape[-1] - 1, n)
    return np.stack([np.interp(src, np.arange(audio.shape[-1]), ch) for ch in audio]).astype('float32')


def stretch(stem, src, mix, margin=0.2):
    """Map stem audio between source positions `src` onto mix positions `mix` (seconds).

    Each bar is stretched on its own at a constant speed (with `margin` seconds of context
    either side) and the bars are overlap-added with XFADE crossfades. Rubber Band's
    variable-speed mode drifted up to ~60 ms; per-bar stretching resets timing every bar.
    Returns (audio of exactly the mix length, worst per-bar length error in ms)."""
    np = _np()
    import pedalboard
    n_out = _seconds_to_samples(mix[-1]) - _seconds_to_samples(mix[0])
    x = _seconds_to_samples(XFADE)
    out = np.zeros((stem.shape[0], n_out + 3 * x), dtype='float32')
    ramp = np.linspace(0, 1, x, dtype='float32')
    worst = 0.0
    for k in range(len(src) - 1):
        speed = (src[k + 1] - src[k]) / (mix[k + 1] - mix[k])
        # Output for this bar spans [mix_k - XFADE/2, mix_k+1 + XFADE/2].
        lo, hi = mix[k] - XFADE / 2, mix[k + 1] + XFADE / 2
        a = _seconds_to_samples(lo - mix[0]) + x
        n = _seconds_to_samples(hi - mix[0]) + x - a
        if abs(speed - 1) < 1e-4:
            piece = _slice(stem, src[k] - XFADE / 2, src[k] - XFADE / 2 + n / SR)
        else:
            seg = _slice(stem, src[k] - margin, src[k + 1] + margin)
            done = pedalboard.time_stretch(np.ascontiguousarray(seg), SR, stretch_factor=float(speed),
                                           high_quality=True, transient_mode='crisp')
            expected = seg.shape[-1] / speed
            worst = max(worst, abs(done.shape[-1] - expected) / SR * 1000)
            start = _seconds_to_samples(margin / speed - XFADE / 2)
            piece = done[:, start:start + n]
        piece = piece[:, :n]
        if piece.shape[-1] < n:  # seconds-to-samples rounding can leave a sample short
            piece = np.pad(piece, ((0, 0), (0, n - piece.shape[-1])))
        piece = piece.copy()
        if k > 0:
            piece[:, :x] *= ramp
        if k < len(src) - 2:
            piece[:, -x:] *= ramp[::-1]
        out[:, a:a + n] += piece
    return out[:, x:x + n_out], round(worst, 2)


def highpass(audio, cutoffs):
    """Sweeping high-pass: a stateful filter whose cutoff follows `cutoffs` per sample."""
    np = _np()
    import pedalboard
    if float(np.max(cutoffs)) <= 21:
        return audio
    hp = pedalboard.HighpassFilter(cutoff_frequency_hz=float(cutoffs[0]))
    out = np.empty_like(audio)
    for a in range(0, audio.shape[-1], CHUNK):
        b = min(a + CHUNK, audio.shape[-1])
        hp.cutoff_frequency_hz = float(cutoffs[(a + b) // 2])
        out[:, a:b] = hp(np.ascontiguousarray(audio[:, a:b]), SR, reset=False)
    return out


def limit(audio, ceiling_db=-1.0, window_ms=30.0):
    """Transparent look-ahead peak limiter: unity gain wherever the signal stays under the
    ceiling, and a gain that never lets a peak through.

    pedalboard's (JUCE) Limiter was not transparent: a -20 dBFS sine came out +4.7 dB louder,
    so rendered windows jumped in level against the untouched audio. Here the gain needed at
    each sample is min-filtered over two windows and then averaged over one, so the smoothed
    gain is never above what any sample needs (a guaranteed ceiling) and changes over ~30 ms."""
    np = _np()
    from scipy.ndimage import minimum_filter1d, uniform_filter1d
    ceiling = 10 ** (ceiling_db / 20)
    peak = np.max(np.abs(audio), axis=0)
    if float(peak.max(initial=0.0)) <= ceiling:
        return audio
    need = np.minimum(1.0, ceiling / np.maximum(peak, 1e-9))
    w = max(3, int(SR * window_ms / 1000) | 1)
    gain = uniform_filter1d(minimum_filter1d(need, 2 * w + 1, mode='nearest'), w, mode='nearest')
    gain = np.minimum(gain, need)  # guard against float rounding at the window edges
    return (audio * gain).astype('float32')


def vocal_windows(bus, start, threshold_db):
    """Sung intervals of a rendered vocal bus, in mix seconds (same detector as analysis)."""
    np = _np()
    import librosa
    from .analysis import FRAME, HOP
    mono = bus.mean(axis=0)
    if not mono.size:
        return []
    rms = librosa.feature.rms(y=mono, frame_length=FRAME, hop_length=HOP)[0]
    db = 20 * np.log10(np.maximum(rms, 1e-9))
    times = librosa.frames_to_time(np.arange(len(db)), sr=SR, hop_length=HOP, n_fft=FRAME) + start
    return theory.envelope_intervals([float(t) for t in times], [float(v) for v in db], threshold_db)


def _gain(plan, b_audio):
    np = _np()
    gain = 10 ** (plan['b_gain_db'] / 20)
    peak = float(np.max(np.abs(b_audio))) or 1.0
    # Boost only as far as B's own peaks allow; never cut below unity for headroom (B plays
    # at unity outside the window anyway, and the window has a limiter).
    return max(1.0, min(gain, 0.98 / peak)) if gain > 1 else gain


def transition(plan, a, b, a_audio, b_audio, b_gain=None):
    """Render one plan's transition window. Returns (region audio, B gain, B resume time,
    report). The region starts at the plan's mix_start in A's own time. `b_gain` (linear,
    relative to A) overrides the plan's loudness match, e.g. when a set levels every track."""
    from .planner import validate_plan
    errors = validate_plan(plan)
    if errors:
        raise ValueError('Invalid plan: ' + ' '.join(errors))
    a_stems = stem_io.load_stems(a['stems'])
    g_b = _gain(plan, b_audio) if b_gain is None else b_gain
    if plan['strategy'] == 'echo_out':
        region, a_voc, b_voc, extra = _echo_region(plan, a_audio, a_stems, b_audio, b['stems'], g_b)
    else:
        b_stems = stem_io.load_stems(b['stems'])
        region, a_voc, b_voc, extra = _beatmatch_region(plan, a_stems, b_stems, g_b)
    t0, t1 = plan['cues']['mix_start'], plan['cues']['mix_end']
    # Rendered vocal check: measure both vocal buses over the window.
    a_win = vocal_windows(a_voc, t0, a['vocals']['threshold_db'])
    b_win = vocal_windows(b_voc, t0, b['vocals']['threshold_db'] + 20 * math.log10(max(g_b, 1e-6)))
    rendered = theory.overlap_seconds(a_win, b_win)
    report = {'transition': [t0, t1], 'b_gain_db_applied': round(20 * math.log10(max(g_b, 1e-6)), 2),
              'stretch_drift_ms': extra.get('drift', {}), 'peak_before_limiter': extra.get('peak'),
              'rendered_vocal_overlap_seconds': rendered, 'rendered_pass': rendered == 0.0,
              'a_vocal_windows': [[round(s, 2), round(e, 2)] for s, e in a_win[-4:]],
              'b_vocal_windows': [[round(s, 2), round(e, 2)] for s, e in b_win[:4]]}
    return region, g_b, extra['b_resume'], report


def render(plan, a, b, pre=8.0, post=8.0, full=False, a_audio=None, b_audio=None):
    """Render `plan` (planner.plan) for analyses a and b. Returns (stereo float32 audio,
    report). `full` renders the whole mix; otherwise pre/post seconds around the window."""
    a_audio = stem_io.load_audio(a['_path']) if a_audio is None else a_audio
    b_audio = stem_io.load_audio(b['_path']) if b_audio is None else b_audio
    region, g_b, b_from, report = transition(plan, a, b, a_audio, b_audio)
    t0, t1 = plan['cues']['mix_start'], plan['cues']['mix_end']
    w0 = 0.0 if full else max(0.0, t0 - pre)
    w1 = t1 + ((b['duration'] - b_from) if full else post)
    out = _assemble(region, t0, t1, w0, w1, a_audio, b_audio, b_from, g_b)
    return out, dict(report, window=[round(w0, 3), round(w1, 3)])


def set_timeline(plans, durations):
    """Where each track and transition sits in a whole set (seconds).

    G[k] is the set time of track k's own 0:00, so track k at its own time t is heard at
    G[k] + t while it plays untouched. Transition k (track k -> k+1) starts at track k's
    mix_start and ends at its mix_end; track k+1 then continues from b_resume."""
    offsets, spans = [0.0], []
    for k, plan in enumerate(plans):
        cues = plan['cues']
        # Track k plays untouched from where its incoming transition hands over to it.
        spans.append({'track': k, 'from': plans[k - 1]['cues']['b_resume'] if k else 0.0, 'to': cues['mix_start']})
        offsets.append(offsets[k] + cues['mix_end'] - cues['b_resume'])
    last = len(plans)
    spans.append({'track': last, 'from': plans[-1]['cues']['b_resume'] if plans else 0.0, 'to': durations[last]})
    transitions = [{'index': k, 'start': offsets[k] + p['cues']['mix_start'], 'end': offsets[k] + p['cues']['mix_end']}
                   for k, p in enumerate(plans)]
    return {'offsets': offsets, 'spans': spans, 'transitions': transitions,
            'length': offsets[last] + durations[last]}


def set_gains(analyses, limit_db=6.0):
    """Every track to one loudness target (the set's median LUFS), at most ±limit_db each.

    Chaining each transition's relative gain drifted: one loud master turned every later
    track down (a set sank from -8.5 to -12 LUFS). Absolute targets cannot drift."""
    levels = sorted(a['lufs'] for a in analyses if a.get('lufs') is not None)
    if not levels:
        return [1.0] * len(analyses), None
    target = levels[len(levels) // 2]
    gains = []
    for a in analyses:
        db = 0.0 if a.get('lufs') is None else max(-limit_db, min(limit_db, target - a['lufs']))
        gains.append(10 ** (db / 20))
    return gains, target


def render_set(plans, analyses, audios=None):
    """Render a whole set: untouched tracks joined by rendered transitions, every track
    levelled to one loudness, then a master limiter (decoded MP3s already peak above
    full scale). Returns (audio, timeline, reports)."""
    np = _np()
    if len(analyses) != len(plans) + 1:
        raise ValueError('A set needs one more track than transitions.')
    audios = audios or [stem_io.load_audio(a['_path']) for a in analyses]
    timeline = set_timeline(plans, [a['duration'] for a in analyses])
    gains, target = set_gains(analyses)
    timeline['target_lufs'] = target
    timeline['gains_db'] = [round(20 * math.log10(g), 2) for g in gains]
    regions, reports = [], []
    for k, plan in enumerate(plans):
        region, _, _, report = transition(plan, analyses[k], analyses[k + 1], audios[k], audios[k + 1],
                                          b_gain=gains[k + 1] / gains[k])
        regions.append(region)
        reports.append(report)
    out = np.zeros((2, _seconds_to_samples(timeline['length']) + 1), dtype='float32')
    x = _seconds_to_samples(XFADE)
    ramp = ((1 - np.cos(np.linspace(0, np.pi, x))) / 2).astype('float32')

    def place(piece, at, fade_in, fade_out, gain):
        piece = piece * gain
        if fade_in:
            piece[:, :x] *= ramp
        if fade_out:
            piece[:, -x:] *= ramp[::-1]
        i = _seconds_to_samples(at)
        j = min(i + piece.shape[-1], out.shape[-1])
        out[:, i:j] += piece[:, :j - i]

    for span in timeline['spans']:
        k, g = span['track'], timeline['offsets'][span['track']]
        first, last = k == 0, k == len(plans)
        start = span['from'] - (0 if first else XFADE)
        end = span['to'] + (0 if last else XFADE)
        if end - start <= 2 * XFADE:
            raise ValueError(f'Track {k + 1} has no time of its own between its two transitions.')
        place(_slice(audios[k], start, end), g + start, not first, not last, gains[k])
    for k, region in enumerate(regions):
        place(region, timeline['offsets'][k] + plans[k]['cues']['mix_start'], True, True, gains[k])
    timeline['peak_before_master'] = round(float(np.max(np.abs(out))), 3)
    out = limit(out, ceiling_db=-0.3)
    for k, report in enumerate(reports):
        report['set_time'] = [round(timeline['transitions'][k]['start'], 3), round(timeline['transitions'][k]['end'], 3)]
    return out, timeline, reports


def _beatmatch_region(plan, a_stems, b_stems, g_b):
    np = _np()
    ov, auto = plan['overlap'], plan['automation']
    mix = ov['mix']
    n = _seconds_to_samples(mix[-1]) - _seconds_to_samples(mix[0])
    bar_x = np.interp(mix[0] + np.arange(n) / SR, mix, np.arange(len(mix)))
    region = np.zeros((2, n), dtype='float32')
    voc = {}
    drift = {}
    for side, parts, src in (('a', a_stems, ov['a_src']), ('b', b_stems, ov['b_src'])):
        for name in stem_io.STEMS:
            audio, d = stretch(parts[name], src, mix)
            drift[f'{side}_{name}'] = d
            if side == 'a' and name in ('drums', 'other'):
                audio = highpass(audio, curve(auto['a_highpass_hz'], bar_x))
            audio = audio * curve(auto[side][name], bar_x).astype('float32')
            if side == 'b':
                audio = audio * g_b
            if name == 'vocals':
                voc[side] = audio
            region += audio
    peak = round(float(np.max(np.abs(region))), 3)
    return limit(region), voc['a'], voc['b'], {'b_resume': ov['b_src'][-1], 'drift': drift, 'peak': peak}


def _echo_region(plan, a_audio, a_stems, b_audio, b_stem_paths, g_b):
    np = _np()
    import pedalboard
    cues, echo = plan['cues'], plan['echo']
    s, cut, e = cues['mix_start'], cues['mix_out_a'], cues['mix_end']
    drop, b_in = cues['b_drop'], cues['mix_in_b']
    n = _seconds_to_samples(e) - _seconds_to_samples(s)
    t = s + np.arange(n) / SR
    parts = {name: _take(a_stems[name], s, n) for name in stem_io.STEMS}
    fade_rhythm = curve([[s, 1], [cut, 0]], t).astype('float32')        # drums + bass out over the last bar
    dry = curve([[s, 1], [cut - 0.005, 1], [cut, 0]], t).astype('float32')
    send = curve([[cut - echo['beat'] - 0.005, 0], [cut - echo['beat'], 1], [cut - 0.005, 1], [cut, 0]], t).astype('float32')
    tail = curve([[s, 1], [cut, 1], [e, 0]], t).astype('float32')
    chain = pedalboard.Pedalboard([pedalboard.Delay(delay_seconds=echo['beat'], feedback=echo['feedback'], mix=1.0),
                                   pedalboard.Reverb(room_size=0.5, wet_level=0.35, dry_level=0.65)])
    wet_in = (parts['vocals'] + parts['other']) * send
    wet = chain(np.ascontiguousarray(wet_in), SR) * tail
    wet_vocals = chain(np.ascontiguousarray(parts['vocals'] * send), SR, reset=True) * tail
    a_region = (parts['drums'] + parts['bass']) * fade_rhythm + (parts['vocals'] + parts['other']) * dry + wet
    a_voc = parts['vocals'] * dry + wet_vocals
    # B enters on its own downbeat at `drop`, untouched; it overlaps the echo tail.
    b_part = _take(b_audio, b_in - (drop - s), n) * g_b
    b_part *= curve([[s, 0], [drop, 0], [drop + 0.005, 1]], t).astype('float32')
    b_vocals = stem_io.load_stems({'vocals': b_stem_paths['vocals']})['vocals']
    b_voc = _take(b_vocals, b_in - (drop - s), n) * g_b * curve([[drop, 0], [drop + 0.005, 1]], t).astype('float32')
    region = a_region + b_part
    peak = round(float(np.max(np.abs(region))), 3)
    return limit(region), a_voc, b_voc, {'b_resume': b_in + (e - drop), 'peak': peak}


def _assemble(region, t0, t1, w0, w1, a_audio, b_audio, b_from, g_b):
    """A original before t0, the processed region t0..t1, B original after, 30 ms seams."""
    np = _np()
    out = np.zeros((2, _seconds_to_samples(w1) - _seconds_to_samples(w0)), dtype='float32')
    i0, i1 = _seconds_to_samples(t0) - _seconds_to_samples(w0), _seconds_to_samples(t1) - _seconds_to_samples(w0)
    x = _seconds_to_samples(XFADE)
    ramp = ((1 - np.cos(np.linspace(0, np.pi, x))) / 2).astype('float32')
    # A before the window, running x samples into it for the crossfade.
    a_part = _slice(a_audio, w0, t0 + XFADE)
    out[:, :a_part.shape[-1]] = a_part
    out[:, i0:i0 + x] *= 1 - ramp
    reg = region.copy()
    reg[:, :x] *= ramp
    reg[:, -x:] *= 1 - ramp
    out[:, i0:i0 + reg.shape[-1]] += reg[:, :out.shape[-1] - i0]
    # B after the window, starting x samples early for the crossfade.
    b_part = _slice(b_audio, b_from - XFADE, b_from + (w1 - t1)) * g_b
    b_part[:, :x] *= ramp
    start = i1 - x
    end = min(start + b_part.shape[-1], out.shape[-1])
    out[:, start:end] += b_part[:, :end - start]
    return out
