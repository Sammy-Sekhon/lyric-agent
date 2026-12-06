"""Stage 1: beats, downbeats, phrases, key, loudness and vocal activity for one track.

Optional dependencies (requirements-dj.txt): librosa, soundfile, pyloudnorm, torch, demucs,
and beat_this for neural beat/downbeat tracking (falls back to librosa if its checkpoint
cannot be loaded). Results are cached as JSON per audio fingerprint.
"""
import json
import time
from pathlib import Path
from . import stems as stem_io
from . import theory

VERSION = 'dj-analysis-v5'
FRAME = 2048
HOP = 512
# Krumhansl–Kessler key profiles (major, minor), starting at the tonic.
MAJOR = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
MINOR = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]

_beat_model = None


def beats_with_beat_this(path):
    """(beats, downbeats, 'beat_this') or None when the model/checkpoint is unavailable."""
    global _beat_model
    try:
        if _beat_model is None:
            from beat_this.inference import File2Beats
            _beat_model = File2Beats(checkpoint_path='final0', device=stem_io.device(), dbn=False)
        beats, downbeats = _beat_model(str(path))
    except Exception:  # missing package, checkpoint download failure, unsupported device
        return None
    if len(beats) < 8 or len(downbeats) < 2:
        return None
    return [float(b) for b in beats], [float(d) for d in downbeats], 'beat_this'


def beats_with_librosa(mono, rate, low):
    """librosa beat tracking; downbeats assume 4/4 and take the phase with the most bass onset."""
    import librosa
    import numpy as np
    _, frames = librosa.beat.beat_track(y=mono, sr=rate, hop_length=HOP)
    beats = librosa.frames_to_time(frames, sr=rate, hop_length=HOP)
    onset = librosa.onset.onset_strength(y=low, sr=rate, hop_length=HOP)
    strength = onset[np.clip(frames, 0, len(onset) - 1)] if len(frames) else np.array([])
    phase = max(range(4), key=lambda p: float(strength[p::4].mean()) if len(strength[p::4]) else -1)
    return [float(b) for b in beats], [float(b) for b in beats[phase::4]], 'librosa'


def detect_key(harmonic, rate):
    """(tonic, mode, confidence) by correlating mean chroma with the Krumhansl profiles."""
    import librosa
    import numpy as np
    chroma = librosa.feature.chroma_cqt(y=harmonic, sr=rate, hop_length=4096).mean(axis=1)
    scores = []
    for mode, profile in (('major', MAJOR), ('minor', MINOR)):
        for tonic in range(12):
            scores.append((float(np.corrcoef(chroma, np.roll(profile, tonic))[0, 1]), tonic, mode))
    scores.sort(reverse=True)
    best, runner = scores[0], scores[1]
    return best[1], best[2], round(best[0] - runner[0], 4)


def loudness(audio, rate):
    import pyloudnorm
    value = pyloudnorm.Meter(rate).integrated_loudness(audio.T)
    return round(float(value), 2) if theory.finite(float(value)) else None


def vocal_activity(vocals, rate, relative_db=-30.0, floor_db=-50.0):
    """Windows where the separated vocal stem is loud: RMS within `relative_db` of its
    95th-percentile level (and above an absolute floor), with short gaps bridged."""
    import librosa
    import numpy as np
    mono = vocals.mean(axis=0)
    rms = librosa.feature.rms(y=mono, frame_length=FRAME, hop_length=HOP)[0]
    db = 20 * np.log10(np.maximum(rms, 1e-9))
    threshold = max(float(np.percentile(db, 95)) + relative_db, floor_db)
    times = librosa.frames_to_time(np.arange(len(db)), sr=rate, hop_length=HOP, n_fft=FRAME)
    return theory.envelope_intervals([float(t) for t in times], [float(v) for v in db], threshold), round(threshold, 1)


def bar_profile(downbeats, duration, mix_rms, vocal_windows, rate):
    """Per bar: loudness (dB), vocal fraction, and novelty against the previous bar."""
    import numpy as np
    edges = list(downbeats) + [duration]
    bars = []
    for start, end in zip(edges, edges[1:]):
        if end <= start:
            continue
        a = int(start * rate / HOP)
        segment = mix_rms[a:max(int(end * rate / HOP), a + 1)]
        level = float(20 * np.log10(max(float(segment.mean()), 1e-9))) if len(segment) else -180.0
        sung = theory.total(theory.clip(vocal_windows, start, end)) / (end - start)
        bars.append({'start': round(start, 3), 'end': round(end, 3), 'db': round(level, 2), 'vocal': round(sung, 3)})
    for i, bar in enumerate(bars):
        prev = bars[i - 1] if i else None
        bar['novelty'] = 0.0 if prev is None else round(abs(bar['db'] - prev['db']) / 6 + abs(bar['vocal'] - prev['vocal']), 3)
    return bars


def phrases(bars, bars_per_phrase=8):
    """8-bar phrases aligned to the biggest changes, labelled from vocals and energy.

    Labels are honest descriptions, not verse/chorus guesses: intro/outro are the
    instrumental phrases before the first and after the last sung phrase."""
    if not bars:
        return [], 0
    offset = theory.best_phrase_offset([b['novelty'] for b in bars], bars_per_phrase)
    starts = list(range(offset, len(bars), bars_per_phrase))
    if offset:
        starts = [0] + starts  # a short pickup phrase before the first full one
    loudest = max(b['db'] for b in bars)
    out = []
    for i, first in enumerate(starts):
        last = (starts[i + 1] if i + 1 < len(starts) else len(bars)) - 1
        chunk = bars[first:last + 1]
        vocal = sum(b['vocal'] * (b['end'] - b['start']) for b in chunk) / sum(b['end'] - b['start'] for b in chunk)
        level = sum(b['db'] for b in chunk) / len(chunk)
        out.append({'start': chunk[0]['start'], 'end': chunk[-1]['end'], 'bars': len(chunk), 'first_bar': first,
                    'vocal': round(vocal, 3), 'db': round(level, 2),
                    'energy': 'high' if level > loudest - 4 else 'mid' if level > loudest - 10 else 'low'})
    sung = [i for i, p in enumerate(out) if p['vocal'] >= 0.15]
    for i, p in enumerate(out):
        if not sung:
            p['label'] = 'instrumental'
        elif i < sung[0]:
            p['label'] = 'intro'
        elif i > sung[-1]:
            p['label'] = 'outro'
        else:
            p['label'] = 'vocal' if p['vocal'] >= 0.15 else 'break'
    return out, offset


def analyze(path, lyrics=None, cache_dir=None, refresh=False, progress=lambda message: None, name=None):
    """Full analysis of one audio file. `lyrics` is an optional list of timed lines
    ({'start', 'end'}); its windows are united with the stem-based vocal activity."""
    import librosa
    import numpy as np
    path = Path(path)
    sha = stem_io.fingerprint(path)
    folder = stem_io.song_dir(sha, cache_dir)
    cached = folder / 'analysis.json'
    if cached.exists() and not refresh:
        result = json.loads(cached.read_text())
        if result.get('version') == VERSION:
            return with_lyrics(dict(result, file=name or result['file']), lyrics)
    started = time.monotonic()
    timings = {}
    progress('Loading audio')
    audio = stem_io.load_audio(path)
    rate = stem_io.SAMPLE_RATE
    duration = audio.shape[-1] / rate
    t = time.monotonic()
    paths = stem_io.separate(path, sha=sha, audio=audio, cache_dir=cache_dir, progress=progress)
    parts = stem_io.load_stems(paths)
    timings['stems'] = round(time.monotonic() - t, 1)
    mono = audio.mean(axis=0)

    t = time.monotonic()
    progress('Tracking beats')
    found = beats_with_beat_this(path) or beats_with_librosa(mono, rate, parts['bass'].mean(axis=0) + parts['drums'].mean(axis=0))
    beats, downbeats, tracker = found
    grid = theory.beat_grid(beats, downbeats, duration)
    raw = {'beats': [round(b, 3) for b in beats], 'downbeats': [round(d, 3) for d in downbeats]}
    runs = grid.get('runs') if grid.get('steady') else None
    if runs:
        beats, downbeats = grid.pop('beats'), grid.pop('downbeats')
        bpm = theory.run_bpm(runs, 0, duration)  # the run covering the most of the song
    else:
        bpm = theory.bpm_from_beats(beats)
    timings['beats'] = round(time.monotonic() - t, 1)

    t = time.monotonic()
    progress('Finding the key')
    harmonic = (parts['bass'] + parts['other'] + parts['vocals']).mean(axis=0)
    tonic, mode, confidence = detect_key(harmonic, rate)
    timings['key'] = round(time.monotonic() - t, 1)

    vocals, vocal_threshold = vocal_activity(parts['vocals'], rate)
    mix_rms = librosa.feature.rms(y=mono, frame_length=FRAME, hop_length=HOP)[0]
    bars = bar_profile(downbeats, duration, mix_rms, vocals, rate)
    phrase_list, offset = phrases(bars)
    result = {
        'version': VERSION, 'sha256': sha, 'file': name or path.name, 'duration': round(duration, 3),
        'sample_rate': rate, 'bpm': round(bpm, 2), 'beat_tracker': tracker,
        # Tempo where a transition meets the song: its opening and its last 40%.
        'bpm_start': round(theory.run_bpm(runs, 0, max(60.0, duration * 0.2), bpm), 2),
        'bpm_end': round(theory.run_bpm(runs, duration * 0.6, duration, bpm), 2),
        'beats': [round(b, 3) for b in beats], 'downbeats': [round(d, 3) for d in downbeats],
        'grid': grid, 'tracked': raw,
        'key': {'tonic': tonic, 'mode': mode, 'name': theory.key_name(tonic, mode),
                'camelot': theory.camelot(tonic, mode), 'confidence': confidence},
        'lufs': loudness(audio, rate),
        'vocals': {'stem': vocals, 'threshold_db': vocal_threshold, 'seconds': theory.total(vocals)},
        'phrase_offset_bars': offset, 'phrases': phrase_list, 'bars': bars,
        'stems': {name: str(p) for name, p in paths.items()}, 'stem_model': stem_io.MODEL,
        'timings': dict(timings, total=round(time.monotonic() - started, 1)),
    }
    cached.write_text(json.dumps(result))
    return with_lyrics(result, lyrics)


def with_lyrics(result, lyrics):
    """Add the vocal mask: stem activity united with lyric windows when lyrics are timed."""
    result = dict(result)
    lyric = theory.lyric_intervals(lyrics or [], duration=result['duration'])
    result['vocals'] = dict(result['vocals'], lyrics=lyric,
                            mask=theory.union(result['vocals']['stem'], lyric),
                            mask_source='stem+lyrics' if lyric else 'stem')
    return result
