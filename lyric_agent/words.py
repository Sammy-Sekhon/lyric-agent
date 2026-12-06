"""Word-level timing for timed lyric lines (standard library only).

Speech recognition gives each heard word a start and end. Given lyric lines that already
have start times (from LRCLIB, from aligning, or from a transcript), each line's words are
matched to the words heard inside that line's window with the same fuzzy, order-keeping
alignment the line aligner uses. Matched words take the heard times; the others are spread
between their matched neighbours by length. A line where too few words were heard gets no
word timing, and the stage falls back to its per-line progress bar.

Words are the original line split on whitespace, exactly as the browser splits it, so the
i-th timing belongs to the i-th word on screen. Times are the track's own seconds, like the
line starts, so the per-song sync nudge applies to both.
"""
from .align import MATCH, fold, global_alignment

LEAD = 1.0       # heard words may start this long before the line's timestamp
TAIL = 0.5       # ... or run this far past the next line's timestamp
MIN_MATCHED = 0.4


def heard_in(words, start, end):
    """(token, start, end) for heard words whose middle falls inside [start, end]."""
    out = []
    for w in words:
        mid = (w['start'] + w['end']) / 2
        if start <= mid <= end:
            for part in fold(w['word']).split() or ['']:
                out.append((part, w['start'], w['end']))
    return [t for t in out if t[0]]


def line_words(text, start, end, heard_words):
    """[[start, end], ...] for each whitespace word of `text`, or None when too few of them
    were heard. `start`/`end` are the line's own bounds (end = next line's start)."""
    raw = text.split()
    keys = [fold(w).replace(' ', '') for w in raw]
    usable = [i for i, k in enumerate(keys) if k]
    if not usable:
        return None
    heard = heard_in(heard_words, start - LEAD, end + TAIL)
    if not heard:
        return None
    pairs = global_alignment([keys[i] for i in usable], [h[0] for h in heard])
    times = [None] * len(raw)
    for ki, hj, sim in pairs:
        if sim >= MATCH:
            times[usable[ki]] = [heard[hj][1], heard[hj][2]]
    matched = sum(t is not None for t in times)
    if matched < max(2 if len(usable) > 2 else 1, MIN_MATCHED * len(usable)):
        return None
    # Heard words never run backwards within a line.
    last = -1.0
    for i, t in enumerate(times):
        if t is None:
            continue
        if t[0] < last:
            times[i] = None
        else:
            last = t[0]
    return _fill(raw, times, start, end)


def _fill(raw, times, start, end):
    """Spread unmatched words between matched neighbours in proportion to their length."""
    n = len(raw)
    size = [max(1, len(w)) for w in raw]
    known = [i for i, t in enumerate(times) if t is not None]
    first, last = known[0], known[-1]
    out = [list(t) if t else None for t in times]
    # Before the first heard word: back towards the line start at ~0.25 s per word.
    for i in range(first - 1, -1, -1):
        step = min(0.25 * size[i] / 4, max(0.05, (out[i + 1][0] - max(start - LEAD, 0)) / (i + 1)))
        out[i] = [max(0.0, out[i + 1][0] - step), out[i + 1][0]]
    # After the last heard word: forward towards the line end.
    for i in range(last + 1, n):
        room = max(0.05, (end - out[i - 1][1]) / (n - i)) if end > out[i - 1][1] else 0.05
        step = min(0.25 * size[i] / 4, room)
        out[i] = [out[i - 1][1], out[i - 1][1] + step]
    # Between two heard words: share the gap.
    for a, b in zip(known, known[1:]):
        if b - a < 2:
            continue
        gap_start, gap_end = out[a][1], max(out[a][1], out[b][0])
        total = sum(size[a + 1:b])
        t = gap_start
        for i in range(a + 1, b):
            d = (gap_end - gap_start) * size[i] / total
            out[i] = [t, t + d]
            t += d
    for i in range(n):  # tidy: non-decreasing, ends after starts, rounded
        if i and out[i][0] < out[i - 1][0]:
            out[i][0] = out[i - 1][0]
        out[i][1] = max(out[i][1], out[i][0] + 0.02)
        out[i] = [round(out[i][0], 2), round(out[i][1], 2)]
    return out


def word_timing(lines, heard_words, about=None):
    """Word timings for every timed line: {'lines': {line_id: [[s, e], ...]}, 'coverage'}.

    lines: [{'id', 'original', 'start', 'end'}] with start/end in the track's seconds.
    about: provenance merged into the result (model, language, vocals, ...).
    """
    timed = [l for l in lines if l.get('start') is not None and (l.get('original') or '').strip()]
    if not timed:
        raise ValueError('Word timing needs timed lyric lines.')
    out = {}
    for line in timed:
        end = line['end'] if line.get('end') is not None else line['start'] + 8
        times = line_words(line['original'], line['start'], end, heard_words)
        if times:
            out[line['id']] = times
    coverage = len(out) / len(timed)
    return dict(about or {}, lines=out, coverage=round(coverage, 3), timed_lines=len(timed))


# Whisper's language detection often calls Punjabi songs Hindi or Urdu and then writes another
# script; a script that belongs to one language settles it. Latin, Arabic, Cyrillic and
# Devanagari lyrics are left to detection.
SCRIPTS = [(0x0A00, 0x0A7F, 'pa'), (0x0980, 0x09FF, 'bn'), (0x0A80, 0x0AFF, 'gu'), (0x0B80, 0x0BFF, 'ta'),
           (0x0C00, 0x0C7F, 'te'), (0x0C80, 0x0CFF, 'kn'), (0x0D00, 0x0D7F, 'ml'), (0x0E00, 0x0E7F, 'th'),
           (0x0370, 0x03FF, 'el'), (0x0590, 0x05FF, 'he'), (0xAC00, 0xD7AF, 'ko'), (0x3040, 0x30FF, 'ja')]


def guess_language(lines):
    counts = {}
    for line in lines:
        for ch in line.get('original') or '':
            cp = ord(ch)
            for lo, hi, code in SCRIPTS:
                if lo <= cp <= hi:
                    counts[code] = counts.get(code, 0) + 1
    letters = sum(ch.isalpha() for line in lines for ch in line.get('original') or '')
    best = max(counts, key=counts.get, default=None)
    return best if best and counts[best] >= 0.3 * max(1, letters) else None


def timing_task(store, listener, artifact):
    """Job: listen to a saved translation's recording and store word timing with it."""
    lines = [l for l in artifact['lines'] if l.get('start') is not None]
    language = (artifact.get('transcription') or {}).get('language') or guess_language(lines)

    def task(emit, gate):
        last = [0.0]

        def progress(done, total):
            if done - last[0] >= 20 or done >= total - 1:
                last[0] = done
                emit({'kind': 'progress', 'message': f'Listening… {int(done//60)}:{int(done%60):02d} of '
                                                     f'{int(total//60)}:{int(total%60):02d}'})
        transcript = listener.transcribe(artifact['music'], language, progress,
                                         lambda text: emit({'kind': 'progress', 'message': text}))
        words = word_timing(lines, transcript['words'],
                            {'source': 'transcript', 'model': transcript.get('model'), 'language': transcript['language'],
                             'vocals': bool(transcript.get('vocals'))})
        if not words['lines']:
            raise ValueError('Too few sung words were recognised to time this song word by word.')
        saved = store.set_words(artifact['id'], words)
        emit({'kind': 'complete', 'message': f"Word timing for {len(words['lines'])} of {words['timed_lines']} lines",
              'tokens': 0, 'seconds': transcript.get('seconds', 0)})
        return saved
    return task
