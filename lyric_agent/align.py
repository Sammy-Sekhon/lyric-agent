"""Align known lyric lines to speech-recognition word timings (standard library only).

Recognised words are noisy for sung vocals, so lines are matched with a fuzzy,
order-preserving global alignment. Only lines with enough confidently matched
words become anchors; the remaining lines are interpolated between anchors and
reported as estimated. Nothing here invents lyric text.
"""
import difflib
from .matching import normalized

MATCH = 0.6          # minimum character similarity for a word match
GAP = -0.45
MISMATCH = -1.0


def fold(text):
    """Comparison key only. Brahmic scripts (Devanagari … Malayalam) share one ISCII-based
    layout, so lyrics in one script (e.g. Devanagari) still match speech recognised in
    another (e.g. Gurmukhi). Stored lyric text is never changed."""
    out = []
    for ch in normalized(text):
        cp = ord(ch)
        out.append(chr(0x0900 + (cp & 0x7F)) if 0x0980 <= cp <= 0x0D7F else ch)
    return ''.join(out)


def similarity(a, b):
    if a == b:
        return 1.0
    if abs(len(a) - len(b)) > max(len(a), len(b)) * 0.6:
        return 0.0
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def lyric_tokens(lines):
    tokens = []
    for index, text in enumerate(lines):
        for word in fold(text).split():
            tokens.append((index, word))
    return tokens


def heard_tokens(words):
    """Split recognised words into normalized tokens, spreading time across splits."""
    tokens = []
    for word in words:
        parts = fold(word['word']).split()
        if not parts:
            continue
        step = max(0.0, word['end'] - word['start']) / len(parts)
        for i, part in enumerate(parts):
            tokens.append((part, word['start'] + i * step, word['start'] + (i + 1) * step))
    return tokens


def global_alignment(a, b):
    """Needleman–Wunsch over word lists with fuzzy matches. Returns [(i, j, sim)]."""
    n, m = len(a), len(b)
    score = [[0.0] * (m + 1) for _ in range(n + 1)]
    move = [[0] * (m + 1) for _ in range(n + 1)]  # 0 diag, 1 up (skip a), 2 left (skip b)
    for i in range(1, n + 1):
        score[i][0], move[i][0] = i * GAP, 1
    for j in range(1, m + 1):
        score[0][j], move[0][j] = j * GAP, 2
    sims = {}
    for i in range(1, n + 1):
        ai = a[i - 1]
        row, prev = score[i], score[i - 1]
        for j in range(1, m + 1):
            s = similarity(ai, b[j - 1])
            diag = prev[j - 1] + (2 * s if s >= MATCH else MISMATCH)
            up, left = prev[j] + GAP, row[j - 1] + GAP
            if diag >= up and diag >= left:
                row[j], move[i][j] = diag, 0
                if s >= MATCH:
                    sims[i, j] = s
            elif up >= left:
                row[j], move[i][j] = up, 1
            else:
                row[j], move[i][j] = left, 2
    pairs, i, j = [], n, m
    while i > 0 and j > 0:
        step = move[i][j]
        if step == 0:
            if (i, j) in sims:
                pairs.append((i - 1, j - 1, sims[i, j]))
            i, j = i - 1, j - 1
        elif step == 1:
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


def align_lines(lines, words, duration, min_coverage=0.25):
    """Return {'starts', 'ends', 'anchored', 'coverage', 'matched_words'}.

    lines: list of lyric line strings (in order). words: [{'word','start','end'}].
    Raises ValueError when too few lines can be anchored to trust the result.
    """
    if not lines:
        raise ValueError('No lyric lines to align.')
    known = lyric_tokens(lines)
    heard = heard_tokens(words)
    if not known or not heard:
        raise ValueError('Nothing to align: the transcript or lyrics are empty.')
    pairs = global_alignment([w for _, w in known], [w for w, _, _ in heard])
    per_line = {}
    for ki, hj, _ in pairs:
        per_line.setdefault(known[ki][0], []).append((ki, hj))
    line_sizes = {}
    first_token = {}
    for k, (line, _) in enumerate(known):
        line_sizes[line] = line_sizes.get(line, 0) + 1
        first_token.setdefault(line, k)

    starts, ends = [None] * len(lines), [None] * len(lines)
    for line, matched in per_line.items():
        if len(matched) < max(1, round(0.3 * line_sizes[line])):
            continue
        ki, hj = matched[0]
        lead = ki - first_token[line]  # unmatched words sung before the first match
        start = max(0.0, heard[hj][1] - 0.32 * lead)
        starts[line] = start
        ends[line] = heard[matched[-1][1]][2]
    # Keep only anchors that move forward in time (drop out-of-order matches).
    last = -1.0
    for i, start in enumerate(starts):
        if start is None:
            continue
        if start <= last:
            starts[i] = ends[i] = None
        else:
            last = start
    anchored = [s is not None for s in starts]
    coverage = sum(anchored) / len(lines)
    if coverage < min_coverage:
        raise ValueError(f'Only {coverage:.0%} of lines could be matched to the audio; timing would be unreliable.')

    # Interpolate unanchored lines by word count between neighbouring anchors.
    weights = [max(1, line_sizes.get(i, 1)) for i in range(len(lines))]
    anchors = [i for i, ok in enumerate(anchored) if ok]
    rate = _seconds_per_word(anchors, starts, weights)
    for i in range(len(lines)):
        if starts[i] is not None:
            continue
        before = max((a for a in anchors if a < i), default=None)
        after = min((a for a in anchors if a > i), default=None)
        if before is not None and after is not None:
            span = sum(weights[before:after])
            starts[i] = starts[before] + (starts[after] - starts[before]) * sum(weights[before:i]) / span
        elif after is not None:
            starts[i] = max(0.0, starts[after] - rate * sum(weights[i:after]))
        else:
            starts[i] = starts[before] + rate * sum(weights[before:i])
    # Clamp into the recording and keep strictly increasing order.
    for i in range(len(lines)):
        floor = starts[i - 1] + 0.05 if i else 0.0
        starts[i] = min(max(starts[i], floor), max(0.0, duration - 0.05 * (len(lines) - i)))
    return {'starts': starts, 'ends': ends, 'anchored': anchored, 'coverage': coverage,
            'matched_words': len(pairs), 'known_words': len(known), 'heard_words': len(heard)}


def _seconds_per_word(anchors, starts, weights):
    if len(anchors) >= 2:
        first, last = anchors[0], anchors[-1]
        words = sum(weights[first:last])
        if words:
            return min(1.5, max(0.2, (starts[last] - starts[first]) / words))
    return 0.45


def stamp(seconds):
    seconds = max(0.0, seconds)
    minutes = int(seconds // 60)
    return f'[{minutes:02d}:{seconds - minutes * 60:05.2f}]'


def to_lrc(lines, starts, ends, duration, gap=4.0):
    """LRC with blank markers where the vocal clearly stops before the next line."""
    rows = []
    for i, (text, start) in enumerate(zip(lines, starts)):
        rows.append(stamp(start) + ' '.join(text.split()))
        nxt = starts[i + 1] if i + 1 < len(starts) else duration
        end = ends[i]
        if end is not None and nxt - end > gap and end + 0.6 < nxt:
            rows.append(stamp(end + 0.6))
    return '\n'.join(rows)
