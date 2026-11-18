"""Conservative lyric recording matching shared by audio providers."""
import math
import unicodedata


def normalized(value):
    # Preserve version words (live, remaster, remix) while ignoring punctuation/case.
    text = unicodedata.normalize('NFKC', value).casefold()
    # Indic vowel signs and other combining marks carry meaning. Keep them.
    text = ''.join(c if unicodedata.category(c)[0] in 'LNM' else ' ' for c in text)
    return ' '.join(text.split())


# Joiners between credited artists ("Karan Aujla & MXRCI", "X feat. Y", "A, B").
JOINERS = {'feat', 'ft', 'featuring', 'and', 'with', 'x', 'vs'}


def artist_names(credit):
    text = unicodedata.normalize('NFKC', credit).casefold()
    for sep in ('&', ',', '+', '/', ';', ' x ', ' feat. ', ' feat ', ' ft. ', ' ft ', ' featuring ', ' with ', ' and ', ' vs '):
        text = text.replace(sep, '|')
    return {n for n in (normalized(part) for part in text.split('|')) if n and n not in JOINERS}


def same_artist(typed, credit):
    """Same artist credit, or one credit lists every artist in the other.

    "Karan Aujla" matches "Karan Aujla & MXRCI": featured artists should not break sync.
    Title and duration checks still guard against a different recording."""
    if normalized(typed) == normalized(credit):
        return True
    a, b = artist_names(typed), artist_names(credit)
    return bool(a and b) and (a <= b or b <= a)


def match_record(track, record):
    reasons = []
    if normalized(track['title']) != normalized(record.get('trackName') or ''):
        reasons.append('Different title or recording version')
    if not same_artist(track['artist'], record.get('artistName') or ''):
        reasons.append('Different artist credit')
    try:
        duration = float(record.get('duration') or 0)
        delta = abs(float(track['duration']) - duration)
        if not math.isfinite(delta) or duration <= 0 or track['duration'] <= 0 or delta > 2:
            reasons.append('Duration differs by more than two seconds or is unavailable')
    except (TypeError, ValueError):
        reasons.append('Invalid recording duration')
    if record.get('instrumental'):
        reasons.append('Instrumental recording')
    return {'compatible': not reasons, 'reasons': reasons,
            'same_album': normalized(track.get('album') or '') == normalized(record.get('albumName') or '')}

