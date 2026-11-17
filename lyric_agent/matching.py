"""Conservative lyric recording matching shared by audio providers."""
import math
import unicodedata


def normalized(value):
    # Preserve version words (live, remaster, remix) while ignoring punctuation/case.
    text = unicodedata.normalize('NFKC', value).casefold()
    # Indic vowel signs and other combining marks carry meaning. Keep them.
    text = ''.join(c if unicodedata.category(c)[0] in 'LNM' else ' ' for c in text)
    return ' '.join(text.split())


def match_record(track, record):
    reasons = []
    if normalized(track['title']) != normalized(record.get('trackName') or ''):
        reasons.append('Different title or recording version')
    if normalized(track['artist']) != normalized(record.get('artistName') or ''):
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

