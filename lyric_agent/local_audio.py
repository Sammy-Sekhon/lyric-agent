"""Local-file metadata binding; audio bytes never reach this server."""
import math
import re
from .matching import match_record
from .core import parse_lyrics


def validate_track(value):
    if not isinstance(value, dict):
        raise ValueError('Select a local audio file first.')
    fingerprint = value.get('id')
    if not isinstance(fingerprint, str) or not re.fullmatch(r'[a-f0-9]{64}', fingerprint):
        raise ValueError('A SHA-256 audio fingerprint is required.')
    duration = value.get('duration')
    if type(duration) not in (int, float) or not math.isfinite(duration) or not 0 < duration <= 7200:
        raise ValueError('Select playable audio up to two hours long.')
    result = {'id': fingerprint, 'provider': 'local_audio', 'duration': duration}
    for field in ('title', 'artist'):
        text = value.get(field)
        if not isinstance(text, str) or not text.strip() or len(text) > 200:
            raise ValueError('Enter a song title and artist, each under 200 characters.')
        result[field] = text.strip()
    return result


class LocalLyrics:
    def __init__(self, provider, track, allow_mismatch=False):
        self.provider, self.track = provider, track
        self.allow_mismatch = allow_mismatch

    def fetch(self, record_id):
        record = self.provider.fetch(record_id)
        match = match_record(self.track, record)
        if record.get('instrumental'):
            raise ValueError('This recording is marked instrumental and has no usable sung lyrics.')
        if not match['compatible'] and not self.allow_mismatch:
            raise ValueError('Lyrics do not match the selected audio metadata: ' + '; '.join(match['reasons']))
        if not match['compatible']:
            # User explicitly chose an alternate metadata match for reading only.
            # Strip all timing, including when the provider has only synced lyrics.
            if not record.get('plainLyrics'):
                lines, _ = parse_lyrics(record)
                record['plainLyrics'] = '\n'.join(line['original'] for line in lines)
            record['syncedLyrics'] = None
        # Use the real audio length for the final lyric segment.
        record['duration'] = self.track['duration']
        record['music'] = self.track
        return record
