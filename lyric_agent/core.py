"""Provider-independent data, timing, and persistence. No audio is stored."""
import hashlib
import json
import math
import re
import unicodedata
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

STAMP = re.compile(r'\[(\d+):([0-5]\d(?:\.\d{1,3})?)\]')


def search_key(text):
    """Case- and accent-insensitive form for searching ("titi" finds "Tití"). Only used for
    comparison; stored text keeps its combining marks."""
    text = unicodedata.normalize('NFKD', ' '.join(str(text).split()).casefold())
    return ''.join(ch for ch in text if not unicodedata.combining(ch)).strip()


def parse_lyrics(record):
    duration = float(record.get('duration') or 0)
    if not math.isfinite(duration) or not 0 < duration <= 7200:
        raise ValueError('A finite recording duration between 0 and 7200 seconds is required.')
    timed = []
    lrc = record.get('syncedLyrics') or ''
    offset_match = re.search(r'\[offset:([+-]?\d+)\]', lrc, re.I)
    offset = int(offset_match[1]) / 1000 if offset_match else 0
    for row in lrc.splitlines():
        stamps = list(STAMP.finditer(row))
        if not stamps:
            continue
        text = STAMP.sub('', row).strip()
        for stamp in stamps:
            start = max(0, int(stamp[1]) * 60 + float(stamp[2]) + offset)
            if start >= duration:
                raise ValueError('Lyric timestamps exceed the selected recording duration.')
            timed.append((start, text))
    if timed:
        # Multiple lines at the same instant become a single display segment.
        grouped = {}
        for start, text in sorted(timed):
            grouped.setdefault(start, [])
            if text:
                grouped[start].append(text)
        points = sorted(grouped)
        lines = []
        for i, start in enumerate(points):
            text = '\n'.join(grouped[start])
            if text:
                lines.append({'id': f'L{len(lines)+1:03}', 'original': text,
                              'start': start, 'end': points[i+1] if i+1 < len(points) else duration})
        if lines:
            return lines, 'timed'
    plain = record.get('plainLyrics') or ''
    lines = [{'id': f'L{i+1:03}', 'original': line.strip(), 'start': None, 'end': None}
             for i, line in enumerate(x for x in plain.splitlines() if x.strip())]
    if not lines:
        raise ValueError('No usable lyrics found (the track may be instrumental).')
    return lines, 'untimed'


def lyric_line_counts(record):
    """(timed lines with words, plain lines with words). LRCLIB has many empty entries,
    e.g. syncedLyrics == "[04:20.73] ", that look synced but contain no lyrics."""
    synced = sum(1 for row in (record.get('syncedLyrics') or '').splitlines()
                 if STAMP.search(row) and STAMP.sub('', row).strip())
    plain = sum(1 for row in (record.get('plainLyrics') or '').splitlines() if row.strip())
    return synced, plain


def strip_timing(record):
    """Make a record reading-only: keep its text, drop every timestamp."""
    if not record.get('plainLyrics'):
        lines, _ = parse_lyrics(record)
        record['plainLyrics'] = '\n'.join(line['original'] for line in lines)
    record['syncedLyrics'] = None
    return record


def validate_translation(lines, translations, target=None):
    from .languages import script_problem
    errors = []
    if not isinstance(translations, list):
        return ['translations must be a list']
    expected = [x['id'] for x in lines]
    ids = []
    for row in translations:
        if not isinstance(row, dict):
            errors.append('Each translation must be an object')
            continue
        ids.append(row.get('id'))
        if not isinstance(row.get('translation'), str) or not row['translation'].strip():
            errors.append(f"Empty translation for {row.get('id')}")
        elif len(row['translation']) > 4000:
            errors.append('Translation exceeds per-line length limit')
        elif target and (problem := script_problem(row['translation'], target)):
            errors.append(f"{row.get('id')} {problem}; rewrite it in {target}")
    if ids != expected:
        errors.append('Return every source ID exactly once, in source order. Expected: ' + ', '.join(expected))
    return errors


def active_line(lines, seconds):
    return next((x['id'] for x in lines if x['start'] is not None and x['start'] <= seconds < x['end']), None)


class Store:
    def __init__(self, filename):
        self.path = str(filename)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute('CREATE TABLE IF NOT EXISTS artifacts (id TEXT PRIMARY KEY, cache_key TEXT UNIQUE, created TEXT, payload TEXT)')
            # Videos whose owners refused embedding in this app (YouTube 100/101/150).
            db.execute('CREATE TABLE IF NOT EXISTS blocked_videos (video_id TEXT PRIMARY KEY, code INTEGER, created TEXT)')
            db.execute('CREATE TABLE IF NOT EXISTS explanations (cache_key TEXT PRIMARY KEY, created TEXT, payload TEXT)')
            # YouTube search results: each search costs daily quota, so repeats are served locally.
            db.execute('CREATE TABLE IF NOT EXISTS youtube_searches (query TEXT PRIMARY KEY, stamp REAL, payload TEXT)')

    def connect(self):
        return sqlite3.connect(self.path, timeout=10)

    def save(self, record, target, model, translations, prompt_version='v1'):
        lines, timing = parse_lyrics(record)
        errors = validate_translation(lines, translations)
        if errors:
            raise ValueError('; '.join(errors))
        source_hash = hashlib.sha256(json.dumps(lines, sort_keys=True).encode()).hexdigest()
        key = f"{record.get('provider', 'lrclib')}:{record['id']}:{source_hash}:{target}:{model}:{prompt_version}"
        music = record.get('music')
        if music:
            key += ':' + music['provider'] + ':' + music.get('storefront', '') + ':' + music['id']
        artifact_id = hashlib.sha256(key.encode()).hexdigest()[:24]
        timing_source = record.get('timing_source') or ('lrclib' if timing == 'timed' else 'none')
        notes = {'lrclib': 'Line ends inferred from next LRC timestamp; final line ends at track duration.',
                 'aligned': f"Line starts aligned to the audio by on-device speech recognition "
                            f"({record.get('timing_coverage', 0):.0%} of lines matched; the rest interpolated).",
                 'transcribed': 'Lyrics and timing transcribed from the audio by on-device speech recognition; '
                                'expect misheard words.',
                 'none': 'No timestamps available for this recording.'}
        artifact = {'id': artifact_id, 'title': record['trackName'], 'artist': record['artistName'],
                    'album': record.get('albumName', ''), 'duration': record['duration'],
                    'target': target, 'model': model, 'prompt_version': prompt_version, 'music': music,
                    'timing': timing, 'timing_source': timing_source, 'timing_note': notes.get(timing_source, ''),
                    'transcription': record.get('transcription'), 'words': record.get('words'),
                    'source': {'provider': record.get('provider', 'lrclib'), 'id': record['id'],
                               'url': record.get('source_url'), 'sha256': source_hash},
                    'lines': [dict(line, translation=translated['translation'].strip())
                              for line, translated in zip(lines, translations)]}
        with self.connect() as db:
            db.execute('INSERT OR REPLACE INTO artifacts VALUES (?, ?, ?, ?)',
                       (artifact_id, key, datetime.now(timezone.utc).isoformat(), json.dumps(artifact)))
        return artifact

    def get(self, artifact_id):
        with self.connect() as db:
            row = db.execute('SELECT payload FROM artifacts WHERE id=?', (artifact_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def cached_search(self, query, max_age, now=None):
        with self.connect() as db:
            row = db.execute('SELECT stamp, payload FROM youtube_searches WHERE query=?', (query,)).fetchone()
        if row and (now if now is not None else time.time()) - row[0] <= max_age:
            return json.loads(row[1])
        return None

    def cache_search(self, query, results, now=None):
        with self.connect() as db:
            db.execute('INSERT OR REPLACE INTO youtube_searches VALUES (?, ?, ?)',
                       (query, now if now is not None else time.time(), json.dumps(results, ensure_ascii=False)))

    def relink(self, artifact_id, music):
        """Copy a saved translation onto a different recording (no new model run).

        The original stays in the library; linking the same video again returns the same copy."""
        with self.connect() as db:
            row = db.execute('SELECT cache_key, payload FROM artifacts WHERE id=?', (artifact_id,)).fetchone()
            if row is None:
                return None
            key = f"{row[0]}|linked:{music['provider']}:{music['id']}"
            copy = json.loads(row[1]) | {'music': music, 'offset': 0.0, 'linked_from': artifact_id}
            copy['id'] = hashlib.sha256(key.encode()).hexdigest()[:24]
            db.execute('INSERT OR REPLACE INTO artifacts VALUES (?, ?, ?, ?)',
                       (copy['id'], key, datetime.now(timezone.utc).isoformat(), json.dumps(copy)))
        return copy

    def set_offset(self, artifact_id, offset):
        """Per-song sync nudge in seconds (positive = lyrics appear later)."""
        with self.connect() as db:
            row = db.execute('SELECT payload FROM artifacts WHERE id=?', (artifact_id,)).fetchone()
            if row is None:
                return None
            artifact = json.loads(row[0]) | {'offset': round(float(offset), 2)}
            db.execute('UPDATE artifacts SET payload=? WHERE id=?', (json.dumps(artifact), artifact_id))
        return artifact['offset']

    def set_romanization(self, artifact_id, style, romanization):
        """Attach a Latin-script reading ('romanized' or 'transliterated', generated once per
        song and style) to a saved translation."""
        with self.connect() as db:
            row = db.execute('SELECT payload FROM artifacts WHERE id=?', (artifact_id,)).fetchone()
            if row is None:
                return None
            artifact = json.loads(row[0])
            artifact['romanization'] = (artifact.get('romanization') or {}) | {style: romanization}
            db.execute('UPDATE artifacts SET payload=? WHERE id=?', (json.dumps(artifact), artifact_id))
        return artifact

    def set_words(self, artifact_id, words):
        """Attach word-by-word timing (see words.py) to a saved translation."""
        with self.connect() as db:
            row = db.execute('SELECT payload FROM artifacts WHERE id=?', (artifact_id,)).fetchone()
            if row is None:
                return None
            artifact = json.loads(row[0]) | {'words': words}
            db.execute('UPDATE artifacts SET payload=? WHERE id=?', (json.dumps(artifact), artifact_id))
        return artifact

    def delete(self, artifact_id):
        """Remove a saved translation and its cached line explanations. Returns True if it existed."""
        with self.connect() as db:
            gone = db.execute('DELETE FROM artifacts WHERE id=?', (artifact_id,)).rowcount
            prefix = artifact_id + ':'  # explanation keys start with "<artifact id>:"
            db.execute('DELETE FROM explanations WHERE substr(cache_key, 1, ?) = ?', (len(prefix), prefix))
        return bool(gone)

    def block_video(self, video_id, code=None):
        with self.connect() as db:
            db.execute('INSERT OR REPLACE INTO blocked_videos VALUES (?, ?, ?)',
                       (video_id, code, datetime.now(timezone.utc).isoformat()))

    def blocked_videos(self, ids):
        ids = list(ids)
        if not ids:
            return set()
        with self.connect() as db:
            rows = db.execute(f"SELECT video_id FROM blocked_videos WHERE video_id IN ({','.join('?' * len(ids))})", ids)
            return {row[0] for row in rows}

    def get_explanation(self, key):
        with self.connect() as db:
            row = db.execute('SELECT payload FROM explanations WHERE cache_key=?', (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def save_explanation(self, key, payload):
        with self.connect() as db:
            db.execute('INSERT OR REPLACE INTO explanations VALUES (?, ?, ?)',
                       (key, datetime.now(timezone.utc).isoformat(), json.dumps(payload, ensure_ascii=False)))
        return payload

    def list(self, query=None, limit=50):
        """Newest first. With `query`, every saved song whose title, artist, album or language
        contains it (case- and accent-insensitive), then songs with a lyric line or translation
        that does, each with the first such line as `match`."""
        with self.connect() as db:
            sql = 'SELECT payload FROM artifacts ORDER BY created DESC'
            rows = db.execute(sql + ('' if query else ' LIMIT ?'), () if query else (limit,)).fetchall()
        artifacts = [json.loads(row[0]) for row in rows]
        needle = search_key(query or '')
        if needle:
            by_name, by_line = [], []
            for a in artifacts:
                if needle in search_key(' '.join(str(a.get(k) or '') for k in ('title', 'artist', 'album', 'target'))):
                    by_name.append(a)
                    continue
                for line in a.get('lines', []):
                    hit = next((text for text in (line.get('original'), line.get('translation'))
                                if text and needle in search_key(text)), None)
                    if hit:
                        by_line.append(dict(a, _match={'line_id': line['id'], 'text': hit}))
                        break
            artifacts = (by_name + by_line)[:limit]
        return [{k: a[k] for k in ('id', 'title', 'artist', 'target', 'model', 'timing')}
                | {'playback': (a.get('music') or {}).get('provider'),
                   'timing_source': a.get('timing_source') or ('lrclib' if a['timing'] == 'timed' else 'none')}
                | ({'match': a['_match']} if '_match' in a else {})
                for a in artifacts]


DEMO_RECORD = {'id': 'original-demo', 'provider': 'fixture', 'trackName': 'Across the Window',
               'artistName': 'Original project sample', 'albumName': 'Prototype fixtures', 'duration': 24,
               'source_url': None,
               'syncedLyrics': '[00:00.00]\n[00:02.00]The morning rests against my window\n[00:07.00]I leave a little room for light\n[00:12.00]Your laughter follows through the hallway\n[00:18.00]And turns the quiet into gold\n[00:23.00]'}
DEMO_TRANSLATIONS = [
    {'id': 'L001', 'translation': 'La mañana descansa junto a mi ventana'},
    {'id': 'L002', 'translation': 'Dejo un pequeño espacio para la luz'},
    {'id': 'L003', 'translation': 'Tu risa me sigue por el pasillo'},
    {'id': 'L004', 'translation': 'Y convierte el silencio en oro'},
]
