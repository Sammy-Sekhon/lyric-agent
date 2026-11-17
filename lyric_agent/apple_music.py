"""Apple catalog access and developer tokens. Audio remains inside MusicKit."""
import base64
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from urllib.parse import urlencode
from .providers import ProviderError, request_json
from .matching import match_record


def b64url(data):
    return base64.urlsafe_b64encode(data).rstrip(b'=').decode()


def der_to_jose(signature):
    """Convert OpenSSL's ASN.1 ECDSA signature into JWT's fixed-width r || s."""
    if len(signature) < 8 or signature[0] != 0x30 or signature[1] != len(signature)-2:
        raise ValueError('Unexpected ES256 signature encoding.')
    cursor = 2
    parts = []
    for _ in range(2):
        if signature[cursor] != 2:
            raise ValueError('Invalid ECDSA integer.')
        size = signature[cursor+1]
        part = signature[cursor+2:cursor+2+size].lstrip(b'\0')
        if len(part) > 32 or size == 0:
            raise ValueError('Expected a P-256 signing key.')
        parts.append(part.rjust(32, b'\0'))
        cursor += size+2
    if cursor != len(signature):
        raise ValueError('Invalid ECDSA signature length.')
    return b''.join(parts)


class AppleMusic:
    def __init__(self):
        self._cached = None
        self._expires = 0
        self._lock = threading.Lock()

    @property
    def configured(self):
        return bool(os.getenv('APPLE_MUSIC_DEVELOPER_TOKEN') or all(os.getenv(k) for k in
                    ('APPLE_MUSIC_TEAM_ID', 'APPLE_MUSIC_KEY_ID', 'APPLE_MUSIC_PRIVATE_KEY_PATH')))

    @property
    def storefront(self):
        value = os.getenv('APPLE_MUSIC_STOREFRONT', 'us').lower()
        if not re.fullmatch('[a-z]{2}', value):
            raise ValueError('APPLE_MUSIC_STOREFRONT must be a two-letter storefront code.')
        return value

    def token(self):
        supplied = os.getenv('APPLE_MUSIC_DEVELOPER_TOKEN', '').strip()
        if supplied:
            # Claims are only checked for obvious setup errors. Apple verifies the signature.
            try:
                header, payload, _ = supplied.split('.')
                claims = json.loads(base64.urlsafe_b64decode(payload + '=' * (-len(payload) % 4)))
                alg = json.loads(base64.urlsafe_b64decode(header + '=' * (-len(header) % 4))).get('alg')
                if alg != 'ES256' or float(claims.get('exp', 0)) <= time.time()+30:
                    raise ValueError()
            except (ValueError, TypeError, KeyError):
                raise ProviderError('Apple developer token is malformed or expired. Replace it in .env.') from None
            return supplied
        if not self.configured:
            raise ProviderError('Apple Music setup required: add a developer token or MusicKit signing-key settings to .env.')
        with self._lock:
            if self._cached and self._expires > time.time()+60:
                return self._cached
            team = os.environ['APPLE_MUSIC_TEAM_ID']
            kid = os.environ['APPLE_MUSIC_KEY_ID']
            if not re.fullmatch('[A-Za-z0-9]{10}', team) or not re.fullmatch('[A-Za-z0-9]{10}', kid):
                raise ProviderError('Apple Team ID and Key ID must each contain 10 letters/digits.')
            key_path = Path(os.environ['APPLE_MUSIC_PRIVATE_KEY_PATH']).expanduser()
            if not key_path.is_file():
                raise ProviderError('MusicKit private key file was not found. Check APPLE_MUSIC_PRIVATE_KEY_PATH.')
            now = int(time.time())
            port = os.getenv('PORT', '8765')
            origins = [f'http://127.0.0.1:{port}', f'http://localhost:{port}']
            claims = {'iss': team, 'iat': now, 'exp': now+3600, 'origin': origins}
            header = {'alg': 'ES256', 'kid': kid}
            unsigned = '.'.join(b64url(json.dumps(x, separators=(',', ':')).encode()) for x in (header, claims))
            try:
                signed = subprocess.run(['openssl', 'dgst', '-sha256', '-sign', str(key_path)],
                                        input=unsigned.encode(), capture_output=True, timeout=10, check=True)
                signature = der_to_jose(signed.stdout)
            except (OSError, subprocess.SubprocessError, ValueError):
                raise ProviderError('Could not sign Apple developer token. Use the MusicKit .p8 P-256 key and install OpenSSL.') from None
            self._cached = unsigned + '.' + b64url(signature)
            self._expires = now+3600
            return self._cached

    def get(self, path, origin):
        return request_json('https://api.music.apple.com/v1/' + path,
                            headers={'Authorization': 'Bearer ' + self.token(), 'Origin': origin})

    def search(self, term, storefront, origin):
        validate_storefront(storefront)
        data = self.get('catalog/' + storefront + '/search?' + urlencode({'term': term, 'types': 'songs', 'limit': 15}), origin)
        rows = data.get('results', {}).get('songs', {}).get('data', [])
        return [normalize_track(row, storefront) for row in rows]

    def track(self, song_id, storefront, origin):
        validate_storefront(storefront)
        if not isinstance(song_id, str) or not re.fullmatch(r'\d{1,30}', song_id):
            raise ValueError('A valid Apple catalog song ID is required.')
        data = self.get(f'catalog/{storefront}/songs/{song_id}', origin)
        rows = data.get('data', [])
        if not rows or rows[0].get('id') != song_id:
            raise ProviderError('This song is unavailable in the selected Apple Music storefront.')
        return normalize_track(rows[0], storefront)


def validate_storefront(value):
    if not isinstance(value, str) or not re.fullmatch('[a-z]{2}', value):
        raise ValueError('Invalid Apple Music storefront.')


def normalize_track(row, storefront):
    a = row.get('attributes', {})
    duration = float(a.get('durationInMillis') or 0)/1000
    return {'id': row['id'], 'provider': 'apple_music', 'storefront': storefront,
            'title': a.get('name', ''), 'artist': a.get('artistName', ''), 'album': a.get('albumName', ''),
            'duration': duration, 'isrc': a.get('isrc'), 'url': a.get('url')}




class MatchedLyrics:
    """Recheck the fetched record; do not trust a client-provided match assertion."""
    def __init__(self, provider, track):
        self.provider, self.track = provider, track

    def fetch(self, record_id):
        record = self.provider.fetch(record_id)
        match = match_record(self.track, record)
        if not match['compatible']:
            raise ValueError('Lyrics do not match the Apple recording: ' + '; '.join(match['reasons']))
        record['music'] = self.track
        return record
