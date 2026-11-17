"""Network adapters. Tool schema and storage do not depend on a model vendor."""
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request


class ProviderError(Exception):
    pass


def request_json(url, *, payload=None, headers=None, timeout=30):
    body = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=body, headers={'Content-Type': 'application/json', **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            data = response.read(2_000_001)
            if len(data) > 2_000_000:
                raise ProviderError('Provider response exceeds size limit.')
            return json.loads(data)
    except urllib.error.HTTPError as exc:
        # Do not expose provider bodies, headers, API keys, or lyric text in errors.
        raise ProviderError(f'Provider returned HTTP {exc.code}. Check credentials, quota, and deployment access.') from None
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        raise ProviderError(f'Provider connection or response failed ({type(exc).__name__}).') from None


class LrcLib:
    def __init__(self):
        self.user_agent = os.getenv('LRCLIB_USER_AGENT', 'LyricAgent/0.1 (local academic research prototype)')

    def search(self, title, artist):
        def lookup(params):
            rows = request_json('https://lrclib.net/api/search?' + urllib.parse.urlencode(params),
                                headers={'User-Agent': self.user_agent})
            if not isinstance(rows, list):
                raise ProviderError('Unexpected LRCLIB search response.')
            return rows

        rows = lookup({'track_name': title, 'artist_name': artist})
        # Artist credits, accents and filename decorations often differ. Broaden only
        # when the initial structured lookup is empty; never guess a recording match.
        if not rows:
            cleaned = re.sub(r'\.(mp3|m4a|wav|flac|ogg|aac)$', '', title, flags=re.I)
            cleaned = re.sub(r'\s*[\[(](?:official|lyrics?|audio|video|visualizer)[^\])]*[\])]', '', cleaned, flags=re.I).strip()
            cleaned = re.sub(r'\s+(?:official\s+)?(?:audio|video|lyrics?)$', '', cleaned, flags=re.I).strip()
            for params in ({'q': ' '.join(filter(None, (cleaned, artist)))}, {'track_name': cleaned}):
                time.sleep(0.25)
                rows = lookup(params)
                if rows:
                    break
        return [{k: row.get(k) for k in ('id', 'trackName', 'artistName', 'albumName', 'duration', 'instrumental')}
                | {'has_timestamps': bool(row.get('syncedLyrics')),
                   'has_lyrics': bool(row.get('syncedLyrics') or row.get('plainLyrics'))} for row in rows[:20]]

    def fetch(self, record_id):
        if type(record_id) is not int or record_id < 1:
            raise ValueError('A positive LRCLIB record ID is required.')
        row = request_json(f'https://lrclib.net/api/get/{record_id}', headers={'User-Agent': self.user_agent})
        if not isinstance(row, dict) or row.get('id') != record_id:
            raise ProviderError('LRCLIB returned an unexpected recording.')
        row['provider'] = 'lrclib'
        row['source_url'] = f'https://lrclib.net/api/get/{record_id}'
        if len(row.get('plainLyrics') or '') + len(row.get('syncedLyrics') or '') > 60000:
            raise ProviderError('Lyrics exceed this prototype’s input limit.')
        return row


class AzureModel:
    """Azure v1 Chat Completions; deployment name is supplied by the account owner.

    Luna function calling on Chat Completions requires reasoning_effort=none.
    No silent fallback to another model or a mock.
    """
    def __init__(self):
        self.endpoint = os.getenv('AZURE_OPENAI_ENDPOINT', '').rstrip('/')
        self.key = os.getenv('AZURE_OPENAI_API_KEY', '')
        self.name = os.getenv('AZURE_OPENAI_DEPLOYMENT', '')

    @property
    def configured(self):
        return bool(self.endpoint and self.key and self.name)

    def complete(self, messages, tools):
        if not self.configured:
            raise ProviderError('Configure AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY, and AZURE_OPENAI_DEPLOYMENT in .env.')
        parsed = urllib.parse.urlparse(self.endpoint)
        if parsed.scheme != 'https' or not parsed.hostname or not parsed.hostname.endswith(('.openai.azure.com', '.services.ai.azure.com')):
            raise ProviderError('Use an HTTPS Azure OpenAI resource endpoint.')
        base = self.endpoint if self.endpoint.endswith('/openai/v1') else self.endpoint + '/openai/v1'
        data = request_json(base + '/chat/completions', timeout=60,
                            headers={'Authorization': 'Bearer ' + self.key},
                            payload={'model': self.name, 'messages': messages, 'tools': tools,
                                     'tool_choice': 'auto', 'parallel_tool_calls': False,
                                     'reasoning_effort': 'none', 'max_completion_tokens': 6000})
        try:
            return data['choices'][0]['message'], data.get('usage', {})
        except (KeyError, IndexError, TypeError):
            raise ProviderError('Azure returned no usable assistant message.') from None
