"""Network adapters. Tool schema and storage do not depend on a model vendor."""
import html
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

    def complete(self, messages, tools, tool_choice='auto'):
        if not self.configured:
            raise ProviderError('Configure AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY, and AZURE_OPENAI_DEPLOYMENT in .env.')
        parsed = urllib.parse.urlparse(self.endpoint)
        if parsed.scheme != 'https' or not parsed.hostname or not parsed.hostname.endswith(('.openai.azure.com', '.services.ai.azure.com')):
            raise ProviderError('Use an HTTPS Azure OpenAI resource endpoint.')
        base = self.endpoint if self.endpoint.endswith('/openai/v1') else self.endpoint + '/openai/v1'
        data = request_json(base + '/chat/completions', timeout=60,
                            headers={'Authorization': 'Bearer ' + self.key},
                            payload={'model': self.name, 'messages': messages,
                                     'reasoning_effort': 'none', 'max_completion_tokens': 6000}
                            | ({'tools': tools, 'tool_choice': tool_choice, 'parallel_tool_calls': False} if tools else {}))
        try:
            return data['choices'][0]['message'], data.get('usage', {})
        except (KeyError, IndexError, TypeError):
            raise ProviderError('Azure returned no usable assistant message.') from None


VIDEO_ID = re.compile(r'[A-Za-z0-9_-]{11}')
ISO_DURATION = re.compile(r'P(?:(\d+)D)?T?(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?')


def iso_seconds(value):
    match = ISO_DURATION.fullmatch(value or '')
    if not match or not any(match.groups()):
        return 0
    days, hours, minutes, seconds = (int(x or 0) for x in match.groups())
    return days * 86400 + hours * 3600 + minutes * 60 + seconds


class YouTube:
    """YouTube Data API v3 search. Playback happens in YouTube's embedded player;
    this app never downloads or stores video or audio streams."""
    BASE = 'https://www.googleapis.com/youtube/v3/'

    def __init__(self):
        self.key = os.getenv('YOUTUBE_API_KEY', '')

    @property
    def configured(self):
        return bool(self.key)

    def search(self, query, limit=8):
        if not self.configured:
            raise ProviderError('Configure YOUTUBE_API_KEY in .env to let the agent find songs.')
        if not isinstance(query, str) or not query.strip() or len(query) > 200:
            raise ValueError('A search query under 200 characters is required.')
        found = request_json(self.BASE + 'search?' + urllib.parse.urlencode({
            'part': 'snippet', 'type': 'video', 'videoEmbeddable': 'true', 'maxResults': limit,
            'q': query.strip(), 'key': self.key}))
        ids = [item.get('id', {}).get('videoId') for item in (found.get('items') or []) if isinstance(item, dict)]
        ids = [x for x in ids if isinstance(x, str) and VIDEO_ID.fullmatch(x)]
        if not ids:
            return []
        # search.list has no durations; videos.list (1 quota unit) supplies them.
        details = request_json(self.BASE + 'videos?' + urllib.parse.urlencode({
            'part': 'snippet,contentDetails,status', 'id': ','.join(ids), 'key': self.key}))
        by_id = {row.get('id'): row for row in (details.get('items') or []) if isinstance(row, dict)}
        results = []
        for video_id in ids:  # Keep YouTube's relevance order.
            row = by_id.get(video_id)
            if not row:
                continue
            snippet, status = row.get('snippet') or {}, row.get('status') or {}
            duration = iso_seconds((row.get('contentDetails') or {}).get('duration'))
            if not status.get('embeddable', False) or not 0 < duration <= 7200 or snippet.get('liveBroadcastContent', 'none') != 'none':
                continue
            channel = str(snippet.get('channelTitle') or '')[:200]
            results.append({'video_id': video_id, 'title': str(snippet.get('title') or '')[:200],
                            'channel': channel, 'duration': duration,
                            # Auto-generated "Artist - Topic" uploads carry the album master audio.
                            'topic_channel': channel.endswith(' - Topic')})
        return results


class Wikipedia:
    """MediaWiki Action API (no key). Only plain-text extracts are returned to the model."""
    LANGUAGE = re.compile(r'[a-z]{2,3}')
    TAGS = re.compile(r'<[^>]+>')

    def __init__(self):
        self.user_agent = os.getenv('WIKIPEDIA_USER_AGENT') or 'LyricAgent/0.1 (local academic research prototype)'

    def _api(self, language, params):
        if not isinstance(language, str) or not self.LANGUAGE.fullmatch(language):
            raise ValueError('Use a Wikipedia language code such as en, es or pa.')
        query = urllib.parse.urlencode(params | {'format': 'json', 'formatversion': 2})
        return request_json(f'https://{language}.wikipedia.org/w/api.php?{query}',
                            headers={'User-Agent': self.user_agent}, timeout=20)

    @staticmethod
    def url(title, language):
        return f'https://{language}.wikipedia.org/wiki/' + urllib.parse.quote(title.replace(' ', '_'))

    def search(self, query, language='en', limit=5):
        if not isinstance(query, str) or not query.strip() or len(query) > 200:
            raise ValueError('A search query under 200 characters is required.')
        data = self._api(language, {'action': 'query', 'list': 'search', 'srsearch': query.strip(),
                                    'srlimit': limit, 'srprop': 'snippet'})
        rows = (data.get('query') or {}).get('search') or []
        return [{'title': str(r.get('title'))[:200],
                 'snippet': html.unescape(self.TAGS.sub('', str(r.get('snippet') or '')))[:300],
                 'url': self.url(str(r.get('title')), language)} for r in rows if isinstance(r, dict) and r.get('title')]

    def page(self, title, language='en', limit=6000):
        data = self._api(language, {'action': 'query', 'prop': 'extracts', 'explaintext': 1,
                                    'redirects': 1, 'titles': title})
        pages = (data.get('query') or {}).get('pages') or []
        page = pages[0] if pages and isinstance(pages[0], dict) else {}
        if page.get('missing') or not page.get('extract'):
            raise ValueError('That Wikipedia article has no readable text.')
        text = re.sub(r'\n{3,}', '\n\n', page['extract']).strip()
        return {'title': page.get('title', title), 'url': self.url(page.get('title', title), language),
                'text': text[:limit], 'truncated': len(text) > limit}
