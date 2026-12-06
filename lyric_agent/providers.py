"""Network adapters. Tool schema and storage do not depend on a model vendor."""
import html
import http.client
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from .core import lyric_line_counts
from .languages import LANGUAGES, languages_for_tag
from .matching import normalized, same_artist


class ProviderError(Exception):
    def __init__(self, message, status=None, reason=None, retry_after=None):
        super().__init__(message)
        self.status, self.reason, self.retry_after = status, reason, retry_after


class QuotaExceeded(ProviderError):
    """A provider's quota is used up until a known time; retrying sooner cannot help."""


def _error_reason(raw):
    """Machine-readable reason code only (e.g. Google's "quotaExceeded"); never body text."""
    try:
        error = json.loads(raw).get('error') or {}
    except (ValueError, AttributeError):
        return None
    if not isinstance(error, dict):
        return None
    rows = error.get('errors') if isinstance(error.get('errors'), list) else []
    reason = (rows[0].get('reason') if rows and isinstance(rows[0], dict) else None) or error.get('code') or error.get('status')
    return str(reason)[:40] if reason and re.fullmatch(r'[A-Za-z0-9_.-]{1,40}', str(reason)) else None


def request_json(url, *, payload=None, headers=None, timeout=30, service='Provider'):
    body = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=body, headers={'Content-Type': 'application/json', **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            data = response.read(2_000_001)
            if len(data) > 2_000_000:
                raise ProviderError(f'{service} response exceeds size limit.')
            return json.loads(data)
    except urllib.error.HTTPError as exc:
        # Name the service and a reason code, but never echo bodies, headers, keys or lyrics.
        reason = _error_reason(exc.read(65536))
        try:
            retry_after = float(exc.headers.get('Retry-After') or 0) or None
        except (TypeError, ValueError):
            retry_after = None
        hint = {401: ' Check the API key.', 403: ' Check access and quota.', 404: ' Not found.',
                429: ' Rate or quota limit reached.'}.get(exc.code, '')
        raise ProviderError(f'{service} returned HTTP {exc.code}' + (f' ({reason})' if reason else '') + f'.{hint}',
                            exc.code, reason, retry_after) from None
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, http.client.HTTPException, OSError) as exc:
        # Includes dropped connections (ConnectionResetError, RemoteDisconnected, IncompleteRead).
        raise ProviderError(f'{service} connection or response failed ({type(exc).__name__}).') from None


class LrcLib:
    def __init__(self):
        self.user_agent = os.getenv('LRCLIB_USER_AGENT', 'LyricAgent/0.1 (local academic research prototype)')

    def search(self, title, artist):
        def lookup(params):
            rows = request_json('https://lrclib.net/api/search?' + urllib.parse.urlencode(params),
                                headers={'User-Agent': self.user_agent}, service='LRCLIB')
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
        out = []
        for row in rows[:20]:
            timed, plain = lyric_line_counts(row)
            out.append({k: row.get(k) for k in ('id', 'trackName', 'artistName', 'albumName', 'duration', 'instrumental')}
                       | {'has_timestamps': timed > 0, 'has_lyrics': max(timed, plain) > 0,
                          'line_count': max(timed, plain)})
        return out

    def fetch(self, record_id):
        if type(record_id) is not int or record_id < 1:
            raise ValueError('A positive LRCLIB record ID is required.')
        row = request_json(f'https://lrclib.net/api/get/{record_id}', headers={'User-Agent': self.user_agent}, service='LRCLIB')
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
    label = 'GPT-6 Luna'
    where = 'Azure AI Foundry'
    languages = list(LANGUAGES)
    retries = 3
    sleep = staticmethod(time.sleep)
    time_scale = 1  # multiplier for the agent's reasoning-time budget

    def __init__(self):
        self.endpoint = os.getenv('AZURE_OPENAI_ENDPOINT', '').rstrip('/')
        self.key = os.getenv('AZURE_OPENAI_API_KEY', '')
        self.name = os.getenv('AZURE_OPENAI_DEPLOYMENT', '')

    @property
    def configured(self):
        return bool(self.endpoint and self.key and self.name)

    def complete(self, messages, tools, tool_choice='auto'):
        if not self.configured:
            raise ProviderError('Add your Azure endpoint, deployment name and API key in Settings (or in .env).')
        parsed = urllib.parse.urlparse(self.endpoint)
        if parsed.scheme != 'https' or not parsed.hostname or not parsed.hostname.endswith(('.openai.azure.com', '.services.ai.azure.com', '.cognitiveservices.azure.com')):
            raise ProviderError('Use an HTTPS Azure OpenAI resource endpoint.')
        base = self.endpoint if self.endpoint.endswith('/openai/v1') else self.endpoint + '/openai/v1'
        payload = ({'model': self.name, 'messages': messages, 'reasoning_effort': 'none', 'max_completion_tokens': 6000}
                   | ({'tools': tools, 'tool_choice': tool_choice, 'parallel_tool_calls': False} if tools else {}))
        for attempt in range(self.retries + 1):
            try:
                data = request_json(base + '/chat/completions', timeout=60, payload=payload, service='Azure OpenAI',
                                    headers={'Authorization': 'Bearer ' + self.key})
                break
            except ProviderError as exc:
                # Per-minute rate limits clear quickly: wait as Azure asks (bounded), then retry.
                if exc.status != 429 or attempt == self.retries:
                    raise
                self.sleep(min(exc.retry_after or 2 * 2 ** attempt, 20))
        try:
            return data['choices'][0]['message'], data.get('usage', {})
        except (KeyError, IndexError, TypeError):
            raise ProviderError('Azure returned no usable assistant message.') from None


VIDEO_ID = re.compile(r'[A-Za-z0-9_-]{11}')
CHANNEL_ID = re.compile(r'UC[A-Za-z0-9_-]{22}')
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

    QUOTA_REASONS = {'quotaExceeded', 'rateLimitExceeded', 'dailyLimitExceeded', 'userRateLimitExceeded'}
    CACHE_SECONDS = 7 * 86400
    # Observed 2026-11-17: searches failed with "Search Queries per day" and worked again ~30 min
    # later, so quota returns during the day. Back off briefly instead of blocking until midnight.
    BACKOFF_SECONDS = 30 * 60

    UPLOADS_SECONDS = 3 * 86400
    UPLOAD_PAGES = 10  # 50 uploads per page, 1 quota unit each

    def __init__(self, cache=None, now=time.time, artists=None):
        self.key = os.getenv('YOUTUBE_API_KEY', '')
        self.cache, self.now = cache, now
        self.artists = artists  # Wikidata: artist -> official channel ids (no quota)
        self.exhausted_until = 0.0  # epoch seconds; searches are skipped until then

    def _cached(self, key, max_age, fetch):
        if self.cache is not None:
            hit = self.cache.cached_search(key, max_age, self.now())
            if hit is not None:
                return hit
        value = fetch()
        if self.cache is not None:
            self.cache.cache_search(key, value, self.now())
        return value

    def uploads(self, channel_id):
        """Every upload of one channel as [{video_id, title}], via its uploads playlist
        (playlistItems.list: 1 unit per 50 videos, versus 100 units per search)."""
        if not CHANNEL_ID.fullmatch(channel_id or ''):
            raise ValueError('Invalid YouTube channel id.')

        def fetch():
            rows, token = [], None
            for _ in range(self.UPLOAD_PAGES):
                params = {'part': 'snippet', 'playlistId': 'UU' + channel_id[2:], 'maxResults': 50}
                try:
                    page = self._get('playlistItems', params | ({'pageToken': token} if token else {}))
                except ProviderError as exc:
                    if exc.status == 404 and not isinstance(exc, QuotaExceeded):
                        return []  # channel without public uploads
                    raise
                for item in page.get('items') or []:
                    snippet = (item.get('snippet') or {}) if isinstance(item, dict) else {}
                    video_id = (snippet.get('resourceId') or {}).get('videoId')
                    if isinstance(video_id, str) and VIDEO_ID.fullmatch(video_id):
                        rows.append({'video_id': video_id, 'title': str(snippet.get('title') or '')[:200]})
                token = page.get('nextPageToken')
                if not token:
                    break
            return rows
        return self._cached('uploads:' + channel_id, self.UPLOADS_SECONDS, fetch)

    def from_artist_channel(self, artist, title, limit=25):
        """Uploads of the song on the artist's official channel(s), found without search quota:
        Wikidata names the channel, its uploads playlist is listed, titles are matched here."""
        if not self.configured or self.artists is None:
            return []
        song = normalized(title)
        if not song:
            return []
        ids = []
        for channel_id in self.artists.youtube_channels(artist):
            for video in self.uploads(channel_id):
                if f' {song} ' in f" {normalized(video['title'])} " and video['video_id'] not in ids:
                    ids.append(video['video_id'])
        # Shorts and teasers share the song title; real uploads are longer than 45 s.
        found = [v for v in self._details(ids[:limit]) if v['duration'] >= 45] if ids else []
        return [v | {'source': 'artist_channel'} for v in found]

    @property
    def configured(self):
        return bool(self.key)

    def quota(self):
        exhausted = self.now() < self.exhausted_until
        return {'exhausted': exhausted, 'resets_at': self.exhausted_until if exhausted else None}

    def quota_message(self):
        left = max(1, round((self.exhausted_until - self.now()) / 60))
        return (f"YouTube's daily search quota for this API key is used up for now. Google restores it over the day "
                f"(fully by midnight Pacific time); the app will try YouTube again in about {left} min. Meanwhile, "
                f"open songs from your Library or use your own audio file.")

    def _get(self, endpoint, params):
        try:
            return request_json(self.BASE + endpoint + '?' + urllib.parse.urlencode(params | {'key': self.key}),
                                service='YouTube Data API')
        except ProviderError as exc:
            if exc.status in (403, 429) and exc.reason in self.QUOTA_REASONS:
                self.exhausted_until = self.now() + self.BACKOFF_SECONDS
                raise QuotaExceeded(self.quota_message(), exc.status, exc.reason) from None
            raise

    def search(self, query, limit=25, syndicated=True):
        if not self.configured:
            raise ProviderError('Add a YouTube API key in Settings (or YOUTUBE_API_KEY in .env) to let the agent find songs.')
        if not isinstance(query, str) or not query.strip() or len(query) > 200:
            raise ValueError('A search query under 200 characters is required.')
        cache_key = json.dumps([' '.join(query.casefold().split()), limit, syndicated], ensure_ascii=False)
        if self.cache is not None:
            hit = self.cache.cached_search(cache_key, self.CACHE_SECONDS, self.now())
            if hit is not None:
                return hit  # repeated searches cost no quota
        if self.quota()['exhausted']:
            raise QuotaExceeded(self.quota_message(), 429, 'quotaExceeded')
        results = self._search(query, limit, syndicated)
        if self.cache is not None:
            self.cache.cache_search(cache_key, results, self.now())
        return results

    @staticmethod
    def video_id_from(text):
        """Accept a bare id or watch / youtu.be / shorts / embed / music.youtube.com URLs."""
        text = (text or '').strip()
        if VIDEO_ID.fullmatch(text):
            return text
        parsed = urllib.parse.urlparse(text if '://' in text else 'https://' + text)
        host = (parsed.hostname or '').lower().removeprefix('www.').removeprefix('m.')
        if host == 'youtu.be':
            candidate = parsed.path.strip('/').split('/')[0]
        elif host in ('youtube.com', 'music.youtube.com', 'youtube-nocookie.com'):
            query = urllib.parse.parse_qs(parsed.query)
            parts = parsed.path.strip('/').split('/')
            candidate = query.get('v', [''])[0] or (parts[1] if len(parts) > 1 and parts[0] in ('shorts', 'embed', 'live') else '')
        else:
            candidate = ''
        if not VIDEO_ID.fullmatch(candidate):
            raise ValueError('Paste a YouTube video link, e.g. https://www.youtube.com/watch?v=…')
        return candidate

    def video(self, video_id):
        """Details for one video via videos.list (1 unit; not the daily search quota)."""
        if not self.configured:
            raise ProviderError('Add a YouTube API key in Settings (or YOUTUBE_API_KEY in .env) to link YouTube videos.')
        rows = self._details([video_id])
        if not rows:
            raise ValueError('That video was not found, is live, longer than two hours, or its owner does not allow embedding.')
        return rows[0]

    def _search(self, query, limit, syndicated):
        found = self._get('search', {
            'part': 'snippet', 'type': 'video', 'videoEmbeddable': 'true', 'maxResults': limit,
            'q': query.strip()} | ({'videoSyndicated': 'true'} if syndicated else {}))
        ids = [item.get('id', {}).get('videoId') for item in (found.get('items') or []) if isinstance(item, dict)]
        ids = [x for x in ids if isinstance(x, str) and VIDEO_ID.fullmatch(x)]
        if not ids:
            return []
        return self._details(ids)

    def _details(self, ids):
        # search.list has no durations; videos.list (1 quota unit) supplies them.
        details = self._get('videos', {'part': 'snippet,contentDetails,status', 'id': ','.join(ids)})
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


class Wikidata:
    """Official YouTube channel ids of artists (Wikidata property P2397), via the MediaWiki
    API: no key and no YouTube quota. Answers are cached for 30 days (including "none")."""
    CACHE_SECONDS = 30 * 86400

    def __init__(self, cache=None, now=time.time):
        self.cache, self.now = cache, now
        self.user_agent = os.getenv('WIKIPEDIA_USER_AGENT') or 'LyricAgent/0.1 (local academic research prototype)'

    def _api(self, params):
        return request_json('https://www.wikidata.org/w/api.php?' + urllib.parse.urlencode(params | {'format': 'json'}),
                            headers={'User-Agent': self.user_agent}, timeout=20, service='Wikidata')

    def youtube_channels(self, artist):
        if not isinstance(artist, str) or not normalized(artist) or len(artist) > 200:
            return []
        key = 'wikidata-channels:' + normalized(artist)
        if self.cache is not None:
            hit = self.cache.cached_search(key, self.CACHE_SECONDS, self.now())
            if hit is not None:
                return hit
        hits = self._api({'action': 'wbsearchentities', 'search': artist.strip(), 'language': 'en',
                          'type': 'item', 'limit': 5}).get('search') or []
        # Only an entity whose name is this artist (not a song or album of the same name).
        named = [h['id'] for h in hits if isinstance(h, dict) and re.fullmatch(r'Q\d+', str(h.get('id')))
                 and any(same_artist(artist, str(text)) for text in
                         (h.get('label') or '', (h.get('match') or {}).get('text') or ''))]
        channels = []
        if named:
            entities = self._api({'action': 'wbgetentities', 'ids': '|'.join(named), 'props': 'claims'}).get('entities') or {}
            for entity_id in named:  # search relevance order; the first entity with channels wins
                claims = ((entities.get(entity_id) or {}).get('claims') or {}).get('P2397') or []
                channels = [c['mainsnak']['datavalue']['value'] for c in claims
                            if c.get('rank') != 'deprecated' and isinstance(((c.get('mainsnak') or {}).get('datavalue') or {}).get('value'), str)
                            and CHANNEL_ID.fullmatch(c['mainsnak']['datavalue']['value'])][:3]
                if channels:
                    break
        if self.cache is not None:
            self.cache.cache_search(key, channels, self.now())
        return channels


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
                            headers={'User-Agent': self.user_agent}, timeout=20, service='Wikipedia')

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


class OllamaModel:
    """Open-weight model served by a local Ollama runtime (native /api/chat).

    Speaks the same message/tool format as AzureModel to the agents: OpenAI-style
    messages in, an assistant message with tool_calls (JSON-string arguments) out.
    The native API is used because it allows a larger context window and turning
    off "thinking" output, which the OpenAI-compatible endpoint does not.
    """
    where = 'this Mac (Ollama)'
    time_scale = 6  # local generation is several times slower than Azure
    reminders = 2   # small models sometimes stop early; allow one more concrete reminder

    def __init__(self, tag=None, label=None):
        self.base = os.getenv('OLLAMA_URL', 'http://127.0.0.1:11434').rstrip('/')
        self.tag = tag or os.getenv('LOCAL_MODEL', 'gemma4:12b')
        self.label = label or os.getenv('LOCAL_MODEL_LABEL') or self.tag
        self.name = f'ollama/{self.tag}'
        self.context = int(os.getenv('LOCAL_MODEL_CONTEXT', '16384'))
        self.languages = languages_for_tag(self.tag)
        self._think = True  # send think=false until the runtime says the model has no such switch
        self._checked = (0.0, False)

    @property
    def configured(self):
        stamp, ok = self._checked
        if time.monotonic() - stamp < 10:
            return ok
        try:
            tags = request_json(self.base + '/api/tags', timeout=1.5, service='Ollama')
            names = {m.get('name') for m in tags.get('models', []) if isinstance(m, dict)}
            ok = self.tag in names or f'{self.tag}:latest' in names
        except ProviderError:
            ok = False
        self._checked = (time.monotonic(), ok)
        return ok

    @staticmethod
    def _outgoing(messages):
        names, out = {}, []
        for m in messages:
            m = dict(m)
            if m.get('tool_calls'):
                calls = []
                for c in m['tool_calls']:
                    names[c.get('id')] = c['function']['name']
                    args = c['function'].get('arguments') or '{}'
                    calls.append({'function': {'name': c['function']['name'],
                                               'arguments': json.loads(args) if isinstance(args, str) else args}})
                m['tool_calls'] = calls
            if m.get('role') == 'tool':
                m = {'role': 'tool', 'content': m.get('content') or '', 'tool_name': names.get(m.get('tool_call_id'), '')}
            if m.get('content') is None:
                m['content'] = ''
            out.append(m)
        return out

    def complete(self, messages, tools, tool_choice='auto'):
        if not self.configured:
            raise ProviderError(f'Local model {self.tag} is not available. Start Ollama and run: ollama pull {self.tag}')
        payload = {'model': self.tag, 'messages': self._outgoing(messages), 'stream': False, 'keep_alive': '20m',
                   'options': {'num_ctx': self.context, 'temperature': 0.2}}
        if tools:
            payload['tools'] = tools  # tool_choice is not supported by Ollama; prompts carry that intent
        if self._think:
            payload['think'] = False
        try:
            data = request_json(self.base + '/api/chat', payload=payload, timeout=900, service='Ollama')
        except ProviderError as exc:
            if not self._think or 'HTTP 400' not in str(exc):
                raise
            self._think = False  # older runtimes/models reject the think switch: retry once without it
            payload.pop('think', None)
            data = request_json(self.base + '/api/chat', payload=payload, timeout=900, service='Ollama')
        message = data.get('message') if isinstance(data, dict) else None
        if not isinstance(message, dict):
            raise ProviderError('The local model returned no usable message.')
        content = re.sub(r'<think>.*?</think>', '', message.get('content') or '', flags=re.S).strip()
        calls = []
        for i, call in enumerate(message.get('tool_calls') or []):
            fn = call.get('function') or {}
            args = fn.get('arguments')
            calls.append({'id': f'call_{uuid.uuid4().hex[:12]}_{i}', 'type': 'function',
                          'function': {'name': fn.get('name', ''),
                                       'arguments': args if isinstance(args, str) else json.dumps(args or {}, ensure_ascii=False)}})
        result = {'role': 'assistant', 'content': content or None}
        if calls:
            result['tool_calls'] = calls
        return result, {'total_tokens': (data.get('prompt_eval_count') or 0) + (data.get('eval_count') or 0)}
